import time
from datetime import date
from decimal import Decimal, getcontext, ROUND_HALF_UP

from scipy.optimize import brentq

from src.conventions.day_count import get_day_count_strategy
from src.domain.models import DemandInput, PricingOutput, StressScenario, TermSheet
from src.engine.curve import CurveRepository, CurveSnapshot
from src.engine.scheduler import CashFlowScheduler
from src.ml.elasticity import LowLatencyElasticityModel

getcontext().prec = 28
Q8 = Decimal("0.00000001")
Q4 = Decimal("0.0001")


def solve_ytm(
    cashflows: list[tuple[float, float]],
    dirty_price: float,
    freq: int,
    guess: float,
) -> float:
    """Hybrid YTM solver: fast Newton-Raphson with guaranteed Brent fallback."""
    m = max(freq, 1)

    def npv_diff(y: float) -> float:
        return sum(cf / ((1.0 + y / m) ** (m * t)) for t, cf in cashflows) - dirty_price

    def npv_deriv(y: float) -> float:
        return sum(-t * cf / ((1.0 + y / m) ** (m * t + 1.0)) for t, cf in cashflows)

    y = max(guess, 0.01)
    for _ in range(20):
        f_val = npv_diff(y)
        if abs(f_val) < 1e-10:
            return y
        df_val = npv_deriv(y)
        if abs(df_val) < 1e-12:
            break
        y_next = y - f_val / df_val
        if y_next <= -0.95 or y_next > 5.0:
            break
        y = y_next

    return float(brentq(npv_diff, -0.50, 5.00, xtol=1e-10))


class BondPricingEngine:
    """Stateless, thread-safe deterministic bond pricer + ML elasticity layer."""

    def __init__(self, curve_repo: CurveRepository, ml_model: LowLatencyElasticityModel):
        self._curves = curve_repo
        self._ml = ml_model

    def price_bond(
        self,
        sheet: TermSheet,
        val_date: date,
        demand: DemandInput,
        curve_override: CurveSnapshot | None = None,
    ) -> PricingOutput:
        t_start = time.perf_counter()
        curve = curve_override if curve_override is not None else self._curves.get_snapshot(val_date)
        dc = get_day_count_strategy(sheet.day_count)

        all_flows = CashFlowScheduler.generate(sheet)
        future_flows = [cf for cf in all_flows if cf.payment_date > val_date]
        if not future_flows:
            raise ValueError(f"Bond {sheet.bond_id} has already matured on {sheet.maturity_date}.")

        # 1. Accrued Interest
        if sheet.frequency == 0:
            accrued = Decimal("0").quantize(Q8)
        else:
            curr_cf = future_flows[0]
            if val_date > curr_cf.accrual_start:
                acc_dcf = dc.year_fraction(curr_cf.accrual_start, val_date)
                accrued = (sheet.face_value * sheet.coupon_rate * acc_dcf).quantize(
                    Q8, rounding=ROUND_HALF_UP
                )
            else:
                accrued = Decimal("0").quantize(Q8)

        # 2. Discount Cash Flows via Bootstrapped Zero Curve
        dirty_price = Decimal("0")
        cf_float_list: list[tuple[float, float]] = []
        for cf in future_flows:
            t_flt = float(dc.year_fraction(val_date, cf.payment_date))
            spot_r = curve.zero_rate(t_flt)
            df_val = Decimal(str((1.0 + spot_r) ** (-t_flt)))
            dirty_price += cf.amount * df_val
            cf_float_list.append((t_flt, float(cf.amount)))

        dirty_price = dirty_price.quantize(Q8, rounding=ROUND_HALF_UP)
        clean_price = (dirty_price - accrued).quantize(Q8, rounding=ROUND_HALF_UP)

        # 3. Hybrid YTM & Risk Metrics
        m = max(sheet.frequency, 1)
        ytm_flt = solve_ytm(cf_float_list, float(dirty_price), m, float(sheet.coupon_rate))
        p_flt = float(dirty_price)

        mac_dur = sum(t * (cf / ((1.0 + ytm_flt / m) ** (m * t))) for t, cf in cf_float_list) / p_flt
        mod_dur = mac_dur / (1.0 + ytm_flt / m)
        convexity = sum(
            t * (t + 1.0 / m) * (cf / ((1.0 + ytm_flt / m) ** (m * t)))
            for t, cf in cf_float_list
        ) / (p_flt * ((1.0 + ytm_flt / m) ** 2))
        dv01 = p_flt * mod_dur * 0.0001

        # 4. Sub-Microsecond ML Price Elasticity of Demand
        t_ml0 = time.perf_counter()
        elasticity = self._ml.predict(
            level_pct=curve.level_pct,
            slope_pct=curve.slope_pct,
            curvature_pct=curve.curvature_pct,
            rate_vol_3m_pct=curve.rate_vol_3m_pct,
            modified_duration=mod_dur,
            bid_ask_spread_bps=float(demand.bid_ask_spread_bps),
            coupon_rate_pct=float(sheet.coupon_rate) * 100.0,
        )
        ml_us = (time.perf_counter() - t_ml0) * 1e6

        pct_qty_shock = demand.bid_volume_shock / demand.base_quantity
        pct_price_impact = -(pct_qty_shock / elasticity)
        clearing_price = (clean_price * (Decimal("1") + pct_price_impact)).quantize(
            Q8, rounding=ROUND_HALF_UP
        )

        # 5. Runtime Invariant Guards
        if abs((dirty_price - clean_price) - accrued) > Decimal("1e-8"):
            raise AssertionError("Invariant violated: Clean/Dirty parity failure")
        if clean_price <= Decimal("0") or clearing_price <= Decimal("0"):
            raise AssertionError("Invariant violated: Non-positive bond price")
        if elasticity > Decimal("-0.05"):
            raise AssertionError("Invariant violated: Elasticity must be <= -0.05")

        total_us = (time.perf_counter() - t_start) * 1e6

        return PricingOutput(
            bond_id=sheet.bond_id,
            valuation_date=val_date.isoformat(),
            clean_price=clean_price,
            dirty_price=dirty_price,
            accrued_interest=accrued,
            ytm_pct=Decimal(str(ytm_flt * 100.0)).quantize(Q4, rounding=ROUND_HALF_UP),
            macaulay_duration=Decimal(str(mac_dur)).quantize(Q4, rounding=ROUND_HALF_UP),
            modified_duration=Decimal(str(mod_dur)).quantize(Q4, rounding=ROUND_HALF_UP),
            convexity=Decimal(str(convexity)).quantize(Q4, rounding=ROUND_HALF_UP),
            dv01=Decimal(str(dv01)).quantize(Q4, rounding=ROUND_HALF_UP),
            price_elasticity_of_demand=elasticity,
            elasticity_regime="ELASTIC" if abs(elasticity) > Decimal("1") else "INELASTIC",
            market_clearing_price=clearing_price,
            price_impact_pct=(pct_price_impact * Decimal("100")).quantize(
                Q4, rounding=ROUND_HALF_UP
            ),
            ml_latency_us=round(ml_us, 3),
            total_latency_us=round(total_us, 3),
        )

    def run_stress_scenarios(
        self,
        sheet: TermSheet,
        val_date: date,
        base_result: PricingOutput,
        shocks_bps: tuple[int, ...] = (-100, -50, 50, 100),
    ) -> list[StressScenario]:
        """Computes exact MTM P&L vs. Duration/Convexity Taylor estimate under parallel shifts."""
        curve = self._curves.get_snapshot(val_date)
        dc = get_day_count_strategy(sheet.day_count)
        future_flows = [cf for cf in CashFlowScheduler.generate(sheet) if cf.payment_date > val_date]

        base_dirty = float(base_result.dirty_price)
        mod_dur = float(base_result.modified_duration)
        conv = float(base_result.convexity)

        scenarios: list[StressScenario] = []
        for bps in shocks_bps:
            dy = bps / 10_000.0
            shocked_dirty = Decimal("0")
            for cf in future_flows:
                t_flt = float(dc.year_fraction(val_date, cf.payment_date))
                shifted_z = max(curve.zero_rate(t_flt) + dy, -0.05)
                shocked_dirty += cf.amount * Decimal(str((1.0 + shifted_z) ** (-t_flt)))

            shocked_dirty = shocked_dirty.quantize(Q8, rounding=ROUND_HALF_UP)
            exact_pnl = (shocked_dirty - base_result.dirty_price).quantize(
                Q8, rounding=ROUND_HALF_UP
            )
            approx_pnl_flt = base_dirty * (-mod_dur * dy + 0.5 * conv * (dy ** 2))
            approx_pnl = Decimal(str(approx_pnl_flt)).quantize(Q8, rounding=ROUND_HALF_UP)
            err = abs(exact_pnl - approx_pnl).quantize(Q8, rounding=ROUND_HALF_UP)

            scenarios.append(
                StressScenario(
                    shock_bps=bps,
                    shocked_dirty_price=shocked_dirty,
                    exact_mtm_pnl=exact_pnl,
                    taylor_approx_pnl=approx_pnl,
                    convexity_error=err,
                )
            )
        return scenarios
