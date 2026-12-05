import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from src.domain.models import BizDayType, DayCountType, DemandInput, TermSheet
from src.engine.curve import CurveRepository, CurveSnapshot
from src.engine.pricer import BondPricingEngine
from src.ml.elasticity import LowLatencyElasticityModel
from src.pipeline.batch import BatchPricingPipeline

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


class TestSystemInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves = CurveRepository(SRC_DIR / "data" / "treasury_curves.csv")
        cls.ml = LowLatencyElasticityModel(SRC_DIR / "models" / "elasticity_weights.json")
        cls.engine = BondPricingEngine(cls.curves, cls.ml)
        cls.demand = DemandInput(Decimal("25"), Decimal("1000000"), Decimal("100000"))

    def test_invariant_clean_dirty_parity_all_conventions(self):
        for dc in DayCountType:
            for bd in BizDayType:
                sheet = TermSheet(
                    bond_id=f"PARITY-{dc.name}-{bd.name}",
                    face_value=Decimal("1000"),
                    coupon_rate=Decimal("0.0625"),
                    issue_date=date(2021, 5, 15),
                    maturity_date=date(2031, 5, 15),
                    frequency=2,
                    day_count=dc,
                    biz_day_conv=bd,
                )
                res = self.engine.price_bond(sheet, date(2024, 3, 20), self.demand)
                diff = abs((res.dirty_price - res.clean_price) - res.accrued_interest)
                self.assertLessEqual(diff, Decimal("1e-8"))

    def test_invariant_par_bond_prices_to_face_value(self):
        # On issue date, annual 5% coupon bond under flat 5% zero curve must price to par (1000)
        tenors = np.array([0.25, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
        flat = np.full_like(tenors, 0.05)
        flat_curve = CurveSnapshot(
            snapshot_date="2024-01-01",
            zero_spline=CubicSpline(tenors, flat, bc_type="natural"),
            min_tenor=0.25,
            max_tenor=10.0,
            level_pct=5.0,
            slope_pct=0.0,
            curvature_pct=0.0,
            rate_vol_3m_pct=0.0,
        )
        sheet = TermSheet(
            bond_id="PAR-INVARIANT",
            face_value=Decimal("1000.00"),
            coupon_rate=Decimal("0.05"),
            issue_date=date(2024, 3, 13),
            maturity_date=date(2026, 3, 13),
            frequency=1,
            day_count=DayCountType.THIRTY_360_US,
            biz_day_conv=BizDayType.FOLLOWING,
        )
        res = self.engine.price_bond(sheet, date(2024, 3, 13), self.demand, curve_override=flat_curve)
        self.assertEqual(res.accrued_interest, Decimal("0.00000000"))
        self.assertLessEqual(abs(res.clean_price - Decimal("1000.00")), Decimal("1e-6"))

    def test_invariant_monotonicity_and_positive_convexity(self):
        sheet = TermSheet(
            bond_id="MONO-CONV",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.065"),
            issue_date=date(2021, 6, 15),
            maturity_date=date(2031, 6, 15),
            frequency=2,
        )
        base = self.engine.price_bond(sheet, date(2024, 3, 20), self.demand)
        self.assertGreater(base.convexity, Decimal("0"))
        self.assertGreater(base.modified_duration, Decimal("0"))

        scenarios = self.engine.run_stress_scenarios(sheet, date(2024, 3, 20), base, (-100, -50, 50, 100))
        prices = [s.shocked_dirty_price for s in scenarios]
        # Strictly decreasing price as yield shock rises: P(-100) > P(-50) > P(0) > P(+50) > P(+100)
        self.assertGreater(prices[0], prices[1])
        self.assertGreater(prices[1], base.dirty_price)
        self.assertGreater(base.dirty_price, prices[2])
        self.assertGreater(prices[2], prices[3])
        # Convexity asymmetry: gain from -100bps > loss from +100bps
        self.assertGreater(abs(scenarios[0].exact_mtm_pnl), abs(scenarios[3].exact_mtm_pnl))

    def test_invariant_elasticity_direction_and_bounds(self):
        sheet = TermSheet(
            bond_id="ELAST-INV",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.065"),
            issue_date=date(2021, 6, 15),
            maturity_date=date(2031, 6, 15),
            frequency=2,
        )
        buy_surge = DemandInput(Decimal("25"), Decimal("1000000"), Decimal("150000"))
        sell_off = DemandInput(Decimal("25"), Decimal("1000000"), Decimal("-150000"))
        r_buy = self.engine.price_bond(sheet, date(2024, 3, 20), buy_surge)
        r_sell = self.engine.price_bond(sheet, date(2024, 3, 20), sell_off)

        self.assertLessEqual(r_buy.price_elasticity_of_demand, Decimal("-0.05"))
        self.assertGreater(r_buy.market_clearing_price, r_buy.clean_price)
        self.assertLess(r_sell.market_clearing_price, r_sell.clean_price)

    def test_invariant_parallel_determinism(self):
        pipeline_1 = BatchPricingPipeline(self.engine, max_workers=1)
        pipeline_4 = BatchPricingPipeline(self.engine, max_workers=4)
        tasks = [
            (
                TermSheet(
                    bond_id=f"DET-{i:03d}",
                    face_value=Decimal("1000"),
                    coupon_rate=Decimal(f"0.0{4 + (i % 4)}"),
                    issue_date=date(2021, 6, 15),
                    maturity_date=date(2028 + (i % 5), 6, 15),
                    frequency=2,
                ),
                date(2024, 3, 20),
                self.demand,
            )
            for i in range(40)
        ]
        res_seq = pipeline_1.run(tasks)
        res_par = pipeline_4.run(tasks)
        self.assertEqual(len(res_seq), len(res_par))
        for a, b in zip(res_seq, res_par):
            self.assertEqual(a.bond_id, b.bond_id)
            self.assertEqual(a.clean_price, b.clean_price)
            self.assertEqual(a.dirty_price, b.dirty_price)
            self.assertEqual(a.ytm_pct, b.ytm_pct)
            self.assertEqual(a.market_clearing_price, b.market_clearing_price)
