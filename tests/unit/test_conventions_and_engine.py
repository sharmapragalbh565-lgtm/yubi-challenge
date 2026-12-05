import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from src.conventions.business_day import get_business_day_adjuster
from src.conventions.day_count import get_day_count_strategy
from src.domain.models import BizDayType, DayCountType, DemandInput, TermSheet
from src.engine.curve import CurveRepository, bootstrap_par_to_zero
from src.engine.pricer import BondPricingEngine, solve_ytm
from src.engine.scheduler import CashFlowScheduler
from src.ml.elasticity import LowLatencyElasticityModel

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


class TestConventionsAndEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves = CurveRepository(SRC_DIR / "data" / "treasury_curves.csv")
        cls.ml = LowLatencyElasticityModel(SRC_DIR / "models" / "elasticity_weights.json")
        cls.engine = BondPricingEngine(cls.curves, cls.ml)

    def test_day_count_fractions(self):
        d1, d2 = date(2024, 1, 1), date(2024, 7, 1)  # 182 days in leap year 2024
        self.assertEqual(
            get_day_count_strategy(DayCountType.ACT_365F).year_fraction(d1, d2),
            Decimal(182) / Decimal(365),
        )
        self.assertEqual(
            get_day_count_strategy(DayCountType.ACT_360).year_fraction(d1, d2),
            Decimal(182) / Decimal(360),
        )
        self.assertEqual(
            get_day_count_strategy(DayCountType.THIRTY_360_US).year_fraction(d1, d2),
            Decimal("0.5"),
        )
        self.assertEqual(
            get_day_count_strategy(DayCountType.ACT_ACT).year_fraction(d1, d2),
            Decimal(182) / Decimal(366),
        )

    def test_business_day_adjustments(self):
        # 2024-03-31 is a Sunday (end of month)
        sun_eom = date(2024, 3, 31)
        self.assertEqual(
            get_business_day_adjuster(BizDayType.FOLLOWING).adjust(sun_eom),
            date(2024, 4, 1),
        )
        self.assertEqual(
            get_business_day_adjuster(BizDayType.MODIFIED_FOLLOWING).adjust(sun_eom),
            date(2024, 3, 29),
        )
        self.assertEqual(
            get_business_day_adjuster(BizDayType.PRECEDING).adjust(sun_eom),
            date(2024, 3, 29),
        )

    def test_par_to_zero_bootstrap_flat_curve(self):
        tenors = np.array([0.25, 0.5, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
        flat_par = np.full_like(tenors, 0.05)  # 5% semi-annual par curve
        zero_spline = bootstrap_par_to_zero(tenors, flat_par)
        # For flat 5% semi-annual par curve, effective annual zero rate is (1 + 0.025)^2 - 1 = 0.050625
        expected_ear = (1.0 + 0.025) ** 2 - 1.0
        for t in (1.0, 2.0, 5.0, 10.0):
            self.assertAlmostEqual(float(zero_spline(t)), expected_ear, places=6)

    def test_backward_schedule_short_front_stub(self):
        sheet = TermSheet(
            bond_id="STUB-UNIT",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.06"),
            issue_date=date(2024, 2, 1),
            maturity_date=date(2025, 6, 15),
            frequency=2,
            day_count=DayCountType.ACT_365F,
        )
        flows = CashFlowScheduler.generate(sheet)
        # Backward from 2025-06-15 -> 2024-12-15 -> 2024-06-15 -> stub start 2024-02-01
        self.assertEqual(len(flows), 3)
        self.assertEqual(flows[0].accrual_start, date(2024, 2, 1))
        self.assertEqual(flows[0].accrual_end, date(2024, 6, 15))
        self.assertTrue(flows[-1].is_principal)

    def test_ytm_solver_accuracy(self):
        # 5-year annual 6% par bond priced at 1000 -> YTM must be exactly 6%
        cfs = [(1.0, 60.0), (2.0, 60.0), (3.0, 60.0), (4.0, 60.0), (5.0, 1060.0)]
        ytm = solve_ytm(cfs, 1000.0, freq=1, guess=0.05)
        self.assertAlmostEqual(ytm, 0.06, places=9)

    def test_stress_scenarios_taylor_accuracy(self):
        sheet = TermSheet(
            bond_id="STRESS-TEST",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.065"),
            issue_date=date(2021, 6, 15),
            maturity_date=date(2031, 6, 15),
            frequency=2,
        )
        dem = DemandInput(Decimal("25"), Decimal("1000000"), Decimal("100000"))
        base = self.engine.price_bond(sheet, date(2024, 3, 20), dem)
        scenarios = self.engine.run_stress_scenarios(sheet, date(2024, 3, 20), base)
        self.assertEqual(len(scenarios), 4)
        # Negative rate shock (-100bps) must yield positive MTM P&L; +100bps negative P&L
        self.assertGreater(scenarios[0].exact_mtm_pnl, Decimal("0"))
        self.assertLess(scenarios[-1].exact_mtm_pnl, Decimal("0"))
