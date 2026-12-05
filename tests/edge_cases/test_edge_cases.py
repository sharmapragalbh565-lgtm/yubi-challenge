import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from src.domain.models import BizDayType, DayCountType, DemandInput, TermSheet
from src.engine.curve import CurveRepository, CurveSnapshot, bootstrap_par_to_zero
from src.engine.pricer import BondPricingEngine
from src.ml.elasticity import LowLatencyElasticityModel

SRC_DIR = Path(__file__).resolve().parents[2] / "src"


class TestEdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.curves = CurveRepository(SRC_DIR / "data" / "treasury_curves.csv")
        cls.ml = LowLatencyElasticityModel(SRC_DIR / "models" / "elasticity_weights.json")
        cls.engine = BondPricingEngine(cls.curves, cls.ml)
        cls.demand = DemandInput(Decimal("20"), Decimal("500000"), Decimal("50000"))

    def test_zero_coupon_bond_zero_accrued(self):
        sheet = TermSheet(
            bond_id="ZERO-EDGE",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            issue_date=date(2024, 1, 1),
            maturity_date=date(2034, 1, 1),
            frequency=0,
            day_count=DayCountType.ACT_ACT,
        )
        res = self.engine.price_bond(sheet, date(2024, 3, 20), self.demand)
        self.assertEqual(res.accrued_interest, Decimal("0.00000000"))
        self.assertEqual(res.clean_price, res.dirty_price)
        self.assertLess(res.clean_price, Decimal("1000"))

    def test_leap_year_maturity_feb29(self):
        sheet = TermSheet(
            bond_id="LEAP-EDGE",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.055"),
            issue_date=date(2024, 2, 29),
            maturity_date=date(2028, 2, 29),
            frequency=2,
            day_count=DayCountType.ACT_ACT,
        )
        res = self.engine.price_bond(sheet, date(2024, 2, 29), self.demand)
        # Settlement exactly on issue/coupon date -> accrued interest == 0
        self.assertEqual(res.accrued_interest, Decimal("0.00000000"))
        self.assertGreater(res.clean_price, Decimal("0"))

    def test_negative_yield_environment_brent_fallback(self):
        tenors = np.array([0.25, 1.0, 5.0, 10.0], dtype=np.float64)
        neg_rates = np.array([-0.015, -0.012, -0.008, -0.005], dtype=np.float64)
        neg_curve = CurveSnapshot(
            snapshot_date="2020-08-01",
            zero_spline=CubicSpline(tenors, neg_rates, bc_type="natural"),
            min_tenor=0.25,
            max_tenor=10.0,
            level_pct=-1.0,
            slope_pct=1.0,
            curvature_pct=-0.2,
            rate_vol_3m_pct=0.05,
        )
        sheet = TermSheet(
            bond_id="NEG-YIELD",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.01"),
            issue_date=date(2020, 1, 1),
            maturity_date=date(2025, 1, 1),
            frequency=1,
        )
        res = self.engine.price_bond(sheet, date(2020, 8, 1), self.demand, curve_override=neg_curve)
        self.assertGreater(res.clean_price, Decimal("1000"))
        self.assertLess(res.ytm_pct, Decimal("0"))

    def test_adversarial_poisoned_curve_rejected(self):
        tenors = np.array([0.25, 1.0, 5.0, 10.0], dtype=np.float64)
        poisoned = np.array([0.04, 0.045, 5.00, 0.05], dtype=np.float64)  # 500% spike!
        with self.assertRaises(ValueError):
            bootstrap_par_to_zero(tenors, poisoned)

    def test_matured_bond_raises_value_error(self):
        sheet = TermSheet(
            bond_id="MATURED",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05"),
            issue_date=date(2015, 1, 1),
            maturity_date=date(2020, 1, 1),
            frequency=2,
        )
        with self.assertRaises(ValueError):
            self.engine.price_bond(sheet, date(2024, 3, 20), self.demand)

    def test_invalid_term_sheet_rejected(self):
        with self.assertRaises(ValueError):
            TermSheet(
                bond_id="BAD",
                face_value=Decimal("-100"),
                coupon_rate=Decimal("0.05"),
                issue_date=date(2024, 1, 1),
                maturity_date=date(2029, 1, 1),
                frequency=2,
            )
