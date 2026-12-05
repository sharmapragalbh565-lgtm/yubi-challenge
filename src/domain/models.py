from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum


class DayCountType(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360_US"
    ACT_ACT = "ACT/ACT"


class BizDayType(str, Enum):
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    face_value: Decimal
    coupon_rate: Decimal
    issue_date: date
    maturity_date: date
    frequency: int
    day_count: DayCountType = DayCountType.ACT_365F
    biz_day_conv: BizDayType = BizDayType.MODIFIED_FOLLOWING

    def __post_init__(self):
        if self.face_value <= Decimal("0"):
            raise ValueError(f"face_value must be positive, got {self.face_value}")
        if self.coupon_rate < Decimal("0"):
            raise ValueError(f"coupon_rate cannot be negative, got {self.coupon_rate}")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.frequency not in (0, 1, 2, 4, 12):
            raise ValueError(f"Unsupported coupon frequency: {self.frequency}")


@dataclass(frozen=True)
class DemandInput:
    bid_ask_spread_bps: Decimal
    base_quantity: Decimal
    bid_volume_shock: Decimal

    def __post_init__(self):
        if self.bid_ask_spread_bps < Decimal("0"):
            raise ValueError("bid_ask_spread_bps cannot be negative")
        if self.base_quantity <= Decimal("0"):
            raise ValueError("base_quantity must be positive")


@dataclass(frozen=True)
class CashFlow:
    accrual_start: date
    accrual_end: date
    payment_date: date
    amount: Decimal
    is_principal: bool


@dataclass(frozen=True)
class StressScenario:
    shock_bps: int
    shocked_dirty_price: Decimal
    exact_mtm_pnl: Decimal
    taylor_approx_pnl: Decimal
    convexity_error: Decimal


@dataclass(frozen=True)
class PricingOutput:
    bond_id: str
    valuation_date: str
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    ytm_pct: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    price_elasticity_of_demand: Decimal
    elasticity_regime: str
    market_clearing_price: Decimal
    price_impact_pct: Decimal
    ml_latency_us: float
    total_latency_us: float
