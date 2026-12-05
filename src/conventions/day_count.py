import calendar
from datetime import date
from decimal import Decimal
from typing import Protocol

from src.domain.models import DayCountType


class DayCountStrategy(Protocol):
    def year_fraction(self, start: date, end: date) -> Decimal:
        ...


class Act365F:
    def year_fraction(self, start: date, end: date) -> Decimal:
        if end <= start:
            return Decimal("0")
        return Decimal((end - start).days) / Decimal(365)


class Act360:
    def year_fraction(self, start: date, end: date) -> Decimal:
        if end <= start:
            return Decimal("0")
        return Decimal((end - start).days) / Decimal(360)


class Thirty360US:
    def year_fraction(self, start: date, end: date) -> Decimal:
        if end <= start:
            return Decimal("0")
        d1 = 30 if start.day == 31 else start.day
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
        diff = (end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)
        return Decimal(diff) / Decimal(360)


class ActActISDA:
    def year_fraction(self, start: date, end: date) -> Decimal:
        if end <= start:
            return Decimal("0")
        total = Decimal("0")
        curr = start
        while curr < end:
            yr_end = date(curr.year + 1, 1, 1)
            seg_end = min(end, yr_end)
            denom = Decimal(366 if calendar.isleap(curr.year) else 365)
            total += Decimal((seg_end - curr).days) / denom
            curr = seg_end
        return total


_REGISTRY: dict[DayCountType, DayCountStrategy] = {
    DayCountType.ACT_365F: Act365F(),
    DayCountType.ACT_360: Act360(),
    DayCountType.THIRTY_360_US: Thirty360US(),
    DayCountType.ACT_ACT: ActActISDA(),
}


def get_day_count_strategy(conv: DayCountType) -> DayCountStrategy:
    return _REGISTRY[conv]
