from datetime import date, timedelta
from typing import Protocol

from src.domain.models import BizDayType

# Sample fixed holiday set (New Year, Independence Day, Christmas across standard years)
DEFAULT_HOLIDAYS: frozenset[date] = frozenset({
    date(y, m, d)
    for y in range(2020, 2045)
    for (m, d) in ((1, 1), (7, 4), (12, 25))
})


class BusinessDayAdjuster(Protocol):
    def adjust(self, d: date, holidays: frozenset[date] = DEFAULT_HOLIDAYS) -> date:
        ...


def _is_business_day(d: date, holidays: frozenset[date]) -> bool:
    return d.weekday() < 5 and d not in holidays


class FollowingAdjuster:
    def adjust(self, d: date, holidays: frozenset[date] = DEFAULT_HOLIDAYS) -> date:
        curr = d
        while not _is_business_day(curr, holidays):
            curr += timedelta(days=1)
        return curr


class PrecedingAdjuster:
    def adjust(self, d: date, holidays: frozenset[date] = DEFAULT_HOLIDAYS) -> date:
        curr = d
        while not _is_business_day(curr, holidays):
            curr -= timedelta(days=1)
        return curr


class ModifiedFollowingAdjuster:
    def adjust(self, d: date, holidays: frozenset[date] = DEFAULT_HOLIDAYS) -> date:
        if _is_business_day(d, holidays):
            return d
        fwd = d
        while not _is_business_day(fwd, holidays):
            fwd += timedelta(days=1)
        if fwd.month != d.month:
            bwd = d
            while not _is_business_day(bwd, holidays):
                bwd -= timedelta(days=1)
            return bwd
        return fwd


_ADJUSTERS: dict[BizDayType, BusinessDayAdjuster] = {
    BizDayType.FOLLOWING: FollowingAdjuster(),
    BizDayType.MODIFIED_FOLLOWING: ModifiedFollowingAdjuster(),
    BizDayType.PRECEDING: PrecedingAdjuster(),
}


def get_business_day_adjuster(conv: BizDayType) -> BusinessDayAdjuster:
    return _ADJUSTERS[conv]
