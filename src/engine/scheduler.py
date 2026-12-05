from decimal import Decimal, ROUND_HALF_UP
from dateutil.relativedelta import relativedelta

from src.conventions.business_day import DEFAULT_HOLIDAYS, get_business_day_adjuster
from src.conventions.day_count import get_day_count_strategy
from src.domain.models import CashFlow, TermSheet

Q8 = Decimal("0.00000001")


class CashFlowScheduler:
    """Generates deterministic bond cash-flow schedules backward from maturity."""

    @staticmethod
    def generate(
        sheet: TermSheet,
        holidays: frozenset = DEFAULT_HOLIDAYS,
    ) -> tuple[CashFlow, ...]:
        adjuster = get_business_day_adjuster(sheet.biz_day_conv)
        dc = get_day_count_strategy(sheet.day_count)

        if sheet.frequency == 0:
            pay_dt = adjuster.adjust(sheet.maturity_date, holidays)
            return (
                CashFlow(
                    accrual_start=sheet.issue_date,
                    accrual_end=sheet.maturity_date,
                    payment_date=pay_dt,
                    amount=sheet.face_value.quantize(Q8, rounding=ROUND_HALF_UP),
                    is_principal=True,
                ),
            )

        step_months = 12 // sheet.frequency
        dates = [sheet.maturity_date]
        curr = sheet.maturity_date
        while True:
            prev = curr - relativedelta(months=step_months)
            if prev <= sheet.issue_date:
                dates.append(sheet.issue_date)
                break
            dates.append(prev)
            curr = prev
        dates.reverse()

        flows: list[CashFlow] = []
        for i in range(1, len(dates)):
            acc_start, acc_end = dates[i - 1], dates[i]
            pay_dt = adjuster.adjust(acc_end, holidays)
            dcf = dc.year_fraction(acc_start, acc_end)
            coupon_amt = (sheet.face_value * sheet.coupon_rate * dcf).quantize(
                Q8, rounding=ROUND_HALF_UP
            )
            is_final = i == len(dates) - 1
            total_amt = coupon_amt + (sheet.face_value if is_final else Decimal("0"))
            flows.append(
                CashFlow(
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    payment_date=pay_dt,
                    amount=total_amt.quantize(Q8, rounding=ROUND_HALF_UP),
                    is_principal=is_final,
                )
            )
        return tuple(flows)
