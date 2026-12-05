"""Bond term sheet: the validated, immutable description of an instrument.

Validation is eager and total.  An instrument that cannot be priced correctly
must fail at construction, not silently produce a plausible-looking number
three layers down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from .calendars import Calendar, NullCalendar
from .conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    YieldConvention,
)

__all__ = ["TermSheet"]


@dataclass(frozen=True, slots=True)
class TermSheet:
    """Immutable description of a fixed-rate (or zero-coupon) bond.

    Attributes
    ----------
    issue_date:
        Dated date - interest starts accruing here.
    maturity_date:
        Final redemption date.
    coupon_rate:
        Annual coupon as a decimal rate (0.0725 == 7.25%).  Zero for a
        zero-coupon bond.
    frequency:
        Coupon payments per year; :attr:`Frequency.ZERO` for zero-coupon.
    day_count:
        Accrual day-count convention.
    first_coupon_date:
        Anchor creating a front stub when it is not one regular period after
        ``issue_date``.
    penultimate_coupon_date:
        Anchor creating a back stub.
    face:
        Notional per bond; all prices in this library are quoted per 100 face
        regardless of this value, and cash amounts scale by ``face/100``.
    redemption:
        Redemption price per 100 face (100 for a bullet, >100 for a premium
        call/redemption).
    ex_dividend_days:
        Business days before a coupon date on which the bond trades ex-coupon.
        Inside the ex-dividend window accrued interest goes negative and the
        imminent coupon belongs to the seller.
    settlement_lag:
        T+n business days from trade date to settlement.
    eom_roll:
        Whether the coupon schedule rolls on an end-of-month basis (a 28-Feb
        coupon on a bond dated 31-Aug pays 29-Feb in a leap year).
    """

    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: Frequency
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    calendar: Calendar = NullCalendar
    business_day_convention: BusinessDayConvention = BusinessDayConvention.NONE
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    face: Decimal = Decimal(100)
    redemption: Decimal = Decimal(100)
    ex_dividend_days: int = 0
    settlement_lag: int = 1
    eom_roll: bool = False
    yield_convention: YieldConvention = YieldConvention.STREET
    identifier: str = field(default="", compare=False)

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"maturity {self.maturity_date} must be after issue {self.issue_date}")
        if self.coupon_rate < 0:
            raise ValueError("negative coupon rates are not supported by this engine")
        if self.face <= 0:
            raise ValueError("face must be strictly positive")
        if self.redemption <= 0:
            raise ValueError("redemption must be strictly positive")
        if self.ex_dividend_days < 0:
            raise ValueError("ex_dividend_days must be non-negative")
        if self.settlement_lag < 0:
            raise ValueError("settlement_lag must be non-negative")

        if self.frequency is Frequency.ZERO:
            if self.coupon_rate != 0:
                raise ValueError("zero-frequency bond must have a zero coupon rate")
            if self.first_coupon_date or self.penultimate_coupon_date:
                raise ValueError("zero-coupon bond cannot carry stub anchors")
            if self.day_count is DayCount.ACT_ACT_ICMA:
                raise ValueError(
                    "ACT/ACT ICMA is period-dependent and undefined for a zero-coupon bond; "
                    "use ACT/ACT ISDA or ACT/365F"
                )

        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValueError(
                    f"first_coupon_date {self.first_coupon_date} must lie in "
                    f"({self.issue_date}, {self.maturity_date}]"
                )
        if self.penultimate_coupon_date is not None:
            if not (self.issue_date < self.penultimate_coupon_date < self.maturity_date):
                raise ValueError(
                    f"penultimate_coupon_date {self.penultimate_coupon_date} must lie in "
                    f"({self.issue_date}, {self.maturity_date})"
                )
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValueError("first_coupon_date must not follow penultimate_coupon_date")

    # ------------------------------------------------------------------ #
    @property
    def is_zero_coupon(self) -> bool:
        return self.frequency is Frequency.ZERO or self.coupon_rate == 0

    @property
    def scale(self) -> Decimal:
        """Multiplier converting a price per 100 face into a cash amount."""
        return self.face / Decimal(100)

    def settlement_from_trade(self, trade_date: date) -> date:
        """T+n settlement date for a trade struck on ``trade_date``."""
        if self.settlement_lag == 0:
            return trade_date
        cal = self.calendar if self.calendar.weekend or self.calendar.holidays else None
        if cal is None:
            from datetime import timedelta

            return trade_date + timedelta(days=self.settlement_lag)
        return cal.add_business_days(trade_date, self.settlement_lag)
