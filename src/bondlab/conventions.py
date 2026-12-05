"""Market convention enumerations shared across the pricing engine.

Every convention that materially changes a cash-flow amount or a discount
exponent is modelled explicitly here rather than being passed around as a
free-form string.  This is deliberate: the single largest source of defects in
fixed-income systems is a convention silently defaulting to the wrong value.
"""

from __future__ import annotations

from enum import Enum

__all__ = [
    "BusinessDayConvention",
    "Compounding",
    "DayCount",
    "Frequency",
    "StubPosition",
    "YieldConvention",
]


class DayCount(str, Enum):
    """Day-count fraction conventions.

    Names follow the ISDA 2006 definitions / ICMA Rule 251 vocabulary.
    """

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_365_25 = "ACT/365.25"
    NL_365 = "NL/365"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360 ISDA"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"

    @property
    def is_period_dependent(self) -> bool:
        """True when the fraction cannot be computed from (d1, d2) alone.

        ACT/ACT ICMA needs the enclosing coupon period and the coupon
        frequency; callers must supply them or the engine raises rather than
        guessing.
        """
        return self is DayCount.ACT_ACT_ICMA


class Frequency(int, Enum):
    """Coupon payment frequency expressed as payments per year."""

    ZERO = 0  # single terminal payment (zero-coupon)
    ANNUAL = 1
    SEMI_ANNUAL = 2
    TRI_ANNUAL = 3
    QUARTERLY = 4
    BI_MONTHLY = 6
    MONTHLY = 12

    @property
    def months(self) -> int:
        if self is Frequency.ZERO:
            raise ValueError("Frequency.ZERO has no periodic month step")
        return 12 // int(self)


class BusinessDayConvention(str, Enum):
    """How a payment date that lands on a non-business day is rolled."""

    NONE = "NONE"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class Compounding(str, Enum):
    """Discount-factor construction for a given yield quote."""

    COMPOUNDED = "COMPOUNDED"  # (1 + y/f) ** -n
    CONTINUOUS = "CONTINUOUS"  # exp(-y * t)
    SIMPLE = "SIMPLE"  # 1 / (1 + y * t)


class StubPosition(str, Enum):
    """Where an irregular (stub) coupon period sits in the schedule."""

    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class YieldConvention(str, Enum):
    """Yield quotation conventions.

    STREET
        Discount every coupon at ``(1 + y/f)`` including the broken first
        period (fractional exponent).  Market standard for most bonds.
    TRUE
        Identical to STREET except that the broken first period is discounted
        on the actual day-count fraction rather than the ICMA period fraction.
    SIMPLE_LAST_PERIOD
        Money-market style: when the bond is in its final coupon period the
        yield is quoted on a simple-interest basis.  Used for T-bill-like and
        Japanese simple-yield quotes.
    """

    STREET = "STREET"
    TRUE = "TRUE"
    SIMPLE_LAST_PERIOD = "SIMPLE_LAST_PERIOD"
