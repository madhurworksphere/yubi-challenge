"""Day-count fraction engine.

All functions are pure, total on their declared domain, and exact: every
convention returns a :class:`~fractions.Fraction` so that no rounding is
introduced before the caller decides on a numeric representation.  The float
and :class:`~decimal.Decimal` pricing paths both consume the same exact
rational, which is what makes cross-path numerical parity provable rather than
merely likely.

References
----------
* ISDA 2006 Definitions, Section 4.16 (day-count fractions).
* ICMA Rule 251 (ACT/ACT ICMA).
"""

from __future__ import annotations

import calendar
from datetime import date
from fractions import Fraction

from .conventions import DayCount, Frequency

__all__ = ["days_between", "is_leap", "last_day_of_month", "year_fraction"]

_ZERO = Fraction(0)


def days_between(d1: date, d2: date) -> int:
    """Actual calendar days from ``d1`` to ``d2`` (signed)."""
    return (d2 - d1).days


def is_leap(year: int) -> bool:
    return calendar.isleap(year)


def last_day_of_month(d: date) -> int:
    return calendar.monthrange(d.year, d.month)[1]


def _is_eom(d: date) -> bool:
    return d.day == last_day_of_month(d)


def _is_last_of_feb(d: date) -> bool:
    return d.month == 2 and _is_eom(d)


def _thirty_360_us(d1: date, d2: date, *, eom_adjust: bool) -> int:
    """30/360 US (Bond Basis), ISDA 2006 4.16(f).

    ``eom_adjust`` activates the February end-of-month rules, which apply when
    the bond's schedule itself is generated on an end-of-month roll.
    """
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day

    if eom_adjust:
        if _is_last_of_feb(d1) and _is_last_of_feb(d2):
            dd2 = 30
        if _is_last_of_feb(d1):
            dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if dd1 == 31:
        dd1 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def _thirty_e_360(d1: date, d2: date) -> int:
    """30E/360 (Eurobond basis), ISDA 2006 4.16(g)."""
    dd1 = min(d1.day, 30)
    dd2 = min(d2.day, 30)
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _thirty_e_360_isda(d1: date, d2: date, termination: date | None) -> int:
    """30E/360 ISDA, ISDA 2006 4.16(h).

    End-of-month collapses to 30 on both legs, except that the maturity date
    in February is left untouched.
    """
    dd1 = 30 if _is_eom(d1) else d1.day
    if _is_eom(d2) and not (termination is not None and d2 == termination and d2.month == 2):
        dd2 = 30
    else:
        dd2 = d2.day
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> Fraction:
    """ACT/ACT ISDA: split the interval at calendar-year boundaries."""
    if d1 == d2:
        return _ZERO
    if d1 > d2:
        return -_act_act_isda(d2, d1)

    total = _ZERO
    for year in range(d1.year, d2.year + 1):
        seg_start = max(d1, date(year, 1, 1))
        seg_end = min(d2, date(year + 1, 1, 1))
        if seg_end <= seg_start:
            continue
        denom = 366 if is_leap(year) else 365
        total += Fraction((seg_end - seg_start).days, denom)
    return total


def _nl_365(d1: date, d2: date) -> Fraction:
    """NL/365 - actual days excluding every 29 February in the interval."""
    if d1 > d2:
        return -_nl_365(d2, d1)
    leap_days = 0
    for year in range(d1.year, d2.year + 1):
        if not is_leap(year):
            continue
        feb29 = date(year, 2, 29)
        if d1 < feb29 <= d2:
            leap_days += 1
    return Fraction((d2 - d1).days - leap_days, 365)


def year_fraction(
    day_count: DayCount,
    start: date,
    end: date,
    *,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: Frequency | None = None,
    termination: date | None = None,
    eom_adjust: bool = False,
) -> Fraction:
    """Exact year fraction between ``start`` and ``end``.

    Parameters
    ----------
    day_count:
        Convention to apply.
    start, end:
        Interval endpoints.  ``end < start`` yields a negative fraction; this
        is intentional so that accrual arithmetic composes.
    period_start, period_end, frequency:
        Required only for :attr:`DayCount.ACT_ACT_ICMA`, which measures the
        interval against its enclosing coupon period.
    termination:
        Bond maturity; used by the 30E/360 ISDA February carve-out.
    eom_adjust:
        Whether the 30/360 US February end-of-month rules apply.

    Returns
    -------
    fractions.Fraction
        Exact rational year fraction - no floating point is involved.

    Raises
    ------
    ValueError
        If a period-dependent convention is requested without the period
        context it needs.  The engine never guesses a convention input.
    """
    if day_count is DayCount.ACT_360:
        return Fraction(days_between(start, end), 360)
    if day_count is DayCount.ACT_365F:
        return Fraction(days_between(start, end), 365)
    if day_count is DayCount.ACT_365_25:
        return Fraction(days_between(start, end) * 4, 1461)
    if day_count is DayCount.NL_365:
        return _nl_365(start, end)
    if day_count is DayCount.THIRTY_360_US:
        return Fraction(_thirty_360_us(start, end, eom_adjust=eom_adjust), 360)
    if day_count is DayCount.THIRTY_E_360:
        return Fraction(_thirty_e_360(start, end), 360)
    if day_count is DayCount.THIRTY_E_360_ISDA:
        return Fraction(_thirty_e_360_isda(start, end, termination), 360)
    if day_count is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if day_count is DayCount.ACT_ACT_ICMA:
        if period_start is None or period_end is None or frequency is None:
            raise ValueError(
                "ACT/ACT ICMA requires period_start, period_end and frequency; "
                "refusing to fall back to an approximate convention"
            )
        if frequency is Frequency.ZERO:
            raise ValueError("ACT/ACT ICMA is undefined for a zero-coupon frequency")
        period_days = days_between(period_start, period_end)
        if period_days <= 0:
            raise ValueError(f"degenerate coupon period {period_start}..{period_end}")
        return Fraction(days_between(start, end), period_days * int(frequency))

    raise ValueError(f"unhandled day count {day_count!r}")  # pragma: no cover
