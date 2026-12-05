"""Business-day calendars and date rolling.

A calendar is an immutable, hashable set of holiday dates plus a weekend mask.
Rolling is memoised per ``(calendar, date, convention)`` because schedule
generation and curve bumping both hammer the same small date neighbourhood.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache

from .conventions import BusinessDayConvention

__all__ = ["WEEKENDS_FRI_SAT", "WEEKENDS_SAT_SUN", "Calendar", "NullCalendar", "add_months"]

WEEKENDS_SAT_SUN: tuple[int, ...] = (5, 6)  # Python weekday(): Mon=0 .. Sun=6
WEEKENDS_FRI_SAT: tuple[int, ...] = (4, 5)


@dataclass(frozen=True, slots=True)
class Calendar:
    """Immutable holiday calendar.

    Parameters
    ----------
    name:
        Identifier used in error messages and term-sheet serialisation.
    holidays:
        Explicit non-business dates (weekends need not be listed).
    weekend:
        Weekday indices treated as weekends.
    """

    name: str = "NULL"
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: tuple[int, ...] = WEEKENDS_SAT_SUN

    @classmethod
    def of(
        cls, name: str, holidays: Iterable[date], weekend: tuple[int, ...] = WEEKENDS_SAT_SUN
    ) -> Calendar:
        return cls(name=name, holidays=frozenset(holidays), weekend=tuple(weekend))

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Roll ``d`` to a business day under ``convention``."""
        return _adjust(self, d, convention)

    def add_business_days(self, d: date, n: int) -> date:
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        cur = d
        while remaining:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur


NullCalendar = Calendar(name="NULL", holidays=frozenset(), weekend=())
"""Calendar on which every date is a business day (used by unadjusted bonds)."""


@lru_cache(maxsize=1 << 16)
def _adjust(cal: Calendar, d: date, convention: BusinessDayConvention) -> date:
    if convention is BusinessDayConvention.NONE or cal.is_business_day(d):
        return d

    if convention is BusinessDayConvention.FOLLOWING:
        return _walk(cal, d, +1)
    if convention is BusinessDayConvention.PRECEDING:
        return _walk(cal, d, -1)
    if convention is BusinessDayConvention.MODIFIED_FOLLOWING:
        nxt = _walk(cal, d, +1)
        return nxt if nxt.month == d.month else _walk(cal, d, -1)
    if convention is BusinessDayConvention.MODIFIED_PRECEDING:
        prv = _walk(cal, d, -1)
        return prv if prv.month == d.month else _walk(cal, d, +1)
    raise ValueError(f"unhandled business-day convention {convention!r}")  # pragma: no cover


def _walk(cal: Calendar, d: date, step: int) -> date:
    cur = d
    # A 14-day bound is generous: no real calendar has a two-week closure, and
    # an unbounded loop here would turn a bad holiday set into a hang.
    for _ in range(14):
        cur += timedelta(days=step)
        if cal.is_business_day(cur):
            return cur
    raise ValueError(f"calendar {cal.name!r} has no business day within 14 days of {d}")


_MONTH_LENGTHS = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    """Length of a month without the overhead of :func:`calendar.monthrange`.

    Schedule generation calls this on the order of 100 times per bond; the
    stdlib version allocates and goes through ``datetime`` internals, and
    showed up as ~18% of universe-build time in the profiler.
    """
    if month == 2 and (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)):
        return 29
    return _MONTH_LENGTHS[month]


def add_months(d: date, months: int, *, eom: bool = False) -> date:
    """Add ``months`` calendar months, clamping the day to month length.

    ``eom=True`` applies the end-of-month roll: if ``d`` is the last day of its
    month, the result is the last day of the target month.  This is the rule
    that makes a 31-Aug semi-annual bond pay on 28/29-Feb rather than 28-Feb
    every year.
    """
    total = d.month - 1 + months
    year = d.year + total // 12
    month = total % 12 + 1
    last = days_in_month(year, month)
    if eom and d.day == days_in_month(d.year, d.month):
        return date(year, month, last)
    return date(year, month, d.day if d.day < last else last)
