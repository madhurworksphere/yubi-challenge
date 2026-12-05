"""Coupon schedule generation, including ICMA quasi-periods for stubs.

The subtle part of this module is stub handling.  A short or long first/last
coupon period is *not* simply ``coupon_rate / frequency``: under ICMA Rule 251
the irregular period is decomposed into *quasi-coupon periods* - notional
regular periods anchored on the regular schedule - and the accrual factor is
the sum of the day-count fractions of the overlaps.  Getting this wrong is a
few basis points of error on every stubbed bond, which is exactly the class of
defect this engine is built to make impossible.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache

from .calendars import add_months
from .conventions import DayCount, Frequency, StubPosition
from .daycount import year_fraction
from .termsheet import TermSheet

__all__ = ["CouponPeriod", "Schedule", "build_schedule"]


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    """One accrual period and the payment date it settles on."""

    index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool
    quasi_periods: tuple[tuple[date, date], ...]
    """Notional regular periods (ICMA) covering ``[accrual_start, accrual_end]``.

    For a regular period this is a single element equal to the period itself.
    """

    def contains(self, d: date) -> bool:
        """Half-open containment ``[accrual_start, accrual_end)``."""
        return self.accrual_start <= d < self.accrual_end


@dataclass(frozen=True, slots=True)
class Schedule:
    """Full coupon schedule of a bond."""

    periods: tuple[CouponPeriod, ...]
    stub_position: StubPosition

    def __len__(self) -> int:
        return len(self.periods)

    def __iter__(self):
        return iter(self.periods)

    def __getitem__(self, i: int) -> CouponPeriod:
        return self.periods[i]

    @property
    def accrual_start(self) -> date:
        return self.periods[0].accrual_start

    @property
    def accrual_end(self) -> date:
        return self.periods[-1].accrual_end

    def period_containing(self, d: date) -> CouponPeriod | None:
        """Period whose half-open accrual window contains ``d``.

        Binary search; ``None`` when ``d`` sits outside the bond's life.  The
        maturity date itself returns ``None`` (nothing accrues after
        redemption).
        """
        lo, hi = 0, len(self.periods) - 1
        if d < self.periods[0].accrual_start or d >= self.periods[-1].accrual_end:
            return None
        while lo <= hi:
            mid = (lo + hi) // 2
            p = self.periods[mid]
            if d < p.accrual_start:
                hi = mid - 1
            elif d >= p.accrual_end:
                lo = mid + 1
            else:
                return p
        return None  # pragma: no cover - unreachable given the bounds check

    def remaining(self, settlement: date) -> Sequence[CouponPeriod]:
        """Periods whose payment date is strictly after ``settlement``."""
        return [p for p in self.periods if p.payment_date > settlement]


def _regular_grid(anchor_end: date, anchor_start: date, months: int, eom: bool) -> list[date]:
    """Dates stepping back from ``anchor_end`` to (but not past) ``anchor_start``."""
    grid = [anchor_end]
    cur = anchor_end
    # Bound the loop: a monthly 100-year bond is 1200 periods; 5000 is slack
    # enough to be unreachable in practice yet still terminate on bad input.
    for _ in range(5000):
        prev = add_months(cur, -months, eom=eom)
        if prev <= anchor_start:
            break
        grid.append(prev)
        cur = prev
    else:  # pragma: no cover - defensive
        raise ValueError("coupon schedule did not terminate; check issue/maturity dates")
    grid.append(anchor_start)
    grid.reverse()
    return grid


def _quasi_periods(
    start: date, end: date, months: int, eom: bool, *, anchor: str
) -> tuple[tuple[date, date], ...]:
    """Decompose ``[start, end]`` into notional regular periods.

    ``anchor='end'`` steps backwards from ``end`` (front stubs: the notional
    periods are aligned with the regular schedule that follows).
    ``anchor='start'`` steps forwards from ``start`` (back stubs).
    """
    segments: list[tuple[date, date]] = []
    if anchor == "end":
        cur_end = end
        for _ in range(5000):
            cur_start = add_months(cur_end, -months, eom=eom)
            segments.append((cur_start, cur_end))
            if cur_start <= start:
                break
            cur_end = cur_start
        else:  # pragma: no cover - defensive
            raise ValueError("quasi-period decomposition did not terminate")
        segments.reverse()
    else:
        cur_start = start
        for _ in range(5000):
            cur_end = add_months(cur_start, months, eom=eom)
            segments.append((cur_start, cur_end))
            if cur_end >= end:
                break
            cur_start = cur_end
        else:  # pragma: no cover - defensive
            raise ValueError("quasi-period decomposition did not terminate")
    return tuple(segments)


def _classify_stub(periods: Sequence[tuple[date, date]], months: int, eom: bool) -> StubPosition:
    if len(periods) < 2:
        return StubPosition.NONE
    first_start, first_end = periods[0]
    last_start, last_end = periods[-1]

    if add_months(first_end, -months, eom=eom) != first_start:
        return (
            StubPosition.SHORT_FRONT
            if first_start > add_months(first_end, -months, eom=eom)
            else StubPosition.LONG_FRONT
        )
    if add_months(last_start, months, eom=eom) != last_end:
        return (
            StubPosition.SHORT_BACK
            if last_end < add_months(last_start, months, eom=eom)
            else StubPosition.LONG_BACK
        )
    return StubPosition.NONE


def build_schedule(ts: TermSheet) -> Schedule:
    """Build the coupon schedule for ``ts``.

    Results are memoised on the term sheet (which is frozen and hashable), so
    repricing the same bond across a yield grid pays schedule construction
    once.
    """
    return _build_schedule_cached(ts)


@lru_cache(maxsize=1 << 14)
def _build_schedule_cached(ts: TermSheet) -> Schedule:
    if ts.frequency is Frequency.ZERO:
        period = CouponPeriod(
            index=0,
            accrual_start=ts.issue_date,
            accrual_end=ts.maturity_date,
            payment_date=ts.calendar.adjust(ts.maturity_date, ts.business_day_convention),
            is_stub=False,
            quasi_periods=((ts.issue_date, ts.maturity_date),),
        )
        return Schedule(periods=(period,), stub_position=StubPosition.NONE)

    months = ts.frequency.months
    eom = ts.eom_roll

    regular_start = ts.first_coupon_date or ts.issue_date
    regular_end = ts.penultimate_coupon_date or ts.maturity_date

    if regular_end <= regular_start:
        # Single-period bond (e.g. a 6M bill issued with one coupon).
        unadjusted = [ts.issue_date, ts.maturity_date]
    else:
        grid = _regular_grid(regular_end, regular_start, months, eom)
        unadjusted = list(grid)
        if unadjusted[0] != ts.issue_date:
            unadjusted.insert(0, ts.issue_date)
        if unadjusted[-1] != ts.maturity_date:
            unadjusted.append(ts.maturity_date)

    raw_periods = list(zip(unadjusted[:-1], unadjusted[1:]))
    if any(e <= s for s, e in raw_periods):
        raise ValueError(f"non-monotonic coupon schedule generated for {ts.identifier or ts}")

    stub = _classify_stub(raw_periods, months, eom)

    periods: list[CouponPeriod] = []
    for i, (s, e) in enumerate(raw_periods):
        regular = add_months(e, -months, eom=eom) == s
        if regular:
            quasi: tuple[tuple[date, date], ...] = ((s, e),)
        else:
            # Front stubs anchor on the following regular date; back stubs on
            # the preceding one.
            anchor = "end" if i == 0 else "start"
            quasi = _quasi_periods(s, e, months, eom, anchor=anchor)
        periods.append(
            CouponPeriod(
                index=i,
                accrual_start=s,
                accrual_end=e,
                payment_date=ts.calendar.adjust(e, ts.business_day_convention),
                is_stub=not regular,
                quasi_periods=quasi,
            )
        )

    return Schedule(periods=tuple(periods), stub_position=stub)


def accrual_factor(ts: TermSheet, period: CouponPeriod, start: date, end: date) -> Fraction:
    """Exact accrual factor over ``[start, end]`` inside ``period``.

    For period-dependent conventions (ACT/ACT ICMA) the interval is split
    across the period's quasi-periods and each slice is measured against its
    own notional period, per ICMA Rule 251.
    """
    if end < start:
        raise ValueError(f"accrual interval reversed: {start} > {end}")
    if start == end:
        return Fraction(0)

    if (
        ts.day_count is DayCount.ACT_ACT_ICMA
        and not period.is_stub
        and start == period.accrual_start
        and end == period.accrual_end
    ):
        # Fast path for the overwhelmingly common case.  ICMA over a full
        # regular period is exactly 1/f by construction; computing it through
        # the general quasi-period sum costs several large-denominator
        # Fraction reductions per coupon for a result we can write down.
        return Fraction(1, int(ts.frequency))

    if not ts.day_count.is_period_dependent:
        return year_fraction(
            ts.day_count,
            start,
            end,
            termination=ts.maturity_date,
            eom_adjust=ts.eom_roll,
        )

    total = Fraction(0)
    for qs, qe in period.quasi_periods:
        lo = max(start, qs)
        hi = min(end, qe)
        if hi <= lo:
            continue
        total += year_fraction(
            ts.day_count,
            lo,
            hi,
            period_start=qs,
            period_end=qe,
            frequency=ts.frequency,
            termination=ts.maturity_date,
        )
    return total
