"""Cash-flow materialisation and accrued interest.

Amounts are carried as exact :class:`~fractions.Fraction` values per 100 face.
Rounding to a settlement currency amount happens once, at the boundary, in
:mod:`bondlab.pricing` - never inside the accumulation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from fractions import Fraction
from functools import lru_cache

from .conventions import DayCount, Frequency
from .schedule import CouponPeriod, Schedule, accrual_factor, build_schedule
from .termsheet import TermSheet

__all__ = ["CashFlow", "CashFlowKind", "accrued_interest", "cashflows", "is_ex_dividend"]


class CashFlowKind(str, Enum):
    COUPON = "COUPON"
    REDEMPTION = "REDEMPTION"


@dataclass(frozen=True, slots=True)
class CashFlow:
    """A single payment, quoted per 100 face."""

    payment_date: date
    amount: Fraction
    kind: CashFlowKind
    accrual_start: date
    accrual_end: date
    period_index: int


@lru_cache(maxsize=1 << 12)
def _rate_fraction(ts: TermSheet) -> Fraction:
    """Coupon rate as an exact Fraction, memoised per term sheet."""
    return Fraction(ts.coupon_rate)


@lru_cache(maxsize=1 << 12)
def _rate_per_100(ts: TermSheet) -> Fraction:
    """``coupon_rate * 100``, memoised: hoisted out of the per-period loop."""
    return _rate_fraction(ts) * 100


@lru_cache(maxsize=1 << 12)
def _regular_coupon(ts: TermSheet) -> Fraction:
    """Coupon of a *regular* ICMA period: exactly ``rate * 100 / f``."""
    return _rate_per_100(ts) / int(ts.frequency)


def _coupon_amount(ts: TermSheet, period: CouponPeriod) -> Fraction:
    """Coupon per 100 face for one accrual period (exact)."""
    if ts.is_zero_coupon:
        return Fraction(0)
    if ts.day_count is DayCount.ACT_ACT_ICMA and not period.is_stub:
        return _regular_coupon(ts)
    af = accrual_factor(ts, period, period.accrual_start, period.accrual_end)
    return _rate_per_100(ts) * af


def cashflows(ts: TermSheet) -> tuple[CashFlow, ...]:
    """All contractual cash flows of ``ts``, per 100 face, in date order."""
    return _cashflows_cached(ts)


@lru_cache(maxsize=1 << 14)
def _cashflows_cached(ts: TermSheet) -> tuple[CashFlow, ...]:
    sched: Schedule = build_schedule(ts)
    out: list[CashFlow] = []
    for p in sched:
        amt = _coupon_amount(ts, p)
        if amt != 0:
            out.append(
                CashFlow(
                    payment_date=p.payment_date,
                    amount=amt,
                    kind=CashFlowKind.COUPON,
                    accrual_start=p.accrual_start,
                    accrual_end=p.accrual_end,
                    period_index=p.index,
                )
            )
    last = sched[-1]
    out.append(
        CashFlow(
            payment_date=last.payment_date,
            amount=Fraction(ts.redemption),
            kind=CashFlowKind.REDEMPTION,
            accrual_start=last.accrual_start,
            accrual_end=last.accrual_end,
            period_index=last.index,
        )
    )
    out.sort(key=lambda cf: (cf.payment_date, cf.kind is CashFlowKind.REDEMPTION))
    return tuple(out)


def is_ex_dividend(ts: TermSheet, settlement: date) -> bool:
    """Whether a trade settling on ``settlement`` trades ex-coupon.

    Inside the ex-dividend window the buyer does not receive the imminent
    coupon, so accrued interest turns negative (the buyer is compensated) and
    the next coupon is excluded from the discounted value.
    """
    if ts.ex_dividend_days <= 0 or ts.is_zero_coupon:
        return False
    sched = build_schedule(ts)
    period = sched.period_containing(settlement)
    if period is None:
        return False
    ex_date = ts.calendar.add_business_days(period.payment_date, -ts.ex_dividend_days)
    return settlement >= ex_date


def accrued_interest(ts: TermSheet, settlement: date) -> Fraction:
    """Accrued interest per 100 face at ``settlement`` (exact).

    Returns a negative value inside the ex-dividend window, which is the
    market convention: the seller keeps the coupon and rebates the buyer the
    interest accruing from settlement to the coupon date.
    """
    if ts.is_zero_coupon:
        return Fraction(0)
    sched = build_schedule(ts)
    if settlement <= sched.accrual_start:
        return Fraction(0)
    if settlement >= sched.accrual_end:
        return Fraction(0)

    period = sched.period_containing(settlement)
    if period is None:  # pragma: no cover - guarded above
        return Fraction(0)

    rate100 = _rate_per_100(ts)
    if is_ex_dividend(ts, settlement):
        af = accrual_factor(ts, period, settlement, period.accrual_end)
        return -rate100 * af
    af = accrual_factor(ts, period, period.accrual_start, settlement)
    return rate100 * af


def future_cashflows(ts: TermSheet, settlement: date) -> Sequence[CashFlow]:
    """Cash flows the buyer actually receives when settling on ``settlement``.

    Excludes anything paying on or before settlement, and - when the trade is
    ex-dividend - the imminent coupon as well.
    """
    flows = [cf for cf in cashflows(ts) if cf.payment_date > settlement]
    if is_ex_dividend(ts, settlement) and flows:
        sched = build_schedule(ts)
        period = sched.period_containing(settlement)
        if period is not None:
            flows = [
                cf
                for cf in flows
                if not (cf.kind is CashFlowKind.COUPON and cf.period_index == period.index)
            ]
    return flows


def coupons_per_year(ts: TermSheet) -> int:
    return 1 if ts.frequency is Frequency.ZERO else int(ts.frequency)
