"""Zero curve, bootstrapping, curve-based pricing and Z-spread.

Interpolation is **log-linear in the discount factor**, i.e. piecewise-constant
instantaneous forward rates.  That choice is deliberate:

* it is arbitrage-free by construction (discount factors stay monotone and
  positive for non-negative forwards);
* it is local, so bumping one pillar perturbs exactly two forward buckets,
  which keeps key-rate risk interpretable;
* linear-in-zero-rate interpolation, the common alternative, produces
  oscillating forwards and is the usual culprit behind "the 7y point moved
  when I bumped the 10y" bug reports.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from .cashflows import future_cashflows
from .conventions import DayCount
from .daycount import year_fraction
from .pricing import pricing_grid
from .termsheet import TermSheet

__all__ = ["ZeroCurve", "bootstrap_from_par", "price_from_curve", "z_spread"]

_CURVE_DAYCOUNT = DayCount.ACT_365F


@dataclass(frozen=True, slots=True)
class ZeroCurve:
    """Continuously-compounded zero curve anchored at ``reference_date``.

    Attributes
    ----------
    times:
        Pillar times in years, strictly increasing, all > 0.
    zeros:
        Continuously-compounded zero rates at each pillar.
    """

    reference_date: date
    times: tuple[float, ...]
    zeros: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.times) != len(self.zeros):
            raise ValueError("times and zeros must have equal length")
        if not self.times:
            raise ValueError("curve needs at least one pillar")
        if any(t <= 0 for t in self.times):
            raise ValueError("pillar times must be strictly positive")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("pillar times must be strictly increasing")

    # ------------------------------------------------------------------ #
    def time_to(self, d: date) -> float:
        return float(year_fraction(_CURVE_DAYCOUNT, self.reference_date, d))

    def zero_rate(self, t: float) -> float:
        """Zero rate at ``t`` implied by log-linear discount interpolation."""
        if t <= 0:
            return self.zeros[0]
        return -math.log(self.discount(t)) / t

    def discount(self, t: float) -> float:
        """Discount factor to time ``t`` (years)."""
        if t <= 0.0:
            return 1.0
        times, zeros = self.times, self.zeros
        if t <= times[0]:
            # Flat-forward extrapolation from the origin to the first pillar.
            return math.exp(-zeros[0] * t)
        if t >= times[-1]:
            # Flat forward beyond the last pillar: f_inf = d(z*t)/dt on the
            # final bucket, extended.
            if len(times) == 1:
                return math.exp(-zeros[-1] * t)
            f = (zeros[-1] * times[-1] - zeros[-2] * times[-2]) / (times[-1] - times[-2])
            return math.exp(-(zeros[-1] * times[-1] + f * (t - times[-1])))
        i = bisect.bisect_left(times, t)
        t0, t1 = times[i - 1], times[i]
        l0, l1 = -zeros[i - 1] * t0, -zeros[i] * t1
        w = (t - t0) / (t1 - t0)
        return math.exp(l0 + w * (l1 - l0))

    def forward(self, t1: float, t2: float) -> float:
        """Continuously-compounded forward rate between ``t1`` and ``t2``."""
        if t2 <= t1:
            raise ValueError("t2 must exceed t1")
        return (math.log(self.discount(t1)) - math.log(self.discount(t2))) / (t2 - t1)

    def bumped(self, pillar_index: int, bp: float) -> ZeroCurve:
        """Copy of the curve with one pillar shifted by ``bp`` basis points."""
        zs = list(self.zeros)
        zs[pillar_index] += bp * 1e-4
        return ZeroCurve(self.reference_date, self.times, tuple(zs))

    def parallel_shift(self, bp: float) -> ZeroCurve:
        return ZeroCurve(self.reference_date, self.times, tuple(z + bp * 1e-4 for z in self.zeros))


# --------------------------------------------------------------------------- #
def price_from_curve(
    ts: TermSheet, settlement: date, curve: ZeroCurve, spread: float = 0.0
) -> tuple[float, float, float]:
    """``(clean, dirty, accrued)`` discounting on ``curve`` plus ``spread``.

    ``spread`` is a continuously-compounded Z-spread applied uniformly across
    the curve.
    """
    grid = pricing_grid(ts, settlement)
    flows = list(future_cashflows(ts, settlement))
    dirty = 0.0
    for cf in flows:
        t = curve.time_to(cf.payment_date)
        if t <= 0:
            continue
        dirty += float(cf.amount) * curve.discount(t) * math.exp(-spread * t)
    return dirty - grid.accrued, dirty, grid.accrued


def z_spread(
    ts: TermSheet,
    settlement: date,
    curve: ZeroCurve,
    clean: float,
    *,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    """Continuously-compounded Z-spread reproducing ``clean``.

    The PV is strictly decreasing in the spread, so a bracketed bisection is
    unconditionally convergent; no Newton seed can send it to a wrong root.
    """
    grid = pricing_grid(ts, settlement)
    target = clean + grid.accrued

    def pv(s: float) -> float:
        return price_from_curve(ts, settlement, curve, s)[1]

    lo, hi = -0.5, 0.5
    expand = 0
    while pv(hi) > target:
        hi *= 2.0
        expand += 1
        if expand > 40:
            raise ValueError("failed to bracket Z-spread from above")
    expand = 0
    while pv(lo) < target:
        lo *= 2.0
        expand += 1
        if expand > 40:
            raise ValueError("failed to bracket Z-spread from below")

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        diff = pv(mid) - target
        if abs(diff) <= tol:
            return mid
        if diff > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bootstrap_from_par(
    reference_date: date,
    par_quotes: Sequence[tuple[date, float, int]],
    *,
    tol: float = 1e-14,
) -> ZeroCurve:
    """Bootstrap a zero curve from par-coupon quotes.

    Parameters
    ----------
    par_quotes:
        ``(maturity, par_rate, frequency)`` triples, strictly increasing in
        maturity.  ``par_rate`` is the annual coupon that prices the bond at
        exactly 100.

    Notes
    -----
    Each pillar is solved sequentially: everything before it is already
    pinned, so the unknown enters only through the final discount factor and
    a one-dimensional bisection suffices.

    The par instrument's cash flows come from the *real* schedule generator,
    not from an idealised ``t - k/f`` time grid.  That matters: an idealised
    grid disagrees with the actual payment dates by up to a day per coupon,
    and the bootstrap then silently absorbs the mismatch into the zero rates -
    so the curve no longer reprices its own inputs at par.  Building the
    pillars from :func:`bondlab.cashflows.cashflows` makes
    "reprices its inputs to 100" an identity rather than an approximation,
    which :mod:`tests.test_curve` asserts to 1e-9.
    """
    from decimal import Decimal

    from .conventions import Frequency
    from .termsheet import TermSheet

    times: list[float] = []
    zeros: list[float] = []

    for maturity, par_rate, freq in par_quotes:
        t_n = float(year_fraction(_CURVE_DAYCOUNT, reference_date, maturity))
        if t_n <= 0:
            raise ValueError(f"par quote maturity {maturity} is not after the reference date")
        if times and t_n <= times[-1]:
            raise ValueError("par quotes must be strictly increasing in maturity")

        par_bond = TermSheet(
            issue_date=reference_date,
            maturity_date=maturity,
            coupon_rate=Decimal(repr(par_rate)),
            frequency=Frequency(freq),
            day_count=_CURVE_DAYCOUNT,
            settlement_lag=0,
            identifier=f"PAR-{maturity.isoformat()}",
        )
        flows = [
            (
                float(year_fraction(_CURVE_DAYCOUNT, reference_date, cf.payment_date)),
                float(cf.amount),
            )
            for cf in future_cashflows(par_bond, reference_date)
        ]

        def price(z_n: float, flows=flows, t_n=t_n) -> float:
            trial = ZeroCurve(reference_date, (*times, t_n), (*zeros, z_n))
            return sum(a * trial.discount(t) for t, a in flows)

        lo, hi = -0.5, 1.0
        while price(hi) > 100.0:
            hi *= 2.0
            if hi > 64:
                raise ValueError("par bootstrap failed to bracket")
        while price(lo) < 100.0:
            lo *= 2.0
            if lo < -8:
                raise ValueError("par bootstrap failed to bracket")
        for _ in range(300):
            mid = 0.5 * (lo + hi)
            diff = price(mid) - 100.0
            if abs(diff) <= tol:
                break
            if diff > 0:
                lo = mid
            else:
                hi = mid
        times.append(t_n)
        zeros.append(0.5 * (lo + hi))

    return ZeroCurve(reference_date, tuple(times), tuple(zeros))


def key_rate_curve_durations(
    ts: TermSheet, settlement: date, curve: ZeroCurve, bp: float = 1.0
) -> dict[float, float]:
    """Pillar-wise key-rate durations by bumping each curve pillar."""
    base = price_from_curve(ts, settlement, curve)[1]
    out: dict[float, float] = {}
    for i, t in enumerate(curve.times):
        up = price_from_curve(ts, settlement, curve.bumped(i, bp))[1]
        out[t] = -(up - base) / (base * bp * 1e-4)
    return out
