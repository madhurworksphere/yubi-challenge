"""Core pricing: price<->yield, with analytic first and second derivatives.

Design notes
------------
*Exponent grid.*  Everything reduces to a vector of exponents ``n_i`` measured
in **coupon periods** and a vector of cash-flow amounts.  Under the street
convention ``n_i = w + i`` where ``w`` is the remaining fraction of the current
coupon period.  Once that grid exists, price, dP/dy and d2P/dy2 are the same
three summations for every bond in the universe, which is what lets the batch
engine vectorise cleanly.

*Monotonicity.*  ``P(y)`` is strictly decreasing in ``y`` for any bond with
non-negative cash flows and ``y > -f``.  The solver exploits this for a
guaranteed-convergence bracket, and :mod:`tests.test_invariants` asserts it as
a property.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from fractions import Fraction

from .cashflows import CashFlow, accrued_interest, future_cashflows
from .conventions import Frequency, YieldConvention
from .daycount import year_fraction
from .schedule import build_schedule
from .termsheet import TermSheet

__all__ = [
    "PricingGrid",
    "SolverDiagnostics",
    "YieldSolverError",
    "clean_price",
    "dirty_price",
    "price_from_yield",
    "pricing_grid",
    "yield_from_price",
]

_DEFAULT_TOL = 1e-13
_MAX_NEWTON_ITERS = 60
_MAX_BISECTION_ITERS = 400


class YieldSolverError(RuntimeError):
    """Raised when the yield solver cannot bracket or converge."""


@dataclass(frozen=True, slots=True)
class PricingGrid:
    """Cash-flow amounts and discount exponents for one bond at one settlement.

    Attributes
    ----------
    amounts:
        Cash flows per 100 face, in payment order.
    exponents:
        Discount exponents in coupon periods (``n_i``).
    periods_per_year:
        ``f``; 1 for a zero-coupon bond quoted annually.
    simple_last:
        True when the bond is in its final period and the yield convention
        says to quote it on simple interest.
    accrued:
        Accrued interest per 100 face at settlement (signed).
    """

    amounts: tuple[float, ...]
    exponents: tuple[float, ...]
    periods_per_year: int
    simple_last: bool
    accrued: float
    exact_amounts: tuple[Fraction, ...]
    exact_exponents: tuple[Fraction, ...]
    exact_accrued: Fraction

    def __len__(self) -> int:
        return len(self.amounts)


def _exponents_exact(ts: TermSheet, settlement: date, flows: Sequence[CashFlow]) -> list[Fraction]:
    """Discount exponents in coupon periods, exactly."""
    if ts.frequency is Frequency.ZERO:
        # Zero-coupon bonds are quoted on an annually compounded basis over the
        # instrument's own day-count time.  f = 1 so "periods" are years.
        return [
            year_fraction(
                ts.day_count,
                settlement,
                cf.payment_date,
                termination=ts.maturity_date,
                eom_adjust=ts.eom_roll,
            )
            for cf in flows
        ]

    sched = build_schedule(ts)
    period = sched.period_containing(settlement)
    f = int(ts.frequency)

    if period is None:
        # Settlement before issue (forward-dated) or on/after maturity.
        if settlement < sched.accrual_start:
            period = sched[0]
        else:
            raise ValueError(f"settlement {settlement} is on or after maturity {ts.maturity_date}")

    if ts.yield_convention is YieldConvention.TRUE:
        w = (
            year_fraction(
                ts.day_count,
                settlement,
                period.accrual_end,
                period_start=period.accrual_start,
                period_end=period.accrual_end,
                frequency=ts.frequency,
                termination=ts.maturity_date,
                eom_adjust=ts.eom_roll,
            )
            * f
        )
    else:
        # Street convention: ICMA period fraction regardless of the accrual
        # day count, i.e. remaining days / period days.
        w = Fraction(
            (period.accrual_end - max(settlement, period.accrual_start)).days,
            (period.accrual_end - period.accrual_start).days,
        )

    # Index future coupons on the regular grid so that a dropped ex-dividend
    # coupon does not shift the exponents of everything behind it.
    base = period.index
    return [Fraction(cf.period_index - base) + w for cf in flows]


def pricing_grid(ts: TermSheet, settlement: date) -> PricingGrid:
    """Build the exact + float pricing grid for ``ts`` at ``settlement``."""
    flows = list(future_cashflows(ts, settlement))
    if not flows:
        raise ValueError(f"no remaining cash flows for {ts.identifier or 'bond'} at {settlement}")

    exps = _exponents_exact(ts, settlement, flows)
    acc = accrued_interest(ts, settlement)
    f = 1 if ts.frequency is Frequency.ZERO else int(ts.frequency)

    simple_last = (
        ts.yield_convention is YieldConvention.SIMPLE_LAST_PERIOD
        and len({cf.payment_date for cf in flows}) == 1
    )

    return PricingGrid(
        amounts=tuple(float(cf.amount) for cf in flows),
        exponents=tuple(float(e) for e in exps),
        periods_per_year=f,
        simple_last=simple_last,
        accrued=float(acc),
        exact_amounts=tuple(cf.amount for cf in flows),
        exact_exponents=tuple(exps),
        exact_accrued=acc,
    )


# --------------------------------------------------------------------------- #
# price from yield
# --------------------------------------------------------------------------- #
def _grid_pv(grid: PricingGrid, y: float) -> float:
    f = grid.periods_per_year
    if grid.simple_last:
        t = grid.exponents[0] / f
        denom = 1.0 + y * t
        if denom <= 0.0:
            return math.inf
        return sum(grid.amounts) / denom

    base = 1.0 + y / f
    if base <= 0.0:
        return math.inf
    total = 0.0
    try:
        for a, n in zip(grid.amounts, grid.exponents):
            total += a * base ** (-n)
    except OverflowError:
        # Deeply negative yields on a long monthly bond overflow float64.
        # Mathematically the price diverges to +inf there, so returning inf
        # keeps the solver's bracketing logic correct instead of crashing it.
        return math.inf
    return total


def _grid_pv_derivs(grid: PricingGrid, y: float) -> tuple[float, float, float]:
    """Return ``(P, dP/dy, d2P/dy2)`` analytically."""
    f = grid.periods_per_year
    if grid.simple_last:
        t = grid.exponents[0] / f
        c = sum(grid.amounts)
        denom = 1.0 + y * t
        return c / denom, -c * t / denom**2, 2.0 * c * t * t / denom**3

    base = 1.0 + y / f
    p = d1 = d2 = 0.0
    for a, n in zip(grid.amounts, grid.exponents):
        df = base ** (-n)
        p += a * df
        d1 += -a * (n / f) * df / base
        d2 += a * (n * (n + 1.0) / (f * f)) * df / (base * base)
    return p, d1, d2


def dirty_price(ts: TermSheet, settlement: date, ytm: float) -> float:
    """Dirty (full) price per 100 face for a given yield."""
    return _grid_pv(pricing_grid(ts, settlement), ytm)


def clean_price(ts: TermSheet, settlement: date, ytm: float) -> float:
    """Clean (quoted) price per 100 face = dirty - accrued."""
    grid = pricing_grid(ts, settlement)
    return _grid_pv(grid, ytm) - grid.accrued


def price_from_yield(ts: TermSheet, settlement: date, ytm: float) -> tuple[float, float, float]:
    """``(clean, dirty, accrued)`` per 100 face."""
    grid = pricing_grid(ts, settlement)
    d = _grid_pv(grid, ytm)
    return d - grid.accrued, d, grid.accrued


# --------------------------------------------------------------------------- #
# yield from price
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, slots=True)
class SolverDiagnostics:
    """Convergence evidence for the yield solver - surfaced, never hidden."""

    iterations: int
    residual: float
    method: str
    bracketed: bool


def yield_from_price(
    ts: TermSheet,
    settlement: date,
    price: float,
    *,
    dirty: bool = False,
    tol: float = _DEFAULT_TOL,
    guess: float | None = None,
    diagnostics: bool = False,
):
    """Solve for the yield that reproduces ``price``.

    Safeguarded Newton: an analytic-derivative Newton step is taken whenever it
    stays inside the current bracket and reduces the residual; otherwise the
    step falls back to bisection.  Because ``P(y)`` is strictly monotone the
    bracket can always be found by geometric expansion, so the solver
    terminates for every attainable price.

    Parameters
    ----------
    price:
        Clean price per 100 face, unless ``dirty=True``.
    tol:
        Absolute tolerance on the price residual.
    guess:
        Optional starting point; defaults to a current-yield approximation,
        which puts Newton within a few basis points for typical bonds.

    Raises
    ------
    YieldSolverError
        If the target price lies outside the attainable range of ``P(y)``.
    """
    grid = pricing_grid(ts, settlement)
    target = price if dirty else price + grid.accrued

    if target <= 0.0:
        raise YieldSolverError(f"non-positive dirty price target {target!r}")

    # Scale the absolute tolerance with the price magnitude: 1e-13 absolute on
    # a 1000-handle price is below float64 resolution and would spin the
    # solver to its iteration cap for no accuracy gain.
    atol = tol * max(1.0, abs(target))

    def residual(y: float) -> float:
        return _grid_pv(grid, y) - target

    f = grid.periods_per_year
    floor = -0.999 * f

    # Bracket by geometric expansion from near zero rather than jumping to the
    # singularity: evaluating a 30y monthly bond at y = -0.98f overflows
    # float64 long before it tells us anything useful.
    lo = -0.01
    for _ in range(60):
        if residual(lo) >= 0.0:
            break
        lo = max(lo * 4.0, floor)
        if lo <= floor:
            if residual(floor) < 0.0:
                raise YieldSolverError(
                    f"dirty price {target:.10f} exceeds the maximum attainable "
                    f"{_grid_pv(grid, floor):.10f} at the yield floor {floor:.6f}"
                )
            lo = floor
            break
    else:  # pragma: no cover - defensive
        raise YieldSolverError("failed to bracket the yield from below")

    hi = max(0.01, lo + 0.01)
    expand = 0
    while residual(hi) > 0.0:
        hi *= 2.0
        expand += 1
        if expand > 60:
            raise YieldSolverError("failed to bracket the yield from above")

    y = guess if guess is not None else _initial_guess(grid, target)
    y = min(max(y, lo + 1e-12), hi)

    method = "newton"
    iterations = 0
    for _ in range(_MAX_NEWTON_ITERS):
        iterations += 1
        p, d1, _unused = _grid_pv_derivs(grid, y)
        r = p - target
        if abs(r) <= atol:
            break
        # Maintain the bracket from the sign of the residual: P is decreasing,
        # so a positive residual means the true yield is above y.
        if r > 0.0:
            lo = max(lo, y)
        else:
            hi = min(hi, y)
        if d1 == 0.0 or not math.isfinite(d1):
            y = 0.5 * (lo + hi)
            method = "bisection"
            continue
        y_new = y - r / d1
        if not (lo < y_new < hi) or not math.isfinite(y_new):
            y_new = 0.5 * (lo + hi)
            method = "safeguarded"
        if y_new == y:
            break
        y = y_new

    if abs(_grid_pv(grid, y) - target) > atol:
        # Guaranteed finisher: the bracket is valid, so bisection converges
        # unconditionally.  Newton is an optimisation, never a dependency.
        method = "bisection"
        for _ in range(_MAX_BISECTION_ITERS):
            iterations += 1
            mid = 0.5 * (lo + hi)
            r = residual(mid)
            y = mid
            if abs(r) <= atol or hi - lo < 1e-16:
                break
            if r > 0.0:
                lo = mid
            else:
                hi = mid

    if diagnostics:
        return y, SolverDiagnostics(
            iterations=iterations,
            residual=residual(y),
            method=method,
            bracketed=True,
        )
    return y


def _initial_guess(grid: PricingGrid, target: float) -> float:
    """Current-yield style seed: coupon income over price, plus pull-to-par."""
    f = grid.periods_per_year
    n_years = grid.exponents[-1] / f
    total = sum(grid.amounts)
    redemption = grid.amounts[-1]
    coupon_income = total - redemption
    if n_years <= 0:
        return 0.05
    annual_coupon = coupon_income / n_years
    pull = (redemption - target) / n_years
    return max((annual_coupon + pull) / max(target, 1e-6), -0.5 * f + 1e-6)
