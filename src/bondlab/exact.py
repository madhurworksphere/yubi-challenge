"""Arbitrary-precision reference pricer.

This is the oracle.  It is deliberately slow and deliberately simple: exact
:class:`~fractions.Fraction` cash flows and exponents, discounted in
:class:`~decimal.Decimal` at 60 significant digits.  The fast float64 path in
:mod:`bondlab.pricing` and the vectorised path in :mod:`bondlab.engine` are
both validated against it to 1e-10 per 100 face.

Two implementations that agree to ten decimals on thousands of randomly
generated term sheets is a much stronger correctness claim than either one
plus a handful of hand-checked examples.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from decimal import Decimal, localcontext
from fractions import Fraction

from .pricing import pricing_grid
from .termsheet import TermSheet

__all__ = [
    "REFERENCE_PRECISION",
    "exact_clean_price",
    "exact_dirty_price",
    "exact_yield_from_price",
    "high_precision",
]

REFERENCE_PRECISION = 60


@contextmanager
def high_precision(prec: int = REFERENCE_PRECISION) -> Iterator[None]:
    """Context manager running the block at ``prec`` significant digits."""
    with localcontext() as ctx:
        ctx.prec = prec
        yield


def _dec(x: Fraction, prec: int) -> Decimal:
    """Exact rational -> Decimal at ``prec`` digits."""
    with localcontext() as ctx:
        ctx.prec = prec
        return Decimal(x.numerator) / Decimal(x.denominator)


def _pow(base: Decimal, exponent: Decimal, prec: int) -> Decimal:
    """``base ** exponent`` for positive ``base`` via ln/exp at ``prec`` digits.

    ``Decimal.__pow__`` only guarantees exactness for integral exponents, so
    for the fractional first-period exponent we go through ln/exp with guard
    digits and round back.
    """
    if base <= 0:
        raise ValueError(f"non-positive discount base {base}")
    if exponent == 0:
        return Decimal(1)
    with localcontext() as ctx:
        ctx.prec = prec + 10
        return +(exponent * base.ln()).exp()


def exact_dirty_price(
    ts: TermSheet, settlement: date, ytm: Decimal, *, prec: int = REFERENCE_PRECISION
) -> Decimal:
    """Reference dirty price per 100 face."""
    grid = pricing_grid(ts, settlement)
    with localcontext() as ctx:
        ctx.prec = prec
        f = Decimal(grid.periods_per_year)
        y = Decimal(ytm)

        if grid.simple_last:
            t = _dec(grid.exact_exponents[0], prec) / f
            total = sum((_dec(a, prec) for a in grid.exact_amounts), Decimal(0))
            return +(total / (Decimal(1) + y * t))

        base = Decimal(1) + y / f
        acc = Decimal(0)
        for amount, exponent in zip(grid.exact_amounts, grid.exact_exponents):
            n = _dec(exponent, prec)
            acc += _dec(amount, prec) * _pow(base, -n, prec)
        return +acc


def exact_clean_price(
    ts: TermSheet, settlement: date, ytm: Decimal, *, prec: int = REFERENCE_PRECISION
) -> Decimal:
    grid = pricing_grid(ts, settlement)
    with localcontext() as ctx:
        ctx.prec = prec
        return +(exact_dirty_price(ts, settlement, ytm, prec=prec) - _dec(grid.exact_accrued, prec))


def exact_accrued(ts: TermSheet, settlement: date, *, prec: int = REFERENCE_PRECISION) -> Decimal:
    return _dec(pricing_grid(ts, settlement).exact_accrued, prec)


def exact_yield_from_price(
    ts: TermSheet,
    settlement: date,
    price: Decimal,
    *,
    dirty: bool = False,
    prec: int = 40,
    tol: Decimal = Decimal("1e-28"),
    max_iter: int = 400,
) -> Decimal:
    """Reference yield solve by pure bisection (no derivatives, no heuristics).

    Slow by construction - this exists to catch a Newton implementation that
    converges to the wrong root or silently stalls, so it must share no code
    with the fast solver.
    """
    grid = pricing_grid(ts, settlement)
    with localcontext() as ctx:
        ctx.prec = prec
        target = Decimal(price)
        if not dirty:
            target += _dec(grid.exact_accrued, prec)

        f = grid.periods_per_year
        lo = Decimal("-0.98") * Decimal(f)
        hi = Decimal(1)
        while exact_dirty_price(ts, settlement, hi, prec=prec) > target:
            hi *= 2
            if hi > Decimal(1024):
                raise ValueError("failed to bracket reference yield")
        if exact_dirty_price(ts, settlement, lo, prec=prec) < target:
            raise ValueError("price above the attainable maximum at the yield floor")

        for _ in range(max_iter):
            mid = (lo + hi) / 2
            px = exact_dirty_price(ts, settlement, mid, prec=prec)
            diff = px - target
            if abs(diff) <= tol or (hi - lo) <= tol:
                return +mid
            if diff > 0:
                lo = mid
            else:
                hi = mid
        return +((lo + hi) / 2)


def reference_quote(
    ts: TermSheet, settlement: date, ytm: Decimal, *, prec: int = REFERENCE_PRECISION
) -> tuple[Decimal, Decimal, Decimal]:
    """``(clean, dirty, accrued)`` at reference precision."""
    dirty = exact_dirty_price(ts, settlement, ytm, prec=prec)
    accrued = exact_accrued(ts, settlement, prec=prec)
    return dirty - accrued, dirty, accrued
