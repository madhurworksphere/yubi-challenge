"""Vectorised batch pricing engine.

The scalar path in :mod:`bondlab.pricing` is correct but spends most of its
time in the Python interpreter.  For a desk repricing a universe on every
market tick that is the wrong shape, so this module flattens the whole
universe into a *ragged CSR layout*:

``amounts`` and ``exponents`` are one contiguous float64 array each, and
``owner`` maps every cash flow to its bond.  Pricing the entire universe is
then three NumPy kernels - a power, a multiply, and a segmented sum via
:func:`numpy.bincount` - with no Python-level loop over bonds.

The layout is built once per settlement date and reused across every yield
scenario, which is what makes scenario grids and the batch yield solver cheap:
the expensive part (schedule generation, stub decomposition, exact day-count
arithmetic) is amortised.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from .pricing import pricing_grid
from .termsheet import TermSheet

__all__ = ["BatchPricer", "BatchRisk"]


@dataclass(frozen=True, slots=True)
class BatchRisk:
    """Vectorised risk output; every array is aligned to the bond universe."""

    dirty: np.ndarray
    clean: np.ndarray
    accrued: np.ndarray
    dp_dy: np.ndarray
    d2p_dy2: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    dv01: np.ndarray
    convexity: np.ndarray
    price_elasticity: np.ndarray


class BatchPricer:
    """Prices a fixed universe of bonds at a fixed settlement date.

    Parameters
    ----------
    bonds:
        The universe.  Order is preserved in every output array.
    settlement:
        Settlement date applied to all bonds.

    Raises
    ------
    ValueError
        If a bond needs the simple-interest last-period convention.  That
        bond has a different functional form and silently folding it into the
        compound kernel would be a correctness bug, so it is rejected here and
        must be priced on the scalar path.
    """

    __slots__ = (
        "_accrued",
        "_amounts",
        "_counts",
        "_exponents",
        "_freq",
        "_freq_flow",
        "_n_over_f",
        "_nn1_over_f2",
        "_owner",
        "_redemption",
        "_total_amount",
        "_years_to_last",
        "bonds",
        "settlement",
    )

    def __init__(self, bonds: Sequence[TermSheet], settlement: date) -> None:
        if not bonds:
            raise ValueError("empty bond universe")
        self.bonds = tuple(bonds)
        self.settlement = settlement

        amounts: list[float] = []
        exponents: list[float] = []
        counts: list[int] = []
        freqs: list[float] = []
        accrued: list[float] = []

        for ts in self.bonds:
            grid = pricing_grid(ts, settlement)
            if grid.simple_last:
                raise ValueError(
                    f"{ts.identifier or 'bond'} uses SIMPLE_LAST_PERIOD; price it on the "
                    "scalar path - the batch kernel assumes compound discounting"
                )
            amounts.extend(grid.amounts)
            exponents.extend(grid.exponents)
            counts.append(len(grid.amounts))
            freqs.append(float(grid.periods_per_year))
            accrued.append(grid.accrued)

        self._amounts = np.asarray(amounts, dtype=np.float64)
        self._exponents = np.asarray(exponents, dtype=np.float64)
        self._counts = np.asarray(counts, dtype=np.int64)
        self._owner = np.repeat(np.arange(len(self.bonds), dtype=np.int64), self._counts)
        self._freq = np.asarray(freqs, dtype=np.float64)
        self._accrued = np.asarray(accrued, dtype=np.float64)

        # Precomputed per-flow constants: these are settlement-invariant across
        # yield scenarios and account for ~20% of the kernel time if recomputed.
        self._freq_flow = self._freq[self._owner]
        self._n_over_f = self._exponents / self._freq_flow
        self._nn1_over_f2 = (
            self._exponents * (self._exponents + 1.0) / (self._freq_flow * self._freq_flow)
        )

        # Per-bond aggregates used to seed the batch yield solver.
        last = np.cumsum(self._counts) - 1
        self._redemption = self._amounts[last]
        self._total_amount = np.bincount(
            self._owner, weights=self._amounts, minlength=len(self.bonds)
        )
        self._years_to_last = self._exponents[last] / self._freq

    # ------------------------------------------------------------------ #
    def __len__(self) -> int:
        return len(self.bonds)

    @property
    def n_cashflows(self) -> int:
        return int(self._amounts.size)

    @property
    def accrued(self) -> np.ndarray:
        return self._accrued.copy()

    def _broadcast_yields(self, ytms) -> np.ndarray:
        y = np.asarray(ytms, dtype=np.float64)
        if y.ndim == 0:
            y = np.full(len(self.bonds), float(y))
        if y.shape != (len(self.bonds),):
            raise ValueError(f"expected {len(self.bonds)} yields, got shape {y.shape}")
        return y

    def _log_base(self, y: np.ndarray) -> np.ndarray:
        """``log(1 + y/f)`` per bond.

        Discounting goes through ``exp(-n * log(base))`` rather than
        ``base ** -n``.  ``log`` is then evaluated once per *bond* instead of
        once per *cash flow* (``numpy.power`` computes a log internally for
        every element), which roughly halves the cost of the hot kernel for a
        universe averaging 30 cash flows per bond.
        """
        base = 1.0 + y / self._freq
        if np.any(base <= 0.0):
            raise ValueError("yield below the discount singularity (-f) for at least one bond")
        return np.log(base)

    # ------------------------------------------------------------------ #
    def dirty(self, ytms) -> np.ndarray:
        """Dirty prices per 100 face for a yield per bond (or one scalar)."""
        y = self._broadcast_yields(ytms)
        log_base = self._log_base(y)
        pv_flow = self._amounts * np.exp(-self._exponents * log_base[self._owner])
        return np.bincount(self._owner, weights=pv_flow, minlength=len(self.bonds))

    def clean(self, ytms) -> np.ndarray:
        return self.dirty(ytms) - self._accrued

    def derivatives(self, ytms):
        """``(P, dP/dy, d2P/dy2)`` for the whole universe, analytically."""
        y = self._broadcast_yields(ytms)
        log_base = self._log_base(y)
        base = np.exp(log_base)[self._owner]
        contrib = self._amounts * np.exp(-self._exponents * log_base[self._owner])
        n = len(self.bonds)
        p = np.bincount(self._owner, weights=contrib, minlength=n)
        d1 = np.bincount(self._owner, weights=-contrib * self._n_over_f / base, minlength=n)
        d2 = np.bincount(
            self._owner, weights=contrib * self._nn1_over_f2 / (base * base), minlength=n
        )
        return p, d1, d2

    def _pv_and_slope(self, y: np.ndarray):
        """``(P, dP/dy)`` only - the solver never needs the second derivative.

        Dropping ``d2P/dy2`` removes one multiply-and-segment-sum per
        iteration, which is ~25% of the inner loop of :meth:`solve_yields`.
        """
        log_base = self._log_base(y)
        base = np.exp(log_base)[self._owner]
        contrib = self._amounts * np.exp(-self._exponents * log_base[self._owner])
        n = len(self.bonds)
        p = np.bincount(self._owner, weights=contrib, minlength=n)
        d1 = np.bincount(self._owner, weights=-contrib * self._n_over_f / base, minlength=n)
        return p, d1

    def risk(self, ytms) -> BatchRisk:
        """Full analytic risk snapshot for the universe."""
        y = self._broadcast_yields(ytms)
        p, d1, d2 = self.derivatives(y)
        log_base = self._log_base(y)
        contrib = self._amounts * np.exp(-self._exponents * log_base[self._owner])
        mac = (
            np.bincount(self._owner, weights=contrib * self._n_over_f, minlength=len(self.bonds))
            / p
        )
        return BatchRisk(
            dirty=p,
            clean=p - self._accrued,
            accrued=self._accrued.copy(),
            dp_dy=d1,
            d2p_dy2=d2,
            macaulay_duration=mac,
            modified_duration=-d1 / p,
            dv01=-d1 * 1e-4,
            convexity=d2 / p,
            price_elasticity=d1 * y / p,
        )

    # ------------------------------------------------------------------ #
    def solve_yields(
        self,
        prices,
        *,
        dirty: bool = False,
        tol: float = 1e-12,
        max_iter: int = 100,
    ) -> np.ndarray:
        """Vectorised safeguarded-Newton yield solve for the whole universe.

        Every bond carries its own bracket ``[lo, hi]``.  A Newton step is
        accepted only when it lands strictly inside that bond's bracket;
        otherwise the bond takes a bisection step.  Because ``P(y)`` is
        strictly decreasing, the bracket halves at least every other
        iteration, so the worst case is bisection and convergence is
        unconditional - no bond can diverge or stall unnoticed.
        """
        target = np.asarray(prices, dtype=np.float64).copy()
        if target.shape != (len(self.bonds),):
            raise ValueError(f"expected {len(self.bonds)} prices, got shape {target.shape}")
        if not dirty:
            target = target + self._accrued
        if np.any(target <= 0.0):
            raise ValueError("non-positive dirty price target in batch solve")

        n = len(self.bonds)
        floor = -0.999 * self._freq

        # Expand each bond's bracket geometrically from near zero.  Jumping
        # straight to the discount singularity overflows float64 on long
        # monthly schedules (0.02 ** -360), which poisons the Newton step with
        # inf/nan and silently wrecks convergence for that bond alone.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            lo = np.full(n, -0.01)
            for _ in range(60):
                under = self.dirty(lo) < target
                if not np.any(under):
                    break
                lo = np.where(under, np.maximum(lo * 4.0, floor), lo)
                if np.all(lo <= floor):
                    break
            if np.any(self.dirty(np.maximum(lo, floor)) < target):
                raise ValueError("at least one target price exceeds the attainable maximum")

            hi = np.maximum(lo + 0.01, 0.01)
            for _ in range(60):
                over = self.dirty(hi) > target
                if not np.any(over):
                    break
                hi = np.where(over, hi * 2.0, hi)
            else:  # pragma: no cover - defensive
                raise ValueError("batch bracket expansion failed")

        atol = tol * np.maximum(1.0, np.abs(target))

        # Seed Newton with a current-yield + pull-to-par estimate rather than
        # the bracket midpoint.  On a 14%-wide bracket the midpoint costs ~30
        # extra iterations across the universe; the seed lands within a few
        # tens of basis points and typically converges in 4-6.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            yrs = np.maximum(self._years_to_last, 1e-6)
            seed = (
                (self._total_amount - self._redemption) / yrs + (self._redemption - target) / yrs
            ) / np.maximum(target, 1e-6)
            seed = np.where(np.isfinite(seed), seed, 0.5 * (lo + hi))
        y = np.clip(seed, lo + 1e-12, hi - 1e-12)
        for _ in range(max_iter):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                p, d1 = self._pv_and_slope(y)
                r = p - target
                if np.all(np.abs(r) <= atol):
                    return y
                lo = np.where(r > 0.0, np.maximum(lo, y), lo)
                hi = np.where(r <= 0.0, np.minimum(hi, y), hi)
                step = np.where(d1 != 0.0, r / d1, 0.0)
                cand = y - step
                ok = np.isfinite(cand) & (cand > lo) & (cand < hi)
                y = np.where(ok, cand, 0.5 * (lo + hi))

        # Any bond that has not converged finishes on pure bisection, which is
        # unconditional: the bracket is valid by construction above.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for _ in range(200):
                r = self.dirty(y) - target
                if np.all(np.abs(r) <= atol) or np.all(hi - lo < 1e-15):
                    break
                lo = np.where(r > 0.0, np.maximum(lo, y), lo)
                hi = np.where(r <= 0.0, np.minimum(hi, y), hi)
                y = 0.5 * (lo + hi)

        # Post-condition: every returned yield must reprice to its target.
        # Checking the output beats trusting the bracket logic - a price that
        # is unattainable (or a bond whose bracket overflowed to +inf before
        # it could be rejected) would otherwise be returned as a plausible
        # number, and a silently wrong yield is the worst failure this engine
        # can have.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            final = self.dirty(y) - target
        bad = ~(np.abs(final) <= atol)
        if np.any(bad):
            i = int(np.argmax(np.where(bad, np.abs(final), -np.inf)))
            raise ValueError(
                f"batch yield solve did not converge for {np.count_nonzero(bad)} bond(s); "
                f"worst is index {i} ({self.bonds[i].identifier or 'unnamed'}) with residual "
                f"{final[i]:.6e} against target {target[i]:.6f} - the target price is most "
                "likely outside the attainable maximum for that bond"
            )
        return y

    # ------------------------------------------------------------------ #
    def scenario_matrix(self, yield_shifts: Sequence[float], base_ytms) -> np.ndarray:
        """Dirty prices for every (scenario, bond) pair.

        Returns an array of shape ``(len(yield_shifts), len(self))``.  Built
        scenario-by-scenario rather than as one giant flat array so that peak
        memory stays ``O(n_cashflows)`` instead of
        ``O(n_cashflows * n_scenarios)``.
        """
        base = self._broadcast_yields(base_ytms)
        out = np.empty((len(yield_shifts), len(self.bonds)), dtype=np.float64)
        for i, shift in enumerate(yield_shifts):
            out[i, :] = self.dirty(base + shift)
        return out

    def validate_against_scalar(self, ytms, tol: float = 1e-10) -> dict[str, float]:
        """Reprice the universe on the scalar path and report the max error.

        Kept in the library (not just the tests) so the invariant can be run
        as a production self-check at start-up.
        """
        y = self._broadcast_yields(ytms)
        batch = self.dirty(y)
        worst = 0.0
        for i, ts in enumerate(self.bonds):
            from .pricing import dirty_price

            worst = max(worst, abs(dirty_price(ts, self.settlement, float(y[i])) - batch[i]))
        if worst > tol:
            raise AssertionError(f"batch/scalar divergence {worst:.3e} exceeds tolerance {tol:.1e}")
        return {"max_abs_error": worst, "tolerance": tol}


def round_trip_error(pricer: BatchPricer, ytms) -> float:
    """Max ``|y - solve(price(y))|`` across the universe - the headline invariant."""
    y = pricer._broadcast_yields(ytms)
    prices = pricer.clean(y)
    recovered = pricer.solve_yields(prices)
    return float(np.max(np.abs(recovered - y)))
