"""Analytic risk measures and price elasticity.

Every sensitivity here is closed-form, not a bumped finite difference.  The
test suite then checks each one *against* a Richardson-extrapolated finite
difference, so the analytics are proved rather than asserted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from .pricing import PricingGrid, _grid_pv, _grid_pv_derivs, pricing_grid, yield_from_price
from .termsheet import TermSheet

__all__ = ["RiskProfile", "key_rate_durations", "price_elasticity_of_yield", "risk_profile"]


@dataclass(frozen=True, slots=True)
class RiskProfile:
    """Full analytic risk snapshot of a bond at one (settlement, yield).

    All price-based figures are per 100 face.

    Attributes
    ----------
    macaulay_duration:
        PV-weighted average time to cash flow, in years.
    modified_duration:
        ``-(1/P) dP/dy`` on the dirty price.
    dv01:
        Dirty-price change for a 1bp parallel yield rise (reported positive
        for a long position's loss magnitude).
    convexity:
        ``(1/P) d2P/dy2``.
    price_elasticity:
        ``(dP/dy)(y/P)`` - the percentage price response to a 1% *relative*
        move in yield.  This is the elasticity of demand-side pricing: it says
        how much the quoted price must move to clear a given yield shift.
    """

    settlement: date
    ytm: float
    dirty_price: float
    clean_price: float
    accrued: float
    dp_dy: float
    d2p_dy2: float
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float
    price_elasticity: float

    def predicted_price_change(self, dy: float) -> float:
        """Second-order Taylor estimate of the dirty-price change for ``dy``."""
        return self.dp_dy * dy + 0.5 * self.d2p_dy2 * dy * dy


def _macaulay(grid: PricingGrid, y: float, pv: float) -> float:
    f = grid.periods_per_year
    if grid.simple_last:
        return grid.exponents[0] / f
    base = 1.0 + y / f
    weighted = 0.0
    for a, n in zip(grid.amounts, grid.exponents):
        weighted += a * base ** (-n) * (n / f)
    return weighted / pv


def risk_profile(
    ts: TermSheet,
    settlement: date,
    *,
    ytm: float | None = None,
    clean: float | None = None,
) -> RiskProfile:
    """Compute the analytic risk profile from either a yield or a clean price.

    Exactly one of ``ytm`` / ``clean`` must be supplied; supplying both would
    allow an inconsistent state to enter the system silently.
    """
    if (ytm is None) == (clean is None):
        raise ValueError("supply exactly one of ytm= or clean=")

    grid = pricing_grid(ts, settlement)
    if ytm is None:
        ytm = float(yield_from_price(ts, settlement, float(clean)))

    pv, d1, d2 = _grid_pv_derivs(grid, ytm)
    if pv <= 0.0 or not math.isfinite(pv):
        raise ValueError(f"degenerate dirty price {pv!r} at yield {ytm!r}")

    mac = _macaulay(grid, ytm, pv)
    mod = -d1 / pv
    return RiskProfile(
        settlement=settlement,
        ytm=ytm,
        dirty_price=pv,
        clean_price=pv - grid.accrued,
        accrued=grid.accrued,
        dp_dy=d1,
        d2p_dy2=d2,
        macaulay_duration=mac,
        modified_duration=mod,
        dv01=-d1 * 1e-4,
        convexity=d2 / pv,
        price_elasticity=d1 * ytm / pv,
    )


def price_elasticity_of_yield(profile: RiskProfile) -> float:
    """Elasticity of price with respect to yield.

    Identity: ``epsilon = -ModifiedDuration * y``.  Exposed separately because
    desks quote it when sizing a new issue: it converts a target yield
    concession into the price concession the book must absorb.
    """
    return -profile.modified_duration * profile.ytm


def key_rate_durations(
    ts: TermSheet,
    settlement: date,
    ytm: float,
    tenors: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
    bump: float = 1e-4,
) -> dict[float, float]:
    """Triangular key-rate durations against a flat yield.

    Each cash flow's discount exponent is bumped by the triangular weight of
    the surrounding key tenors, so the key-rate durations sum (to first order)
    to the modified duration - an invariant the test suite enforces.
    """
    grid = pricing_grid(ts, settlement)
    f = grid.periods_per_year
    times = [n / f for n in grid.exponents]
    base_pv = _grid_pv(grid, ytm)

    out: dict[float, float] = {}
    for k, tenor in enumerate(tenors):
        lo = tenors[k - 1] if k > 0 else 0.0
        hi = tenors[k + 1] if k + 1 < len(tenors) else math.inf

        first = k == 0
        last = k + 1 == len(tenors)

        def weight(t: float, lo=lo, hi=hi, tenor=tenor, first=first, last=last) -> float:
            # Flat extrapolation outside the first and last key tenors: a cash
            # flow shorter than the shortest key rate is fully attributed to
            # it.  Without this the triangular weights sum to less than 1 at
            # the short end and the key-rate decomposition silently loses
            # duration - which is how KRDs end up not summing to ModDur.
            if last and t >= tenor:
                return 1.0
            if first and t <= tenor:
                return 1.0
            if t <= lo or t >= hi:
                return 0.0
            if t <= tenor:
                return (t - lo) / (tenor - lo) if tenor > lo else 1.0
            return (hi - t) / (hi - tenor) if hi > tenor else 1.0

        bumped = 0.0
        for a, n, t in zip(grid.amounts, grid.exponents, times):
            y_eff = ytm + bump * weight(t)
            bumped += a * (1.0 + y_eff / f) ** (-n)
        out[tenor] = -(bumped - base_pv) / (base_pv * bump)
    return out
