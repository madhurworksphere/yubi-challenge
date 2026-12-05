"""Price elasticity of demand for primary issuance.

The pricing engine answers "what is this bond worth at yield y".  A syndicate
desk needs the dual question: "how much yield concession do I have to pay to
place N million, and what does that cost me".  That is an elasticity problem
sitting directly on top of the pricing kernel.

Model
-----
Demand is modelled as a logistic book-building curve in **yield**:

.. math::

    Q(y) = \\frac{Q_{\\max}}{1 + \\exp\\left(-\\frac{y - y_{mid}}{\\beta}\\right)}

Rationale: investor reservation yields are approximately normally distributed
around a consensus fair value, so cumulative demand - which is what an order
book is - is approximately a sigmoid in yield.  The logistic is the sigmoid
whose inverse is linear, so calibration reduces to ordinary least squares on
the logit transform; no non-linear optimiser and therefore no convergence
failure mode in the hot path.

Elasticity is then reported with respect to **price**, using the pricing
engine's own ``dP/dy``:

.. math::

    \\varepsilon = \\frac{dQ}{dP}\\cdot\\frac{P}{Q}
                 = \\frac{dQ/dy}{dP/dy}\\cdot\\frac{P}{Q}

so the elasticity is consistent with the same discounting conventions used to
price the bond - not a separate, divergent approximation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from .risk import risk_profile
from .termsheet import TermSheet

__all__ = [
    "DemandCurve",
    "IssuanceAnalysis",
    "analyse_issuance",
    "calibrate_logistic_demand",
]


@dataclass(frozen=True, slots=True)
class DemandCurve:
    """Logistic cumulative-demand curve in yield.

    Attributes
    ----------
    q_max:
        Asymptotic book size (total latent demand) in face units.
    y_mid:
        Yield at which half of the latent demand is filled.
    beta:
        Dispersion of investor reservation yields; small beta means a steep,
        price-insensitive book.
    r_squared, n_obs, residual_std:
        Calibration quality, carried alongside the parameters so that a
        downstream caller can refuse to act on a badly fitted book.
    """

    q_max: float
    y_mid: float
    beta: float
    r_squared: float = float("nan")
    n_obs: int = 0
    residual_std: float = float("nan")

    def __post_init__(self) -> None:
        if self.q_max <= 0:
            raise ValueError("q_max must be positive")
        if self.beta <= 0:
            raise ValueError("beta must be positive (demand must rise with yield)")

    def quantity(self, y: float) -> float:
        """Demand absorbed at yield ``y``."""
        z = (y - self.y_mid) / self.beta
        # Numerically stable logistic.
        if z >= 0:
            return self.q_max / (1.0 + math.exp(-z))
        e = math.exp(z)
        return self.q_max * e / (1.0 + e)

    def dq_dy(self, y: float) -> float:
        q = self.quantity(y)
        return q * (1.0 - q / self.q_max) / self.beta

    def clearing_yield(self, size: float, *, tol: float = 1e-14) -> float:
        """Yield at which the book absorbs exactly ``size``.

        Closed form - the logistic inverts analytically, so there is no solver
        and no failure mode other than an out-of-range request.
        """
        if not (0.0 < size < self.q_max):
            raise ValueError(
                f"size {size} must lie strictly inside (0, q_max={self.q_max}); "
                "the book cannot absorb its own asymptote"
            )
        return self.y_mid + self.beta * math.log(size / (self.q_max - size))


def calibrate_logistic_demand(
    observations: Sequence[tuple[float, float]],
    *,
    q_max: float | None = None,
    q_max_slack: float = 1.05,
) -> DemandCurve:
    """Fit a :class:`DemandCurve` to ``(yield, cumulative_demand)`` points.

    Parameters
    ----------
    observations:
        Order-book snapshots: at yield ``y`` the book held ``Q`` of demand.
    q_max:
        Known latent book size.  When omitted it is taken as
        ``q_max_slack * max(Q)``; the slack is required because the logit
        transform is undefined at ``Q = q_max``.

    Method
    ------
    ``logit(Q / q_max) = (y - y_mid) / beta`` is linear in ``y``, so the fit is
    an exact OLS in closed form.  We report R^2 on the logit scale together
    with the residual standard deviation, so a caller can tell a real book
    from three noisy points.
    """
    pts = [(float(y), float(q)) for y, q in observations if q > 0]
    if len(pts) < 3:
        raise ValueError("need at least 3 strictly positive observations to calibrate")

    qm = float(q_max) if q_max is not None else q_max_slack * max(q for _, q in pts)
    if any(q >= qm for _, q in pts):
        raise ValueError("every observed quantity must be strictly below q_max")

    xs = [y for y, _ in pts]
    zs = [math.log(q / (qm - q)) for _, q in pts]
    n = len(pts)
    mx = sum(xs) / n
    mz = sum(zs) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        raise ValueError("observations must span more than one yield level")
    sxz = sum((x - mx) * (z - mz) for x, z in zip(xs, zs))
    slope = sxz / sxx
    if slope <= 0:
        raise ValueError(
            "fitted demand decreases with yield; the observations are not a "
            "valid book-building curve"
        )
    intercept = mz - slope * mx

    beta = 1.0 / slope
    y_mid = -intercept * beta

    fitted = [intercept + slope * x for x in xs]
    ss_res = sum((z - fz) ** 2 for z, fz in zip(zs, fitted))
    ss_tot = sum((z - mz) ** 2 for z in zs)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    resid_std = math.sqrt(ss_res / (n - 2)) if n > 2 else float("nan")

    return DemandCurve(
        q_max=qm, y_mid=y_mid, beta=beta, r_squared=r2, n_obs=n, residual_std=resid_std
    )


@dataclass(frozen=True, slots=True)
class IssuanceAnalysis:
    """Result of pricing a new issue against a calibrated demand curve."""

    target_size: float
    clearing_yield: float
    clean_price: float
    dirty_price: float
    modified_duration: float
    price_elasticity_of_demand: float
    yield_elasticity_of_price: float
    concession_bp_vs_fair: float
    price_concession: float
    proceeds: float
    proceeds_maximising_yield: float
    proceeds_maximising_size: float
    max_proceeds: float


def analyse_issuance(
    ts: TermSheet,
    settlement: date,
    demand: DemandCurve,
    target_size: float,
    *,
    fair_yield: float | None = None,
) -> IssuanceAnalysis:
    """Price a new issue of ``target_size`` against ``demand``.

    Returns both the mechanical answer (clearing yield, price, concession) and
    the economic one (the size/yield pair that maximises proceeds), so the
    desk can see the cost of over-placing.

    ``price_elasticity_of_demand`` is ``(dQ/dP)(P/Q)``; it is **negative**
    because demand rises as price falls.  A value of ``-4`` means a 1% price
    cut buys a 4% larger book.
    """
    if target_size <= 0:
        raise ValueError("target_size must be positive")

    y_clear = demand.clearing_yield(target_size)
    prof = risk_profile(ts, settlement, ytm=y_clear)

    dq_dy = demand.dq_dy(y_clear)
    dp_dy = prof.dp_dy
    q = demand.quantity(y_clear)
    eps = (dq_dy / dp_dy) * (prof.dirty_price / q)

    fair = fair_yield if fair_yield is not None else demand.y_mid
    fair_prof = risk_profile(ts, settlement, ytm=fair)

    def proceeds(y: float) -> float:
        return demand.quantity(y) * risk_profile(ts, settlement, ytm=y).dirty_price / 100.0

    y_star = _golden_max(
        proceeds, demand.y_mid - 6.0 * demand.beta, demand.y_mid + 6.0 * demand.beta
    )

    return IssuanceAnalysis(
        target_size=target_size,
        clearing_yield=y_clear,
        clean_price=prof.clean_price,
        dirty_price=prof.dirty_price,
        modified_duration=prof.modified_duration,
        price_elasticity_of_demand=eps,
        yield_elasticity_of_price=prof.price_elasticity,
        concession_bp_vs_fair=(y_clear - fair) * 1e4,
        price_concession=fair_prof.clean_price - prof.clean_price,
        proceeds=q * prof.dirty_price / 100.0,
        proceeds_maximising_yield=y_star,
        proceeds_maximising_size=demand.quantity(y_star),
        max_proceeds=proceeds(y_star),
    )


def _golden_max(f: Callable[[float], float], lo: float, hi: float, *, tol: float = 1e-10) -> float:
    """Golden-section maximisation of a unimodal ``f`` on ``[lo, hi]``.

    Proceeds ``Q(y) * P(y)`` is the product of an increasing sigmoid and a
    strictly decreasing convex price, which is unimodal on any interval where
    the price stays positive - so golden section is sufficient and, unlike a
    gradient method, cannot overshoot into the negative-price region.
    """
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(200):
        if b - a < tol:
            break
        if fc < fd:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = f(d)
        else:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = f(c)
    return 0.5 * (a + b)
