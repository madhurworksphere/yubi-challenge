"""bondlab - a deterministic, high-throughput bond pricing engine.

Public surface
--------------
Term sheets and conventions
    :class:`bondlab.TermSheet`, :class:`bondlab.DayCount`,
    :class:`bondlab.Frequency`, :class:`bondlab.Calendar`.
Scalar pricing
    :func:`bondlab.price_from_yield`, :func:`bondlab.yield_from_price`,
    :func:`bondlab.risk_profile`.
Batch pricing
    :class:`bondlab.BatchPricer`.
Reference oracle
    :func:`bondlab.exact_dirty_price` (arbitrary precision).
Curves
    :class:`bondlab.ZeroCurve`, :func:`bondlab.z_spread`.
Elasticity
    :class:`bondlab.DemandCurve`, :func:`bondlab.analyse_issuance`.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .calendars import Calendar, NullCalendar, add_months
from .cashflows import accrued_interest, cashflows, is_ex_dividend
from .conventions import (
    BusinessDayConvention,
    Compounding,
    DayCount,
    Frequency,
    StubPosition,
    YieldConvention,
)
from .curve import ZeroCurve, bootstrap_from_par, price_from_curve, z_spread
from .daycount import year_fraction
from .elasticity import DemandCurve, analyse_issuance, calibrate_logistic_demand
from .engine import BatchPricer, BatchRisk
from .exact import exact_clean_price, exact_dirty_price, exact_yield_from_price
from .pricing import (
    PricingGrid,
    YieldSolverError,
    clean_price,
    dirty_price,
    price_from_yield,
    pricing_grid,
    yield_from_price,
)
from .risk import RiskProfile, key_rate_durations, risk_profile
from .schedule import Schedule, build_schedule
from .termsheet import TermSheet
from .universe import load_universe_csv, random_universe, write_universe_csv

__all__ = [
    "BatchPricer",
    "BatchRisk",
    "BusinessDayConvention",
    "Calendar",
    "Compounding",
    "DayCount",
    "DemandCurve",
    "Frequency",
    "NullCalendar",
    "PricingGrid",
    "RiskProfile",
    "Schedule",
    "StubPosition",
    "TermSheet",
    "YieldConvention",
    "YieldSolverError",
    "ZeroCurve",
    "__version__",
    "accrued_interest",
    "add_months",
    "analyse_issuance",
    "bootstrap_from_par",
    "build_schedule",
    "calibrate_logistic_demand",
    "cashflows",
    "clean_price",
    "dirty_price",
    "exact_clean_price",
    "exact_dirty_price",
    "exact_yield_from_price",
    "is_ex_dividend",
    "key_rate_durations",
    "load_universe_csv",
    "price_from_curve",
    "price_from_yield",
    "pricing_grid",
    "random_universe",
    "risk_profile",
    "write_universe_csv",
    "year_fraction",
    "yield_from_price",
    "z_spread",
]
