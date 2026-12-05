"""System invariants, proved by property-based and oracle testing.

These are the non-negotiable guarantees of the engine.  They are stated once
here and checked against randomly generated term sheets rather than a fixed
corpus, so a regression cannot hide in a convention combination nobody wrote
an example for.

I1  Numerical parity     float64 kernel == 60-digit Decimal oracle to 1e-10
I2  Batch parity         vectorised kernel == scalar kernel bit-for-bit close
I3  Yield round-trip     solve(price(y)) == y to 1e-10
I4  Monotonicity         P(y) strictly decreasing in y
I5  Convexity            P(y) strictly convex in y; analytic convexity > 0
I6  Analytic derivatives match a Richardson finite difference
I7  Accrual conservation sum of period accruals == the coupon paid
I8  Pull to par          P -> redemption as settlement -> maturity
I9  Clean/dirty identity dirty - clean == accrued, exactly
I10 Determinism          identical inputs give bit-identical outputs
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from bondlab.cashflows import accrued_interest
from bondlab.conventions import DayCount, Frequency
from bondlab.engine import BatchPricer
from bondlab.exact import exact_dirty_price, exact_yield_from_price
from bondlab.pricing import clean_price, dirty_price, pricing_grid, yield_from_price
from bondlab.risk import risk_profile
from bondlab.schedule import accrual_factor, build_schedule
from bondlab.termsheet import TermSheet
from bondlab.universe import random_universe

SETTLE = date(2025, 12, 8)

_DAYCOUNTS = [
    DayCount.ACT_ACT_ICMA,
    DayCount.ACT_365F,
    DayCount.ACT_360,
    DayCount.THIRTY_360_US,
    DayCount.THIRTY_E_360,
    DayCount.THIRTY_E_360_ISDA,
    DayCount.ACT_ACT_ISDA,
]
_FREQS = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]


_ADDITIVE_DAYCOUNTS = [
    DayCount.ACT_ACT_ICMA,
    DayCount.ACT_365F,
    DayCount.ACT_360,
    DayCount.ACT_ACT_ISDA,
]


@st.composite
def term_sheets(draw, daycounts=None) -> TermSheet:
    """Random but valid term sheets spanning the whole convention space."""
    issue = draw(st.dates(min_value=date(2008, 1, 1), max_value=date(2025, 11, 1)))
    months = draw(st.sampled_from([6, 12, 18, 24, 60, 120, 240, 360]))
    freq = draw(st.sampled_from(_FREQS))
    dc = draw(st.sampled_from(daycounts if daycounts is not None else _DAYCOUNTS))
    coupon = draw(st.sampled_from(["0", "0.005", "0.0275", "0.05", "0.0725", "0.1150"]))

    from bondlab.calendars import add_months

    maturity = add_months(issue, months)
    assume(maturity > SETTLE + timedelta(days=2))

    ts = TermSheet(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=Decimal(coupon),
        frequency=freq,
        day_count=dc,
        ex_dividend_days=draw(st.sampled_from([0, 0, 7])),
        eom_roll=draw(st.booleans()),
        identifier="HYP",
    )
    assume(build_schedule(ts).accrual_start < SETTLE)
    return ts


_SETTINGS = settings(
    max_examples=120,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


# --------------------------------------------------------------------------- #
# I1 / I2: numerical parity
# --------------------------------------------------------------------------- #
class TestNumericalParity:
    @given(ts=term_sheets(), y=st.floats(min_value=0.0001, max_value=0.25))
    @_SETTINGS
    def test_i1_float_kernel_matches_decimal_oracle(self, ts, y):
        fast = dirty_price(ts, SETTLE, y)
        ref = float(exact_dirty_price(ts, SETTLE, Decimal(repr(y))))
        assert abs(fast - ref) < 1e-10 * max(1.0, abs(ref))

    def test_i1_oracle_parity_across_a_generated_universe(self):
        universe = random_universe(250, seed=4242, reference=SETTLE)
        worst = 0.0
        for ts in universe:
            for y in (0.0025, 0.0575, 0.1325):
                fast = dirty_price(ts, SETTLE, y)
                ref = float(exact_dirty_price(ts, SETTLE, Decimal(repr(y))))
                worst = max(worst, abs(fast - ref) / max(1.0, abs(ref)))
        assert worst < 1e-10, f"worst relative parity error {worst:.3e}"

    def test_i2_batch_matches_scalar(self):
        universe = random_universe(600, seed=99, reference=SETTLE)
        pricer = BatchPricer(universe, SETTLE)
        rng = np.random.default_rng(99)
        ytms = rng.uniform(0.0005, 0.16, size=len(universe))
        batch = pricer.dirty(ytms)
        for i, ts in enumerate(universe):
            assert abs(batch[i] - dirty_price(ts, SETTLE, float(ytms[i]))) < 1e-10

    def test_i2_batch_risk_matches_scalar_risk(self):
        universe = random_universe(200, seed=7, reference=SETTLE)
        pricer = BatchPricer(universe, SETTLE)
        y = np.full(len(universe), 0.0485)
        br = pricer.risk(y)
        for i, ts in enumerate(universe):
            prof = risk_profile(ts, SETTLE, ytm=0.0485)
            assert br.modified_duration[i] == pytest.approx(prof.modified_duration, abs=1e-11)
            assert br.convexity[i] == pytest.approx(prof.convexity, abs=1e-9)
            assert br.dv01[i] == pytest.approx(prof.dv01, abs=1e-13)
            assert br.macaulay_duration[i] == pytest.approx(prof.macaulay_duration, abs=1e-11)


# --------------------------------------------------------------------------- #
# I3: yield round-trip
# --------------------------------------------------------------------------- #
class TestRoundTrip:
    @given(ts=term_sheets(), y=st.floats(min_value=0.0001, max_value=0.30))
    @_SETTINGS
    def test_i3_scalar_round_trip(self, ts, y):
        px = clean_price(ts, SETTLE, y)
        assume(px > 0.01)
        assert yield_from_price(ts, SETTLE, px) == pytest.approx(y, abs=1e-10)

    def test_i3_batch_round_trip_over_a_universe(self):
        universe = random_universe(1500, seed=2024, reference=SETTLE)
        pricer = BatchPricer(universe, SETTLE)
        rng = np.random.default_rng(2024)
        ytms = rng.uniform(0.0005, 0.18, size=len(universe))
        recovered = pricer.solve_yields(pricer.clean(ytms))
        assert float(np.max(np.abs(recovered - ytms))) < 1e-10

    def test_i3_matches_the_independent_decimal_solver(self):
        universe = random_universe(40, seed=31337, reference=SETTLE)
        for ts in universe:
            px = clean_price(ts, SETTLE, 0.0625)
            fast = yield_from_price(ts, SETTLE, px)
            ref = float(exact_yield_from_price(ts, SETTLE, Decimal(repr(px))))
            assert abs(fast - ref) < 1e-9


# --------------------------------------------------------------------------- #
# I4 / I5: shape of P(y)
# --------------------------------------------------------------------------- #
class TestShape:
    @given(ts=term_sheets())
    @_SETTINGS
    def test_i4_monotone_decreasing(self, ts):
        ys = [0.0005, 0.01, 0.025, 0.05, 0.09, 0.15, 0.25]
        px = [dirty_price(ts, SETTLE, y) for y in ys]
        assert all(a > b for a, b in zip(px, px[1:]))

    @given(ts=term_sheets())
    @_SETTINGS
    def test_i5_strictly_convex(self, ts):
        h = 0.002
        for y in (0.01, 0.04, 0.09):
            up = dirty_price(ts, SETTLE, y + h)
            mid = dirty_price(ts, SETTLE, y)
            dn = dirty_price(ts, SETTLE, y - h)
            assert up - 2 * mid + dn > 0

    @given(ts=term_sheets(), y=st.floats(min_value=0.001, max_value=0.20))
    @_SETTINGS
    def test_i5_analytic_convexity_and_duration_are_positive(self, ts, y):
        prof = risk_profile(ts, SETTLE, ytm=y)
        assert prof.convexity > 0
        assert prof.modified_duration > 0
        assert prof.macaulay_duration > 0
        assert prof.dp_dy < 0


# --------------------------------------------------------------------------- #
# I6: analytic derivatives vs finite difference
# --------------------------------------------------------------------------- #
class TestDerivatives:
    @given(ts=term_sheets(), y=st.floats(min_value=0.005, max_value=0.15))
    @_SETTINGS
    def test_i6_first_derivative(self, ts, y):
        prof = risk_profile(ts, SETTLE, ytm=y)
        h = 1e-6
        fd = (dirty_price(ts, SETTLE, y + h) - dirty_price(ts, SETTLE, y - h)) / (2 * h)
        assert fd == pytest.approx(prof.dp_dy, rel=1e-6, abs=1e-6)

    @given(ts=term_sheets(), y=st.floats(min_value=0.005, max_value=0.15))
    @_SETTINGS
    def test_i6_second_derivative(self, ts, y):
        prof = risk_profile(ts, SETTLE, ytm=y)
        h = 1e-4
        up = dirty_price(ts, SETTLE, y + h)
        mid = dirty_price(ts, SETTLE, y)
        dn = dirty_price(ts, SETTLE, y - h)
        fd = (up - 2 * mid + dn) / (h * h)
        assert fd == pytest.approx(prof.d2p_dy2, rel=1e-4, abs=1e-4)

    @given(ts=term_sheets(), y=st.floats(min_value=0.005, max_value=0.12))
    @_SETTINGS
    def test_i6_macaulay_modified_identity(self, ts, y):
        prof = risk_profile(ts, SETTLE, ytm=y)
        grid = pricing_grid(ts, SETTLE)
        if grid.simple_last:
            return
        f = grid.periods_per_year
        assert prof.modified_duration == pytest.approx(
            prof.macaulay_duration / (1 + y / f), rel=1e-12
        )

    @given(ts=term_sheets(), y=st.floats(min_value=0.005, max_value=0.12))
    @_SETTINGS
    def test_i6_taylor_expansion_tracks_a_small_bump(self, ts, y):
        prof = risk_profile(ts, SETTLE, ytm=y)
        dy = 5e-4
        actual = dirty_price(ts, SETTLE, y + dy) - prof.dirty_price
        assert prof.predicted_price_change(dy) == pytest.approx(actual, rel=5e-3, abs=1e-6)

    def test_i6_key_rate_durations_sum_to_modified_duration(self):
        from bondlab.risk import key_rate_durations

        universe = random_universe(60, seed=5, reference=SETTLE)
        for ts in universe:
            prof = risk_profile(ts, SETTLE, ytm=0.055)
            krd = key_rate_durations(
                ts, SETTLE, 0.055, tenors=(0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30)
            )
            assert sum(krd.values()) == pytest.approx(prof.modified_duration, rel=2e-3)


# --------------------------------------------------------------------------- #
# I7 / I8 / I9 / I10
# --------------------------------------------------------------------------- #
class TestConservationAndIdentities:
    @given(ts=term_sheets(daycounts=_ADDITIVE_DAYCOUNTS))
    @_SETTINGS
    def test_i7_accrual_splits_conserve_the_coupon(self, ts):
        """Splitting a period anywhere conserves the accrual exactly.

        Scoped to the actual/actual and actual/365 families plus ICMA.  The
        30/360 family is deliberately excluded - see
        :meth:`test_i7_thirty_360_is_not_additive_and_that_is_correct`.
        """
        sched = build_schedule(ts)
        for p in sched.periods[:6]:
            whole = accrual_factor(ts, p, p.accrual_start, p.accrual_end)
            span = (p.accrual_end - p.accrual_start).days
            if span < 3:
                continue
            mid = p.accrual_start + timedelta(days=span // 2)
            a = accrual_factor(ts, p, p.accrual_start, mid)
            b = accrual_factor(ts, p, mid, p.accrual_end)
            assert isinstance(whole, Fraction)
            assert a + b == whole  # exact rational equality, not approx

    def test_i7_thirty_360_is_not_additive_and_that_is_correct(self):
        """30/360 is endpoint-dependent, so splitting a period loses days.

        This is a property of the convention, not a defect: the February and
        31st-of-the-month rules look at the interval's own endpoints, so
        ``f(a,b) + f(b,c) != f(a,c)`` in general.  The engine therefore never
        accrues a 30/360 bond by summing sub-intervals - accrued interest is
        always measured from the period start in one call.  The test pins the
        behaviour so that a future "optimisation" that chains sub-intervals
        fails loudly here instead of mispricing every 30/360 bond by a day.
        """
        ts = TermSheet(
            issue_date=date(2025, 2, 28),
            maturity_date=date(2026, 2, 28),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.ANNUAL,
            day_count=DayCount.THIRTY_360_US,
            eom_roll=True,
        )
        p = build_schedule(ts)[0]
        mid = date(2025, 8, 29)
        whole = accrual_factor(ts, p, p.accrual_start, p.accrual_end)
        split = accrual_factor(ts, p, p.accrual_start, mid) + accrual_factor(
            ts, p, mid, p.accrual_end
        )
        assert whole == Fraction(360, 360)
        assert split == Fraction(358, 360)
        assert split != whole

    @given(ts=term_sheets())
    @_SETTINGS
    def test_i9_clean_dirty_accrued_identity(self, ts):
        grid = pricing_grid(ts, SETTLE)
        d = dirty_price(ts, SETTLE, 0.0435)
        c = clean_price(ts, SETTLE, 0.0435)
        # clean is *defined* as dirty - accrued, so that direction is exact.
        assert c == d - grid.accrued
        # The reverse subtraction is only accurate to float64 cancellation,
        # which is the honest statement of the identity.
        assert abs((d - c) - grid.accrued) <= 1e-13 * max(1.0, abs(d))
        assert grid.accrued == pytest.approx(float(accrued_interest(ts, SETTLE)), abs=1e-15)

    def test_i8_pull_to_par(self):
        ts = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2026, 1, 15),
            coupon_rate=Decimal("0.08"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        gaps = [720, 360, 180, 90, 30, 7, 1]
        errs = []
        for g in gaps:
            s = date(2026, 1, 15) - timedelta(days=g)
            errs.append(abs(dirty_price(ts, s, 0.05) - 100.0 - float(accrued_interest(ts, s))))
        # Converges monotonically to redemption value.
        assert all(a >= b - 1e-12 for a, b in zip(errs, errs[1:]))
        assert errs[-1] < 0.02

    def test_i10_determinism(self):
        u1 = random_universe(80, seed=777, reference=SETTLE)
        u2 = random_universe(80, seed=777, reference=SETTLE)
        assert u1 == u2
        p1 = BatchPricer(u1, SETTLE).dirty(np.full(80, 0.0612))
        p2 = BatchPricer(u2, SETTLE).dirty(np.full(80, 0.0612))
        assert np.array_equal(p1, p2)  # bit-identical, not merely close

    def test_i10_price_is_independent_of_evaluation_order(self):
        universe = random_universe(120, seed=55, reference=SETTLE)
        y = np.full(len(universe), 0.0533)
        forward = BatchPricer(universe, SETTLE).dirty(y)
        reversed_order = BatchPricer(list(reversed(universe)), SETTLE).dirty(y)
        assert np.allclose(forward, reversed_order[::-1], rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- #
# Adversarial / stress conditions
# --------------------------------------------------------------------------- #
class TestAdversarial:
    def test_deep_discount_century_bond(self):
        ts = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2120, 1, 15),
            coupon_rate=Decimal("0.001"),
            frequency=Frequency.ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        px = clean_price(ts, SETTLE, 0.09)
        assert 0 < px < 5
        assert yield_from_price(ts, SETTLE, px) == pytest.approx(0.09, abs=1e-10)

    def test_monthly_thirty_year_bond_1080_cashflows(self):
        ts = TermSheet(
            issue_date=date(2024, 1, 31),
            maturity_date=date(2054, 1, 31),
            coupon_rate=Decimal("0.0725"),
            frequency=Frequency.MONTHLY,
            day_count=DayCount.ACT_ACT_ICMA,
            eom_roll=True,
        )
        grid = pricing_grid(ts, SETTLE)
        assert len(grid) > 330
        px = clean_price(ts, SETTLE, 0.065)
        assert yield_from_price(ts, SETTLE, px) == pytest.approx(0.065, abs=1e-10)

    def test_one_day_before_maturity(self):
        ts = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=SETTLE + timedelta(days=1),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        px = dirty_price(ts, SETTLE, 0.05)
        assert 100.0 < px < 103.0
        assert yield_from_price(ts, SETTLE, px, dirty=True) == pytest.approx(0.05, abs=1e-9)

    def test_negative_yield_is_priced_not_rejected(self):
        ts = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2032, 1, 15),
            coupon_rate=Decimal("0.0025"),
            frequency=Frequency.ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        px = clean_price(ts, SETTLE, -0.004)
        assert px > 100
        assert yield_from_price(ts, SETTLE, px) == pytest.approx(-0.004, abs=1e-11)

    def test_zero_coupon_bonds_round_trip(self):
        ts = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2045, 1, 15),
            coupon_rate=Decimal(0),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
        )
        for y in (0.001, 0.05, 0.12):
            px = clean_price(ts, SETTLE, y)
            assert yield_from_price(ts, SETTLE, px) == pytest.approx(y, abs=1e-11)

    def test_universe_with_a_different_seed_still_holds_every_invariant(self):
        """Out-of-sample: a seed never used elsewhere in the suite."""
        universe = random_universe(400, seed=86420, reference=SETTLE)
        pricer = BatchPricer(universe, SETTLE)
        rng = np.random.default_rng(86420)
        ytms = rng.uniform(0.0002, 0.22, size=len(universe))

        recovered = pricer.solve_yields(pricer.clean(ytms))
        assert float(np.max(np.abs(recovered - ytms))) < 1e-10

        r = pricer.risk(ytms)
        assert np.all(r.dirty > 0)
        assert np.all(r.convexity > 0)
        assert np.all(r.modified_duration > 0)
        assert np.all(np.isfinite(r.dv01))
        pricer.validate_against_scalar(ytms)
