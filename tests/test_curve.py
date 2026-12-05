"""Zero curve: interpolation, bootstrap self-consistency, Z-spread."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import pytest

from bondlab.calendars import add_months
from bondlab.conventions import DayCount, Frequency
from bondlab.curve import (
    ZeroCurve,
    bootstrap_from_par,
    key_rate_curve_durations,
    price_from_curve,
    z_spread,
)
from bondlab.risk import risk_profile
from bondlab.termsheet import TermSheet

REF = date(2025, 12, 8)

PAR_QUOTES = [
    (add_months(REF, 12), 0.0625, 2),
    (add_months(REF, 24), 0.0665, 2),
    (add_months(REF, 60), 0.0702, 2),
    (add_months(REF, 120), 0.0724, 2),
    (add_months(REF, 360), 0.0731, 2),
]


def par_bond(maturity: date, rate: float, freq: int) -> TermSheet:
    return TermSheet(
        issue_date=REF,
        maturity_date=maturity,
        coupon_rate=Decimal(repr(rate)),
        frequency=Frequency(freq),
        day_count=DayCount.ACT_365F,
        settlement_lag=0,
        identifier="PAR",
    )


@pytest.fixture(scope="module")
def curve() -> ZeroCurve:
    return bootstrap_from_par(REF, PAR_QUOTES)


class TestInterpolation:
    def test_discount_at_zero_is_one(self, curve):
        assert curve.discount(0.0) == 1.0
        assert curve.discount(-1.0) == 1.0

    def test_discount_factors_are_strictly_decreasing(self, curve):
        ts = [i * 0.1 for i in range(1, 400)]
        dfs = [curve.discount(t) for t in ts]
        assert all(a > b > 0 for a, b in zip(dfs, dfs[1:]))

    def test_zero_rate_reproduces_pillar_values(self, curve):
        for t, z in zip(curve.times, curve.zeros):
            assert curve.zero_rate(t) == pytest.approx(z, abs=1e-12)

    def test_log_linear_means_piecewise_constant_forwards(self, curve):
        """Within one bucket the instantaneous forward must be flat."""
        t0, t1 = curve.times[1], curve.times[2]
        a = curve.forward(t0 + 0.01, t0 + 0.02)
        b = curve.forward(t1 - 0.02, t1 - 0.01)
        assert a == pytest.approx(b, rel=1e-10)

    def test_forward_rates_are_consistent_with_discount_factors(self, curve):
        t1, t2 = 1.3, 4.7
        f = curve.forward(t1, t2)
        assert curve.discount(t2) == pytest.approx(
            curve.discount(t1) * math.exp(-f * (t2 - t1)), rel=1e-12
        )

    def test_extrapolation_beyond_the_last_pillar_is_flat_forward(self, curve):
        last = curve.times[-1]
        f1 = curve.forward(last + 1.0, last + 2.0)
        f2 = curve.forward(last + 10.0, last + 11.0)
        assert f1 == pytest.approx(f2, rel=1e-10)

    def test_malformed_curves_are_rejected(self):
        with pytest.raises(ValueError, match="equal length"):
            ZeroCurve(REF, (1.0, 2.0), (0.05,))
        with pytest.raises(ValueError, match="at least one pillar"):
            ZeroCurve(REF, (), ())
        with pytest.raises(ValueError, match="strictly increasing"):
            ZeroCurve(REF, (2.0, 1.0), (0.05, 0.06))
        with pytest.raises(ValueError, match="strictly positive"):
            ZeroCurve(REF, (0.0, 1.0), (0.05, 0.06))


class TestBootstrap:
    def test_curve_reprices_its_own_inputs_at_par(self, curve):
        for maturity, rate, freq in PAR_QUOTES:
            dirty = price_from_curve(par_bond(maturity, rate, freq), REF, curve)[1]
            assert dirty == pytest.approx(100.0, abs=1e-9)

    def test_pillar_count_matches_quote_count(self, curve):
        assert len(curve.times) == len(PAR_QUOTES)

    def test_upward_sloping_par_curve_gives_zeros_above_par(self, curve):
        # For an upward-sloping par curve the zero curve sits above it.
        for (_maturity, rate, _freq), z in zip(PAR_QUOTES[2:], curve.zeros[2:], strict=True):
            annual_equiv = 2 * (math.exp(z / 2) - 1)
            assert annual_equiv > rate

    def test_non_monotonic_quotes_are_rejected(self):
        with pytest.raises(ValueError, match="strictly increasing"):
            bootstrap_from_par(REF, [PAR_QUOTES[2], PAR_QUOTES[0]])

    def test_quote_before_reference_is_rejected(self):
        with pytest.raises(ValueError, match="not after the reference date"):
            bootstrap_from_par(REF, [(date(2020, 1, 1), 0.05, 2)])

    def test_flat_par_curve_gives_a_flat_zero_curve(self):
        quotes = [(add_months(REF, m), 0.06, 2) for m in (12, 24, 60, 120)]
        c = bootstrap_from_par(REF, quotes)
        assert max(c.zeros) - min(c.zeros) < 5e-4


class TestZSpread:
    def test_zero_spread_when_priced_on_the_curve(self, curve):
        bond = TermSheet(
            issue_date=add_months(REF, -18),
            maturity_date=add_months(REF, 84),
            coupon_rate=Decimal("0.0690"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        on_curve = price_from_curve(bond, REF, curve)[0]
        assert z_spread(bond, REF, curve, on_curve) == pytest.approx(0.0, abs=1e-10)

    @pytest.mark.parametrize("spread", [-0.004, 0.0015, 0.0125, 0.05])
    def test_round_trip(self, curve, spread):
        bond = TermSheet(
            issue_date=add_months(REF, -6),
            maturity_date=add_months(REF, 120),
            coupon_rate=Decimal("0.0775"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        px = price_from_curve(bond, REF, curve, spread)[0]
        assert z_spread(bond, REF, curve, px) == pytest.approx(spread, abs=1e-10)

    def test_cheaper_bond_has_wider_spread(self, curve):
        bond = TermSheet(
            issue_date=add_months(REF, -6),
            maturity_date=add_months(REF, 120),
            coupon_rate=Decimal("0.0775"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        fair = price_from_curve(bond, REF, curve)[0]
        assert z_spread(bond, REF, curve, fair - 2.0) > z_spread(bond, REF, curve, fair)


class TestCurveRisk:
    def test_parallel_shift_moves_every_pillar(self, curve):
        up = curve.parallel_shift(10.0)
        assert all(b - a == pytest.approx(1e-3) for a, b in zip(curve.zeros, up.zeros))

    def test_bumping_one_pillar_is_local(self, curve):
        bumped = curve.bumped(1, 25.0)
        # A point well before the previous pillar is untouched by a bump at
        # pillar 1: log-linear interpolation is local by construction.
        t_before = curve.times[0] * 0.5
        assert bumped.discount(t_before) == pytest.approx(curve.discount(t_before), rel=1e-15)
        assert bumped.discount(curve.times[1]) != pytest.approx(
            curve.discount(curve.times[1]), rel=1e-15
        )

    def test_key_rate_durations_are_positive_and_ordered(self, curve):
        bond = TermSheet(
            issue_date=add_months(REF, -12),
            maturity_date=add_months(REF, 120),
            coupon_rate=Decimal("0.07"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        krd = key_rate_curve_durations(bond, REF, curve)
        assert all(v >= -1e-9 for v in krd.values())
        # A bullet's risk concentrates at its own maturity pillar.
        assert max(krd, key=lambda t: krd[t]) == pytest.approx(curve.times[3], rel=0.01)

    def test_curve_duration_is_close_to_yield_duration(self, curve):
        bond = TermSheet(
            issue_date=add_months(REF, -12),
            maturity_date=add_months(REF, 60),
            coupon_rate=Decimal("0.07"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
        )
        px = price_from_curve(bond, REF, curve)[0]
        prof = risk_profile(bond, REF, clean=px)
        krd_sum = sum(key_rate_curve_durations(bond, REF, curve).values())
        assert krd_sum == pytest.approx(prof.modified_duration, rel=0.08)
