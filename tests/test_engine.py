"""Batch engine: layout, kernels, solver and failure modes."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bondlab.conventions import DayCount, Frequency, YieldConvention
from bondlab.engine import BatchPricer, round_trip_error
from bondlab.pricing import clean_price, dirty_price
from bondlab.risk import risk_profile
from bondlab.termsheet import TermSheet
from bondlab.universe import load_universe_csv, random_universe, write_universe_csv

SETTLE = date(2025, 12, 8)


@pytest.fixture(scope="module")
def universe():
    return random_universe(400, seed=1234, reference=SETTLE)


@pytest.fixture(scope="module")
def pricer(universe):
    return BatchPricer(universe, SETTLE)


class TestLayout:
    def test_lengths_and_ownership(self, pricer, universe):
        assert len(pricer) == len(universe)
        assert pricer.n_cashflows == int(pricer._counts.sum())
        assert pricer._owner.shape == (pricer.n_cashflows,)
        assert pricer._owner[0] == 0
        assert pricer._owner[-1] == len(universe) - 1
        assert np.all(np.diff(pricer._owner) >= 0)  # CSR layout is sorted

    def test_bond_order_is_preserved(self, pricer, universe):
        assert [b.identifier for b in pricer.bonds] == [b.identifier for b in universe]

    def test_empty_universe_rejected(self):
        with pytest.raises(ValueError, match="empty bond universe"):
            BatchPricer([], SETTLE)

    def test_simple_last_period_bond_is_rejected_not_mispriced(self):
        ts = TermSheet(
            issue_date=date(2025, 7, 15),
            maturity_date=date(2026, 1, 15),
            coupon_rate=Decimal("0.05"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCount.ACT_ACT_ICMA,
            yield_convention=YieldConvention.SIMPLE_LAST_PERIOD,
            identifier="SIMPLE",
        )
        with pytest.raises(ValueError, match="SIMPLE_LAST_PERIOD"):
            BatchPricer([ts], SETTLE)


class TestKernels:
    def test_dirty_matches_scalar(self, pricer, universe):
        rng = np.random.default_rng(0)
        y = rng.uniform(0.001, 0.15, len(universe))
        batch = pricer.dirty(y)
        for i, ts in enumerate(universe):
            assert batch[i] == pytest.approx(dirty_price(ts, SETTLE, float(y[i])), abs=1e-10)

    def test_clean_matches_scalar(self, pricer, universe):
        y = np.full(len(universe), 0.0512)
        batch = pricer.clean(y)
        for i, ts in enumerate(universe):
            assert batch[i] == pytest.approx(clean_price(ts, SETTLE, 0.0512), abs=1e-10)

    def test_scalar_yield_broadcasts(self, pricer):
        assert np.allclose(pricer.dirty(0.05), pricer.dirty(np.full(len(pricer), 0.05)))

    def test_wrong_shape_rejected(self, pricer):
        with pytest.raises(ValueError, match="expected"):
            pricer.dirty(np.full(len(pricer) + 1, 0.05))

    def test_yield_below_singularity_rejected(self, pricer):
        with pytest.raises(ValueError, match="discount singularity"):
            pricer.dirty(np.full(len(pricer), -50.0))

    def test_derivatives_match_finite_difference(self, pricer):
        y = np.full(len(pricer), 0.06)
        p, d1, d2 = pricer.derivatives(y)
        h = 1e-5
        up, dn = pricer.dirty(y + h), pricer.dirty(y - h)
        assert np.allclose(d1, (up - dn) / (2 * h), rtol=1e-5, atol=1e-6)
        assert np.allclose(d2, (up - 2 * p + dn) / (h * h), rtol=1e-3, atol=1e-3)

    def test_risk_block_matches_scalar(self, pricer, universe):
        y = np.full(len(universe), 0.0475)
        r = pricer.risk(y)
        for i in range(0, len(universe), 17):
            prof = risk_profile(universe[i], SETTLE, ytm=0.0475)
            assert r.modified_duration[i] == pytest.approx(prof.modified_duration, abs=1e-11)
            assert r.macaulay_duration[i] == pytest.approx(prof.macaulay_duration, abs=1e-11)
            assert r.convexity[i] == pytest.approx(prof.convexity, abs=1e-9)
            assert r.price_elasticity[i] == pytest.approx(prof.price_elasticity, abs=1e-11)

    def test_validate_against_scalar_self_check(self, pricer):
        out = pricer.validate_against_scalar(np.full(len(pricer), 0.055))
        assert out["max_abs_error"] < 1e-10

    def test_validate_against_scalar_raises_on_a_broken_tolerance(self, pricer):
        with pytest.raises(AssertionError, match="divergence"):
            pricer.validate_against_scalar(np.full(len(pricer), 0.055), tol=0.0)


class TestBatchSolver:
    @pytest.mark.parametrize("y", [0.0005, 0.02, 0.055, 0.13, 0.4])
    def test_flat_yield_round_trip(self, pricer, y):
        assert round_trip_error(pricer, np.full(len(pricer), y)) < 1e-10

    def test_dispersed_yield_round_trip(self, pricer):
        rng = np.random.default_rng(77)
        y = rng.uniform(0.0002, 0.22, len(pricer))
        assert round_trip_error(pricer, y) < 1e-10

    def test_dirty_price_input(self, pricer):
        y = np.full(len(pricer), 0.0644)
        got = pricer.solve_yields(pricer.dirty(y), dirty=True)
        assert np.max(np.abs(got - y)) < 1e-10

    def test_wrong_shape_rejected(self, pricer):
        with pytest.raises(ValueError, match="expected"):
            pricer.solve_yields(np.ones(len(pricer) + 3))

    def test_non_positive_price_rejected(self, pricer):
        bad = pricer.clean(np.full(len(pricer), 0.05))
        bad[0] = -1e6
        with pytest.raises(ValueError, match="non-positive dirty price"):
            pricer.solve_yields(bad)

    def test_unattainable_price_rejected(self, pricer):
        # Deeply negative yields make a bond arbitrarily expensive, so an
        # "absurd" price is often still attainable; this one is above the
        # price at the discount singularity, where no inverse exists.
        bad = pricer.clean(np.full(len(pricer), 0.05))
        bad[3] = 1e250
        with pytest.raises(ValueError, match=r"attainable maximum|did not converge"):
            pricer.solve_yields(bad)

    def test_solver_never_returns_a_silently_wrong_yield(self, pricer):
        """Post-condition: every returned yield reprices to its target."""
        rng = np.random.default_rng(5)
        y = rng.uniform(0.0005, 0.2, len(pricer))
        target = pricer.clean(y)
        got = pricer.solve_yields(target)
        assert np.max(np.abs(pricer.clean(got) - target)) < 1e-9


class TestScenarios:
    def test_scenario_matrix_shape_and_values(self, pricer):
        shifts = [-0.01, 0.0, 0.01]
        base = np.full(len(pricer), 0.05)
        m = pricer.scenario_matrix(shifts, base)
        assert m.shape == (3, len(pricer))
        assert np.allclose(m[1], pricer.dirty(base))
        assert np.all(m[0] > m[1])
        assert np.all(m[1] > m[2])

    def test_scenario_matrix_matches_repeated_pricing(self, pricer):
        shifts = [-0.005, 0.0075]
        base = np.full(len(pricer), 0.042)
        m = pricer.scenario_matrix(shifts, base)
        for i, s in enumerate(shifts):
            assert np.allclose(m[i], pricer.dirty(base + s), rtol=0, atol=1e-12)


class TestUniverseIo:
    def test_csv_round_trip(self, tmp_path, universe):
        path = tmp_path / "u.csv"
        write_universe_csv(universe, path)
        loaded = load_universe_csv(path)
        assert len(loaded) == len(universe)
        for a, b in zip(universe, loaded):
            assert a.issue_date == b.issue_date
            assert a.maturity_date == b.maturity_date
            assert a.coupon_rate == b.coupon_rate
            assert a.frequency == b.frequency
            assert a.day_count == b.day_count
            assert a.eom_roll == b.eom_roll

    def test_prices_survive_the_round_trip(self, tmp_path, universe):
        path = tmp_path / "u.csv"
        write_universe_csv(universe, path)
        loaded = load_universe_csv(path)
        y = np.full(len(universe), 0.058)
        assert np.allclose(
            BatchPricer(universe, SETTLE).dirty(y),
            BatchPricer(loaded, SETTLE).dirty(y),
            rtol=0,
            atol=0,
        )

    def test_malformed_row_names_the_offender(self, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text(
            "identifier,issue_date,maturity_date,coupon_rate,frequency,day_count\n"
            "BAD001,2030-01-01,2020-01-01,0.05,2,ACT/ACT ICMA\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="BAD001"):
            load_universe_csv(path)

    def test_different_seeds_give_different_universes(self):
        a = random_universe(50, seed=1, reference=SETTLE)
        b = random_universe(50, seed=2, reference=SETTLE)
        assert a != b
