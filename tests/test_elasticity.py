"""Demand calibration and issuance elasticity."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import pytest

from bondlab.calendars import add_months
from bondlab.conventions import DayCount, Frequency
from bondlab.elasticity import (
    DemandCurve,
    analyse_issuance,
    calibrate_logistic_demand,
)
from bondlab.risk import risk_profile
from bondlab.termsheet import TermSheet

REF = date(2025, 12, 8)


def bond() -> TermSheet:
    return TermSheet(
        issue_date=REF,
        maturity_date=add_months(REF, 120),
        coupon_rate=Decimal("0.0725"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_ACT_ICMA,
        settlement_lag=0,
        identifier="NEW-10Y",
    )


class TestDemandCurve:
    def test_quantity_is_increasing_and_bounded(self):
        d = DemandCurve(q_max=1000.0, y_mid=0.07, beta=0.004)
        qs = [d.quantity(0.05 + 0.002 * i) for i in range(20)]
        assert all(a < b for a, b in zip(qs, qs[1:]))
        assert all(0 < q < 1000.0 for q in qs)
        assert d.quantity(0.07) == pytest.approx(500.0)

    def test_quantity_is_numerically_stable_in_both_tails(self):
        d = DemandCurve(q_max=1000.0, y_mid=0.07, beta=0.004)
        assert d.quantity(-10.0) == pytest.approx(0.0, abs=1e-9)
        assert d.quantity(10.0) == pytest.approx(1000.0, abs=1e-9)

    def test_clearing_yield_inverts_quantity(self):
        d = DemandCurve(q_max=1000.0, y_mid=0.07, beta=0.004)
        for size in (1.0, 120.0, 500.0, 870.0, 999.0):
            assert d.quantity(d.clearing_yield(size)) == pytest.approx(size, rel=1e-12)

    def test_derivative_matches_finite_difference(self):
        d = DemandCurve(q_max=1000.0, y_mid=0.07, beta=0.004)
        h = 1e-7
        for y in (0.055, 0.07, 0.085):
            fd = (d.quantity(y + h) - d.quantity(y - h)) / (2 * h)
            assert d.dq_dy(y) == pytest.approx(fd, rel=1e-5)

    def test_unfillable_size_is_rejected(self):
        d = DemandCurve(q_max=1000.0, y_mid=0.07, beta=0.004)
        with pytest.raises(ValueError, match="strictly inside"):
            d.clearing_yield(1000.0)
        with pytest.raises(ValueError, match="strictly inside"):
            d.clearing_yield(0.0)

    def test_invalid_parameters_rejected(self):
        with pytest.raises(ValueError, match="q_max must be positive"):
            DemandCurve(q_max=0.0, y_mid=0.07, beta=0.004)
        with pytest.raises(ValueError, match="beta must be positive"):
            DemandCurve(q_max=100.0, y_mid=0.07, beta=-0.001)


class TestCalibration:
    def test_recovers_the_parameters_it_was_generated_from(self):
        truth = DemandCurve(q_max=1000.0, y_mid=0.0712, beta=0.0035)
        obs = [(y, truth.quantity(y)) for y in (0.062, 0.066, 0.070, 0.074, 0.078, 0.082)]
        fit = calibrate_logistic_demand(obs, q_max=1000.0)
        assert fit.y_mid == pytest.approx(truth.y_mid, abs=1e-10)
        assert fit.beta == pytest.approx(truth.beta, abs=1e-10)
        assert fit.r_squared == pytest.approx(1.0, abs=1e-12)

    def test_noisy_book_still_fits_well(self):
        truth = DemandCurve(q_max=1000.0, y_mid=0.0712, beta=0.0035)
        noise = [1.03, 0.97, 1.02, 0.98, 1.01, 0.99]
        obs = [
            (y, truth.quantity(y) * k)
            for y, k in zip((0.062, 0.066, 0.070, 0.074, 0.078, 0.082), noise)
        ]
        fit = calibrate_logistic_demand(obs, q_max=1000.0)
        assert fit.r_squared > 0.99
        assert fit.y_mid == pytest.approx(truth.y_mid, abs=5e-4)
        assert fit.n_obs == 6
        assert math.isfinite(fit.residual_std)

    def test_too_few_points_rejected(self):
        with pytest.raises(ValueError, match="at least 3"):
            calibrate_logistic_demand([(0.06, 100.0), (0.07, 200.0)], q_max=1000.0)

    def test_quantity_at_or_above_q_max_rejected(self):
        with pytest.raises(ValueError, match="strictly below q_max"):
            calibrate_logistic_demand([(0.06, 100.0), (0.07, 200.0), (0.08, 1000.0)], q_max=1000.0)

    def test_downward_sloping_book_rejected(self):
        with pytest.raises(ValueError, match="not a valid book-building curve"):
            calibrate_logistic_demand([(0.06, 800.0), (0.07, 500.0), (0.08, 200.0)], q_max=1000.0)

    def test_single_yield_level_rejected(self):
        with pytest.raises(ValueError, match="more than one yield level"):
            calibrate_logistic_demand([(0.07, 100.0), (0.07, 200.0), (0.07, 300.0)], q_max=1000.0)

    def test_q_max_defaults_above_the_largest_observation(self):
        fit = calibrate_logistic_demand([(0.06, 100.0), (0.07, 300.0), (0.08, 600.0)])
        assert fit.q_max > 600.0


class TestIssuanceAnalysis:
    @staticmethod
    def _demand() -> DemandCurve:
        return DemandCurve(q_max=1200.0, y_mid=0.0725, beta=0.0040)

    def test_bigger_deal_needs_a_higher_yield_and_a_lower_price(self):
        ts, d = bond(), self._demand()
        small = analyse_issuance(ts, REF, d, 300.0)
        large = analyse_issuance(ts, REF, d, 900.0)
        assert large.clearing_yield > small.clearing_yield
        assert large.clean_price < small.clean_price
        assert large.concession_bp_vs_fair > small.concession_bp_vs_fair
        assert large.price_concession > small.price_concession

    def test_elasticity_is_negative_and_finite(self):
        a = analyse_issuance(bond(), REF, self._demand(), 700.0)
        assert a.price_elasticity_of_demand < 0
        assert math.isfinite(a.price_elasticity_of_demand)

    def test_yield_elasticity_identity(self):
        """epsilon_y = -ModDur * y must hold exactly."""
        a = analyse_issuance(bond(), REF, self._demand(), 700.0)
        assert a.yield_elasticity_of_price == pytest.approx(
            -a.modified_duration * a.clearing_yield, rel=1e-12
        )

    def test_elasticity_matches_a_numerical_derivative(self):
        ts, d = bond(), self._demand()
        a = analyse_issuance(ts, REF, d, 700.0)
        y = a.clearing_yield
        h = 1e-7
        q0, q1 = d.quantity(y - h), d.quantity(y + h)
        p0 = risk_profile(ts, REF, ytm=y - h).dirty_price
        p1 = risk_profile(ts, REF, ytm=y + h).dirty_price
        numeric = ((q1 - q0) / (p1 - p0)) * (a.dirty_price / d.quantity(y))
        assert a.price_elasticity_of_demand == pytest.approx(numeric, rel=1e-4)

    def test_proceeds_maximiser_beats_the_target_allocation(self):
        a = analyse_issuance(bond(), REF, self._demand(), 400.0)
        assert a.max_proceeds >= a.proceeds - 1e-9
        assert 0 < a.proceeds_maximising_size < 1200.0

    def test_fair_yield_defaults_to_the_book_midpoint(self):
        d = self._demand()
        a = analyse_issuance(bond(), REF, d, 600.0)
        assert a.clearing_yield == pytest.approx(d.y_mid, abs=1e-3)
        assert abs(a.concession_bp_vs_fair) < 10.0

    def test_non_positive_size_rejected(self):
        with pytest.raises(ValueError, match="target_size must be positive"):
            analyse_issuance(bond(), REF, self._demand(), 0.0)
