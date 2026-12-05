"""Pricing against closed-form answers, plus solver behaviour."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondlab.cashflows import accrued_interest, cashflows, is_ex_dividend
from bondlab.conventions import DayCount, Frequency, YieldConvention
from bondlab.pricing import (
    YieldSolverError,
    clean_price,
    dirty_price,
    price_from_yield,
    pricing_grid,
    yield_from_price,
)
from bondlab.risk import risk_profile
from bondlab.termsheet import TermSheet


def bullet(coupon="0.05", freq=Frequency.SEMI_ANNUAL, **kw) -> TermSheet:
    base = dict(
        issue_date=date(2020, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal(coupon),
        frequency=freq,
        day_count=DayCount.ACT_ACT_ICMA,
        identifier="BULLET",
    )
    base.update(kw)
    return TermSheet(**base)


def annuity_price(coupon: float, y: float, f: int, n: int, redemption: float = 100.0) -> float:
    """Textbook bond price on a coupon date."""
    v = 1.0 / (1.0 + y / f)
    c = coupon / f * 100.0
    return c * (1.0 - v**n) / (y / f) + redemption * v**n


class TestClosedForm:
    @pytest.mark.parametrize("y", [0.001, 0.02, 0.05, 0.08, 0.15])
    @pytest.mark.parametrize("freq", [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY])
    def test_on_coupon_date_matches_annuity_formula(self, y, freq):
        ts = bullet(freq=freq)
        settle = date(2025, 1, 15)  # a coupon date for every tested frequency
        n = int(freq) * 5
        expected = annuity_price(0.05, y, int(freq), n)
        clean, dirty, acc = price_from_yield(ts, settle, y)
        assert acc == 0.0
        assert clean == pytest.approx(expected, abs=1e-11)
        assert dirty == pytest.approx(expected, abs=1e-11)

    def test_par_bond_prices_at_par_on_a_coupon_date(self):
        ts = bullet("0.05")
        assert clean_price(ts, date(2025, 1, 15), 0.05) == pytest.approx(100.0, abs=1e-12)

    def test_premium_and_discount_ordering(self):
        ts = bullet("0.05")
        s = date(2025, 1, 15)
        assert clean_price(ts, s, 0.03) > 100.0 > clean_price(ts, s, 0.07)

    def test_zero_coupon_closed_form(self):
        ts = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2030, 1, 15),
            coupon_rate=Decimal(0),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
            identifier="ZCB",
        )
        settle = date(2025, 1, 15)
        t = (date(2030, 1, 15) - settle).days / 365.0
        assert dirty_price(ts, settle, 0.06) == pytest.approx(100.0 * 1.06**-t, abs=1e-11)

    def test_redemption_above_par_is_honoured(self):
        ts = bullet("0.05", redemption=Decimal("102"))
        settle = date(2025, 1, 15)
        expected = annuity_price(0.05, 0.05, 2, 10, redemption=102.0)
        assert clean_price(ts, settle, 0.05) == pytest.approx(expected, abs=1e-11)
        assert clean_price(ts, settle, 0.05) > 100.0


class TestAccruedInterest:
    def test_zero_on_coupon_date(self):
        assert accrued_interest(bullet(), date(2025, 1, 15)) == 0

    def test_mid_period_is_day_proportional_under_icma(self):
        ts = bullet()
        s = date(2025, 4, 15)
        start, end = date(2025, 1, 15), date(2025, 7, 15)
        expected = 0.05 * 100 * (s - start).days / (end - start).days / 2
        assert float(accrued_interest(ts, s)) == pytest.approx(expected, abs=1e-12)

    def test_accrued_is_continuous_across_the_period(self):
        ts = bullet()
        day_before = accrued_interest(ts, date(2025, 7, 14))
        full_coupon = 0.05 / 2 * 100
        assert 0 < float(day_before) < full_coupon
        assert float(day_before) == pytest.approx(full_coupon * 181 / 181, rel=0.02)
        assert accrued_interest(ts, date(2025, 7, 15)) == 0

    def test_dirty_minus_clean_equals_accrued(self):
        ts = bullet()
        s = date(2025, 4, 15)
        clean, dirty, acc = price_from_yield(ts, s, 0.047)
        assert dirty - clean == pytest.approx(acc, abs=1e-13)


class TestExDividend:
    def test_ex_dividend_window_flips_the_sign_of_accrued(self):
        ts = bullet(ex_dividend_days=7)
        inside = date(2025, 7, 10)
        outside = date(2025, 6, 10)
        assert is_ex_dividend(ts, inside)
        assert not is_ex_dividend(ts, outside)
        assert accrued_interest(ts, inside) < 0
        assert accrued_interest(ts, outside) > 0

    def test_ex_dividend_drops_the_imminent_coupon(self):
        ts = bullet(ex_dividend_days=7)
        cum = bullet(ex_dividend_days=0)
        s = date(2025, 7, 10)
        n_ex = len(pricing_grid(ts, s).amounts)
        n_cum = len(pricing_grid(cum, s).amounts)
        assert n_ex == n_cum - 1

    def test_ex_dividend_bond_is_cheaper_dirty(self):
        s = date(2025, 7, 10)
        assert dirty_price(bullet(ex_dividend_days=7), s, 0.05) < dirty_price(bullet(), s, 0.05)


class TestYieldSolver:
    @pytest.mark.parametrize("y", [-0.004, 0.0001, 0.01, 0.0525, 0.11, 0.35, 1.2])
    def test_round_trip(self, y):
        ts = bullet()
        s = date(2025, 4, 15)
        px = clean_price(ts, s, y)
        assert yield_from_price(ts, s, px) == pytest.approx(y, abs=1e-12)

    def test_round_trip_on_dirty_price(self):
        ts = bullet()
        s = date(2025, 4, 15)
        d = dirty_price(ts, s, 0.0637)
        assert yield_from_price(ts, s, d, dirty=True) == pytest.approx(0.0637, abs=1e-12)

    def test_diagnostics_are_exposed(self):
        ts = bullet()
        s = date(2025, 4, 15)
        _y, diag = yield_from_price(ts, s, 97.5, diagnostics=True)
        assert diag.bracketed
        assert diag.iterations < 30
        assert abs(diag.residual) < 1e-9
        assert diag.method in {"newton", "safeguarded", "bisection"}

    def test_bad_guess_still_converges(self):
        ts = bullet()
        s = date(2025, 4, 15)
        px = clean_price(ts, s, 0.06)
        assert yield_from_price(ts, s, px, guess=5.0) == pytest.approx(0.06, abs=1e-11)
        assert yield_from_price(ts, s, px, guess=-0.9) == pytest.approx(0.06, abs=1e-11)

    def test_unattainable_price_raises_rather_than_returning_nonsense(self):
        ts = bullet()
        with pytest.raises(YieldSolverError):
            yield_from_price(ts, date(2025, 4, 15), -5.0)
        # Above the price attainable at the yield floor, the inverse simply
        # does not exist; the solver must say so rather than return a bound.
        with pytest.raises(YieldSolverError, match="exceeds the maximum attainable"):
            yield_from_price(ts, date(2025, 4, 15), 1e60)

    def test_long_monthly_bond_does_not_overflow(self):
        # 0.02 ** -360 overflows float64; the bracket must never evaluate there.
        ts = bullet(freq=Frequency.MONTHLY, maturity_date=date(2055, 1, 15))
        s = date(2025, 4, 15)
        px = clean_price(ts, s, 0.045)
        assert yield_from_price(ts, s, px) == pytest.approx(0.045, abs=1e-11)


class TestMonotonicityAndShape:
    def test_price_strictly_decreases_in_yield(self):
        ts = bullet()
        s = date(2025, 4, 15)
        prices = [dirty_price(ts, s, y) for y in [0.0, 0.01, 0.03, 0.05, 0.09, 0.2, 0.5]]
        assert all(a > b for a, b in zip(prices, prices[1:]))

    def test_price_is_convex_in_yield(self):
        ts = bullet()
        s = date(2025, 4, 15)
        ys = [0.02 + 0.005 * i for i in range(12)]
        px = [dirty_price(ts, s, y) for y in ys]
        second = [px[i - 1] - 2 * px[i] + px[i + 1] for i in range(1, len(px) - 1)]
        assert all(d > 0 for d in second)

    def test_longer_maturity_has_longer_duration(self):
        s = date(2025, 4, 15)
        short = risk_profile(bullet(maturity_date=date(2027, 1, 15)), s, ytm=0.05)
        long = risk_profile(bullet(maturity_date=date(2045, 1, 15)), s, ytm=0.05)
        assert long.modified_duration > short.modified_duration
        assert long.convexity > short.convexity

    def test_higher_coupon_has_shorter_duration(self):
        s = date(2025, 4, 15)
        lo = risk_profile(bullet("0.02"), s, ytm=0.05)
        hi = risk_profile(bullet("0.09"), s, ytm=0.05)
        assert hi.modified_duration < lo.modified_duration

    def test_zero_coupon_macaulay_duration_equals_time_to_maturity(self):
        ts = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2030, 1, 15),
            coupon_rate=Decimal(0),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
        )
        s = date(2025, 1, 15)
        prof = risk_profile(ts, s, ytm=0.05)
        assert prof.macaulay_duration == pytest.approx(
            (date(2030, 1, 15) - s).days / 365.0, abs=1e-12
        )


class TestSimpleLastPeriod:
    def test_simple_yield_differs_from_compound_in_the_final_period(self):
        ts = bullet(
            maturity_date=date(2025, 7, 15), yield_convention=YieldConvention.SIMPLE_LAST_PERIOD
        )
        compound = bullet(maturity_date=date(2025, 7, 15))
        s = date(2025, 4, 15)
        simple_px = dirty_price(ts, s, 0.05)
        comp_px = dirty_price(compound, s, 0.05)
        assert simple_px != comp_px
        assert abs(simple_px - comp_px) < 0.05  # same ballpark, different convention

    def test_simple_round_trip(self):
        ts = bullet(
            maturity_date=date(2025, 7, 15), yield_convention=YieldConvention.SIMPLE_LAST_PERIOD
        )
        s = date(2025, 4, 15)
        px = clean_price(ts, s, 0.0712)
        assert yield_from_price(ts, s, px) == pytest.approx(0.0712, abs=1e-12)


class TestCashFlowIntegrity:
    def test_coupons_plus_redemption_are_complete(self):
        ts = bullet()
        flows = cashflows(ts)
        coupons = [cf for cf in flows if cf.kind.value == "COUPON"]
        redemptions = [cf for cf in flows if cf.kind.value == "REDEMPTION"]
        assert len(coupons) == 20
        assert len(redemptions) == 1
        assert float(redemptions[0].amount) == 100.0
        assert all(float(c.amount) == pytest.approx(2.5, abs=1e-12) for c in coupons)

    def test_flows_are_ordered_and_redemption_is_last(self):
        flows = cashflows(bullet())
        assert [cf.payment_date for cf in flows] == sorted(cf.payment_date for cf in flows)
        assert flows[-1].kind.value == "REDEMPTION"

    def test_stub_coupon_is_not_a_full_coupon(self):
        ts = bullet(issue_date=date(2020, 3, 15), first_coupon_date=date(2020, 7, 15))
        first = cashflows(ts)[0]
        assert float(first.amount) < 2.5
        assert float(first.amount) == pytest.approx(
            2.5
            * (date(2020, 7, 15) - date(2020, 3, 15)).days
            / (date(2020, 7, 15) - date(2020, 1, 15)).days,
            abs=1e-12,
        )

    def test_no_cashflows_left_after_maturity(self):
        with pytest.raises(ValueError, match=r"no remaining cash flows|on or after maturity"):
            pricing_grid(bullet(), date(2030, 1, 15))
