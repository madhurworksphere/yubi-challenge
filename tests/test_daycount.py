"""Day-count conventions checked against published reference values.

The 30/360 cases are the ISDA 2006 worked examples; the ACT/ACT ICMA cases are
from ICMA Rule 251.  These are the values an auditor can look up, which is the
point: a day-count bug is invisible in aggregate P&L but shows up here.
"""

from __future__ import annotations

from datetime import date
from fractions import Fraction

import pytest

from bondlab.conventions import DayCount, Frequency
from bondlab.daycount import days_between, is_leap, year_fraction


class TestActualConventions:
    def test_act_360(self):
        assert year_fraction(DayCount.ACT_360, date(2024, 1, 1), date(2024, 7, 1)) == Fraction(
            182, 360
        )

    def test_act_365f_ignores_leap(self):
        # 2024 is a leap year: 366 actual days, but ACT/365F always divides by 365.
        assert year_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2025, 1, 1)) == Fraction(
            366, 365
        )

    def test_act_act_isda_splits_at_year_boundary(self):
        # 2023-12-01 -> 2024-02-01: 31 days in 2023 (/365) + 31 days in 2024 (/366).
        got = year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 12, 1), date(2024, 2, 1))
        assert got == Fraction(31, 365) + Fraction(31, 366)

    def test_act_act_isda_whole_leap_year_is_one(self):
        assert year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 1, 1), date(2025, 1, 1)) == 1
        assert year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 1, 1), date(2024, 1, 1)) == 1

    def test_nl_365_drops_feb_29(self):
        # 2024-02-01 -> 2024-03-01 is 29 actual days, 28 excluding 29-Feb.
        assert year_fraction(DayCount.NL_365, date(2024, 2, 1), date(2024, 3, 1)) == Fraction(
            28, 365
        )

    def test_sign_is_antisymmetric(self):
        a, b = date(2021, 3, 15), date(2023, 9, 2)
        for dc in (
            DayCount.ACT_360,
            DayCount.ACT_365F,
            DayCount.ACT_ACT_ISDA,
            DayCount.NL_365,
            DayCount.THIRTY_360_US,
            DayCount.THIRTY_E_360,
        ):
            assert year_fraction(dc, a, b) == -year_fraction(dc, b, a), dc


class TestThirty360Family:
    @pytest.mark.parametrize(
        "d1,d2,eom,expected_days",
        [
            # ISDA 2006 worked examples for 30/360 Bond Basis.  The February
            # rows only match the published table when the schedule rolls on
            # an end-of-month basis, which is exactly why eom_adjust is an
            # explicit input and not an assumption.
            (date(2007, 1, 15), date(2007, 1, 30), False, 15),
            (date(2007, 1, 15), date(2007, 2, 15), False, 30),
            (date(2007, 9, 30), date(2008, 3, 31), False, 180),
            (date(2007, 9, 30), date(2007, 10, 31), False, 30),
            (date(2007, 8, 31), date(2008, 2, 29), True, 179),
            (date(2008, 2, 29), date(2008, 8, 31), True, 180),
            (date(2007, 2, 28), date(2007, 3, 5), False, 7),
            (date(2007, 2, 26), date(2008, 2, 29), True, 363),
        ],
    )
    def test_thirty_360_us(self, d1, d2, eom, expected_days):
        got = year_fraction(DayCount.THIRTY_360_US, d1, d2, eom_adjust=eom)
        assert got == Fraction(expected_days, 360)

    def test_thirty_360_us_eom_changes_february(self):
        # Same interval, different schedule convention, different answer.
        args = (DayCount.THIRTY_360_US, date(2008, 2, 29), date(2008, 8, 31))
        assert year_fraction(*args, eom_adjust=True) == Fraction(180, 360)
        assert year_fraction(*args, eom_adjust=False) == Fraction(182, 360)

    @pytest.mark.parametrize(
        "d1,d2,expected_days",
        [
            (date(2007, 1, 15), date(2007, 1, 30), 15),
            (date(2007, 9, 30), date(2008, 3, 31), 180),
            (date(2007, 8, 31), date(2008, 2, 29), 179),
            (date(2008, 2, 29), date(2008, 8, 31), 181),
            (date(2007, 2, 28), date(2007, 3, 5), 7),
        ],
    )
    def test_thirty_e_360(self, d1, d2, expected_days):
        assert year_fraction(DayCount.THIRTY_E_360, d1, d2) == Fraction(expected_days, 360)

    def test_thirty_e_360_isda_february_maturity_carve_out(self):
        # 29-Feb as the *termination* date keeps its real day number ...
        with_term = year_fraction(
            DayCount.THIRTY_E_360_ISDA,
            date(2007, 8, 31),
            date(2008, 2, 29),
            termination=date(2008, 2, 29),
        )
        # ... whereas a 29-Feb that is just a coupon date collapses to 30.
        without_term = year_fraction(
            DayCount.THIRTY_E_360_ISDA, date(2007, 8, 31), date(2008, 2, 29)
        )
        assert with_term == Fraction(179, 360)
        assert without_term == Fraction(180, 360)
        assert with_term != without_term

    def test_us_eom_rule_only_applies_when_requested(self):
        plain = year_fraction(DayCount.THIRTY_360_US, date(2008, 2, 29), date(2009, 2, 28))
        eom = year_fraction(
            DayCount.THIRTY_360_US, date(2008, 2, 29), date(2009, 2, 28), eom_adjust=True
        )
        assert eom == Fraction(360, 360)
        assert plain == Fraction(359, 360)


class TestIcma:
    def test_full_period_is_exactly_one_over_frequency(self):
        ps, pe = date(2024, 1, 15), date(2024, 7, 15)
        got = year_fraction(
            DayCount.ACT_ACT_ICMA,
            ps,
            pe,
            period_start=ps,
            period_end=pe,
            frequency=Frequency.SEMI_ANNUAL,
        )
        assert got == Fraction(1, 2)

    def test_partial_period_is_day_proportional(self):
        ps, pe = date(2024, 1, 15), date(2024, 7, 15)
        mid = date(2024, 4, 15)
        got = year_fraction(
            DayCount.ACT_ACT_ICMA,
            ps,
            mid,
            period_start=ps,
            period_end=pe,
            frequency=Frequency.SEMI_ANNUAL,
        )
        assert got == Fraction(days_between(ps, mid), days_between(ps, pe) * 2)

    def test_missing_period_context_raises_rather_than_guessing(self):
        with pytest.raises(ValueError, match="requires period_start"):
            year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 1, 15), date(2024, 7, 15))

    def test_zero_frequency_rejected(self):
        with pytest.raises(ValueError, match="undefined for a zero-coupon"):
            year_fraction(
                DayCount.ACT_ACT_ICMA,
                date(2024, 1, 15),
                date(2024, 7, 15),
                period_start=date(2024, 1, 15),
                period_end=date(2024, 7, 15),
                frequency=Frequency.ZERO,
            )

    def test_degenerate_period_rejected(self):
        with pytest.raises(ValueError, match="degenerate coupon period"):
            year_fraction(
                DayCount.ACT_ACT_ICMA,
                date(2024, 1, 15),
                date(2024, 7, 15),
                period_start=date(2024, 7, 15),
                period_end=date(2024, 7, 15),
                frequency=Frequency.SEMI_ANNUAL,
            )


class TestExactness:
    def test_results_are_exact_rationals_not_floats(self):
        got = year_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2024, 1, 4))
        assert isinstance(got, Fraction)
        # 3/365 is not representable in binary floating point; the exact
        # rational is what lets the Decimal oracle be exact too.
        assert got * 365 == 3

    def test_leap_detection(self):
        assert is_leap(2024) and is_leap(2000)
        assert not is_leap(1900) and not is_leap(2023)
