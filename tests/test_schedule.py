"""Schedule generation, stub decomposition and calendar rolling."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from fractions import Fraction

import pytest

from bondlab.calendars import Calendar, NullCalendar, add_months, days_in_month
from bondlab.conventions import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    StubPosition,
)
from bondlab.schedule import accrual_factor, build_schedule
from bondlab.termsheet import TermSheet


def _bond(**kw) -> TermSheet:
    base = dict(
        issue_date=date(2020, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_ACT_ICMA,
        identifier="T",
    )
    base.update(kw)
    return TermSheet(**base)


class TestRegularSchedules:
    def test_period_count_and_endpoints(self):
        s = build_schedule(_bond())
        assert len(s) == 20
        assert s.accrual_start == date(2020, 1, 15)
        assert s.accrual_end == date(2030, 1, 15)
        assert s.stub_position is StubPosition.NONE
        assert all(not p.is_stub for p in s)

    def test_periods_tile_the_bond_life_without_gap_or_overlap(self):
        s = build_schedule(_bond(frequency=Frequency.QUARTERLY))
        for prev, nxt in zip(s.periods, s.periods[1:]):
            assert prev.accrual_end == nxt.accrual_start

    def test_period_containing_is_half_open(self):
        s = build_schedule(_bond())
        p = s.period_containing(date(2025, 1, 15))
        assert p is not None and p.accrual_start == date(2025, 1, 15)
        assert s.period_containing(date(2030, 1, 15)) is None  # maturity accrues nothing
        assert s.period_containing(date(2019, 1, 1)) is None

    @pytest.mark.parametrize(
        "freq", [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY]
    )
    def test_regular_icma_accrual_is_exactly_one_over_f(self, freq):
        s = build_schedule(_bond(frequency=freq))
        ts = _bond(frequency=freq)
        for p in s:
            assert accrual_factor(ts, p, p.accrual_start, p.accrual_end) == Fraction(1, int(freq))


class TestStubs:
    def test_short_front_stub_detected_and_decomposed(self):
        ts = _bond(issue_date=date(2020, 3, 15), first_coupon_date=date(2020, 7, 15))
        s = build_schedule(ts)
        assert s.stub_position is StubPosition.SHORT_FRONT
        first = s[0]
        assert first.is_stub
        # Quasi-period anchors on the *following* regular date.
        assert first.quasi_periods == ((date(2020, 1, 15), date(2020, 7, 15)),)
        af = accrual_factor(ts, first, first.accrual_start, first.accrual_end)
        assert af == Fraction(
            (date(2020, 7, 15) - date(2020, 3, 15)).days,
            (date(2020, 7, 15) - date(2020, 1, 15)).days * 2,
        )
        assert af < Fraction(1, 2)

    def test_long_front_stub_spans_two_quasi_periods(self):
        ts = _bond(issue_date=date(2019, 11, 15), first_coupon_date=date(2020, 7, 15))
        s = build_schedule(ts)
        assert s.stub_position is StubPosition.LONG_FRONT
        first = s[0]
        assert len(first.quasi_periods) == 2
        assert first.quasi_periods[0][0] == date(2019, 7, 15)
        assert first.quasi_periods[-1][1] == date(2020, 7, 15)
        af = accrual_factor(ts, first, first.accrual_start, first.accrual_end)
        assert Fraction(1, 2) < af < 1  # a long stub pays more than one period

    def test_back_stub(self):
        ts = _bond(maturity_date=date(2029, 11, 15), penultimate_coupon_date=date(2029, 7, 15))
        s = build_schedule(ts)
        assert s.stub_position is StubPosition.SHORT_BACK
        assert s[-1].is_stub
        assert s[-1].accrual_start == date(2029, 7, 15)
        assert s[-1].accrual_end == date(2029, 11, 15)

    def test_quasi_periods_cover_the_stub_exactly(self):
        for ts in (
            _bond(issue_date=date(2019, 11, 15), first_coupon_date=date(2020, 7, 15)),
            _bond(maturity_date=date(2029, 11, 15), penultimate_coupon_date=date(2029, 7, 15)),
        ):
            for p in build_schedule(ts):
                qs = p.quasi_periods
                assert qs[0][0] <= p.accrual_start
                assert qs[-1][1] >= p.accrual_end
                for a, b in zip(qs, qs[1:]):
                    assert a[1] == b[0]


class TestEndOfMonthRoll:
    def test_eom_roll_tracks_month_end(self):
        ts = _bond(issue_date=date(2020, 8, 31), maturity_date=date(2023, 8, 31), eom_roll=True)
        dates = [p.accrual_end for p in build_schedule(ts)]
        assert date(2021, 2, 28) in dates
        assert date(2024, 2, 29) not in dates
        ts_leap = _bond(
            issue_date=date(2023, 8, 31), maturity_date=date(2025, 8, 31), eom_roll=True
        )
        assert date(2024, 2, 29) in [p.accrual_end for p in build_schedule(ts_leap)]

    def test_without_eom_roll_the_day_number_is_clamped_not_restored(self):
        ts = _bond(issue_date=date(2020, 8, 31), maturity_date=date(2023, 8, 31), eom_roll=False)
        ends = [p.accrual_end for p in build_schedule(ts)]
        assert date(2021, 2, 28) in ends
        # 31-Aug minus 6m clamps to 28-Feb; without the EOM roll it stays 28
        # in a leap year too.
        assert date(2022, 2, 28) in ends

    def test_add_months_clamping(self):
        assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
        assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
        assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)
        assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
        assert add_months(date(2024, 2, 28), 12, eom=True) == date(2025, 2, 28)

    def test_days_in_month_matches_stdlib(self):
        import calendar as _cal

        for y in (1900, 1999, 2000, 2023, 2024, 2100):
            for m in range(1, 13):
                assert days_in_month(y, m) == _cal.monthrange(y, m)[1]


class TestBusinessDayRolling:
    @staticmethod
    def _cal() -> Calendar:
        return Calendar.of("TEST", {date(2024, 3, 29), date(2024, 4, 1)})

    def test_following_and_modified_following(self):
        cal = self._cal()
        # 2024-03-30/31 is a weekend, 03-29 and 04-01 are holidays.
        assert cal.adjust(date(2024, 3, 30), BusinessDayConvention.FOLLOWING) == date(2024, 4, 2)
        # MODIFIED_FOLLOWING must not cross the month boundary.
        assert cal.adjust(date(2024, 3, 30), BusinessDayConvention.MODIFIED_FOLLOWING) == date(
            2024, 3, 28
        )

    def test_preceding(self):
        cal = self._cal()
        assert cal.adjust(date(2024, 3, 30), BusinessDayConvention.PRECEDING) == date(2024, 3, 28)

    def test_none_convention_is_identity(self):
        cal = self._cal()
        assert cal.adjust(date(2024, 3, 30), BusinessDayConvention.NONE) == date(2024, 3, 30)

    def test_null_calendar_has_no_holidays(self):
        assert NullCalendar.is_business_day(date(2024, 3, 30))
        assert NullCalendar.is_business_day(date(2024, 1, 1))

    def test_payment_dates_are_rolled_but_accrual_dates_are_not(self):
        cal = Calendar.of("TEST", {date(2025, 7, 15)})
        ts = _bond(calendar=cal, business_day_convention=BusinessDayConvention.FOLLOWING)
        p = next(p for p in build_schedule(ts) if p.accrual_end == date(2025, 7, 15))
        assert p.accrual_end == date(2025, 7, 15)
        assert p.payment_date == date(2025, 7, 16)

    def test_calendar_without_business_days_is_rejected_loudly(self):
        every_day_closed = Calendar(name="CLOSED", holidays=frozenset(), weekend=tuple(range(7)))
        with pytest.raises(ValueError, match="no business day within 14 days"):
            every_day_closed.adjust(date(2024, 1, 1), BusinessDayConvention.FOLLOWING)


class TestZeroCoupon:
    def test_single_period(self):
        ts = TermSheet(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2030, 1, 15),
            coupon_rate=Decimal(0),
            frequency=Frequency.ZERO,
            day_count=DayCount.ACT_365F,
        )
        s = build_schedule(ts)
        assert len(s) == 1
        assert not s[0].is_stub
        assert s[0].accrual_start == ts.issue_date
        assert s[0].accrual_end == ts.maturity_date
