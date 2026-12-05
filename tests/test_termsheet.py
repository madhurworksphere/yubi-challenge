"""Term-sheet validation: bad instruments must fail at construction.

Every case here is an instrument that *could* be given a number by a lenient
engine.  The number would be wrong, and nothing downstream would know.  So the
contract is that construction raises.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondlab.calendars import Calendar
from bondlab.conventions import DayCount, Frequency
from bondlab.termsheet import TermSheet


def ts(**kw) -> TermSheet:
    base = dict(
        issue_date=date(2020, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_ACT_ICMA,
    )
    base.update(kw)
    return TermSheet(**base)


class TestDateValidation:
    def test_maturity_must_follow_issue(self):
        with pytest.raises(ValueError, match="must be after issue"):
            ts(maturity_date=date(2019, 1, 1))

    def test_zero_length_bond_rejected(self):
        with pytest.raises(ValueError, match="must be after issue"):
            ts(maturity_date=date(2020, 1, 15))

    def test_first_coupon_outside_the_bond_life_rejected(self):
        with pytest.raises(ValueError, match="first_coupon_date"):
            ts(first_coupon_date=date(2019, 7, 15))
        with pytest.raises(ValueError, match="first_coupon_date"):
            ts(first_coupon_date=date(2031, 7, 15))

    def test_penultimate_must_be_strictly_inside(self):
        with pytest.raises(ValueError, match="penultimate_coupon_date"):
            ts(penultimate_coupon_date=date(2030, 1, 15))
        with pytest.raises(ValueError, match="penultimate_coupon_date"):
            ts(penultimate_coupon_date=date(2020, 1, 15))

    def test_crossed_stub_anchors_rejected(self):
        with pytest.raises(ValueError, match="must not follow penultimate"):
            ts(first_coupon_date=date(2029, 7, 15), penultimate_coupon_date=date(2021, 7, 15))


class TestAmountValidation:
    def test_negative_coupon_rejected(self):
        with pytest.raises(ValueError, match="negative coupon rates"):
            ts(coupon_rate=Decimal("-0.01"))

    @pytest.mark.parametrize("field", ["face", "redemption"])
    def test_non_positive_amounts_rejected(self, field):
        with pytest.raises(ValueError, match=f"{field} must be strictly positive"):
            ts(**{field: Decimal("0")})

    def test_negative_ex_dividend_days_rejected(self):
        with pytest.raises(ValueError, match="ex_dividend_days"):
            ts(ex_dividend_days=-1)

    def test_negative_settlement_lag_rejected(self):
        with pytest.raises(ValueError, match="settlement_lag"):
            ts(settlement_lag=-1)


class TestZeroCouponValidation:
    def test_zero_frequency_with_a_coupon_rejected(self):
        with pytest.raises(ValueError, match="zero-frequency bond must have a zero coupon"):
            ts(frequency=Frequency.ZERO, day_count=DayCount.ACT_365F)

    def test_zero_coupon_cannot_have_stubs(self):
        with pytest.raises(ValueError, match="cannot carry stub anchors"):
            ts(
                frequency=Frequency.ZERO,
                coupon_rate=Decimal(0),
                day_count=DayCount.ACT_365F,
                first_coupon_date=date(2022, 1, 15),
            )

    def test_icma_on_a_zero_coupon_is_rejected_with_a_remedy(self):
        with pytest.raises(ValueError, match="use ACT/ACT ISDA or ACT/365F"):
            ts(frequency=Frequency.ZERO, coupon_rate=Decimal(0))


class TestDerivedProperties:
    def test_scale_converts_price_to_cash(self):
        assert ts(face=Decimal("1000")).scale == Decimal(10)
        assert ts(face=Decimal("100")).scale == Decimal(1)

    def test_is_zero_coupon(self):
        assert ts(coupon_rate=Decimal(0)).is_zero_coupon
        assert not ts().is_zero_coupon

    def test_settlement_lag_uses_business_days_when_a_calendar_is_present(self):
        cal = Calendar.of("T", {date(2025, 12, 9)})
        bond = ts(calendar=cal, settlement_lag=1)
        # 2025-12-08 is a Monday; T+1 skips the 9th holiday to the 10th.
        assert bond.settlement_from_trade(date(2025, 12, 8)) == date(2025, 12, 10)

    def test_zero_lag_settles_same_day(self):
        assert ts(settlement_lag=0).settlement_from_trade(date(2025, 12, 8)) == date(2025, 12, 8)


class TestImmutabilityAndIdentity:
    def test_frozen(self):
        bond = ts()
        with pytest.raises(Exception):
            bond.coupon_rate = Decimal("0.07")  # type: ignore[misc]

    def test_hashable_so_schedules_can_be_memoised(self):
        assert isinstance(hash(ts()), int)
        assert len({ts(), ts()}) == 1

    def test_identifier_does_not_affect_equality(self):
        """Two economically identical bonds must share a schedule cache entry."""
        assert ts(identifier="A") == ts(identifier="B")
