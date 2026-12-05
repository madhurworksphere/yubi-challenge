"""The Decimal oracle, and an end-to-end run of the CLI pipeline."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, getcontext

import pytest

from bondlab.conventions import DayCount, Frequency
from bondlab.exact import (
    REFERENCE_PRECISION,
    exact_clean_price,
    exact_dirty_price,
    exact_yield_from_price,
    high_precision,
)
from bondlab.pricing import clean_price, dirty_price
from bondlab.termsheet import TermSheet

SETTLE = date(2025, 12, 8)


def bond(**kw) -> TermSheet:
    base = dict(
        issue_date=date(2020, 1, 15),
        maturity_date=date(2035, 1, 15),
        coupon_rate=Decimal("0.0725"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_ACT_ICMA,
        identifier="ORACLE",
    )
    base.update(kw)
    return TermSheet(**base)


class TestOracle:
    def test_precision_is_actually_used(self):
        """More digits must change the answer, or the oracle is not an oracle."""
        lo = exact_dirty_price(bond(), SETTLE, Decimal("0.0637"), prec=12)
        hi = exact_dirty_price(bond(), SETTLE, Decimal("0.0637"), prec=60)
        assert lo != hi
        assert abs(lo - hi) < Decimal("1e-9")
        assert len(hi.as_tuple().digits) > 30

    def test_agrees_with_the_float_kernel(self):
        for y in ("0.0001", "0.02", "0.0725", "0.19"):
            ref = exact_dirty_price(bond(), SETTLE, Decimal(y))
            fast = dirty_price(bond(), SETTLE, float(y))
            assert abs(float(ref) - fast) < 1e-10

    def test_clean_price_agrees(self):
        ref = exact_clean_price(bond(), SETTLE, Decimal("0.0637"))
        assert abs(float(ref) - clean_price(bond(), SETTLE, 0.0637)) < 1e-10

    def test_on_a_coupon_date_a_par_bond_is_exactly_par(self):
        ts = bond(coupon_rate=Decimal("0.08"))
        px = exact_clean_price(ts, date(2026, 1, 15), Decimal("0.08"))
        assert abs(px - Decimal(100)) < Decimal("1e-45")

    def test_reference_solver_is_independent_of_the_fast_one(self):
        ts = bond()
        px = Decimal(repr(clean_price(ts, SETTLE, 0.0588)))
        y = exact_yield_from_price(ts, SETTLE, px)
        assert abs(float(y) - 0.0588) < 1e-10

    def test_reference_solver_rejects_an_unreachable_price(self):
        with pytest.raises(ValueError, match="above the attainable maximum"):
            exact_yield_from_price(bond(), SETTLE, Decimal("1e200"))

    def test_non_positive_discount_base_is_refused(self):
        with pytest.raises(ValueError, match="non-positive discount base"):
            exact_dirty_price(bond(), SETTLE, Decimal("-3"))

    def test_high_precision_context_manager_restores_state(self):
        before = getcontext().prec
        with high_precision(REFERENCE_PRECISION):
            assert getcontext().prec == REFERENCE_PRECISION
        assert getcontext().prec == before


class TestCliPipeline:
    def test_end_to_end_run_produces_a_valid_report(self, tmp_path, capsys):
        from bondlab.cli import run

        report = run(
            size=150,
            settlement=SETTLE,
            seed=31415,
            oracle_sample=25,
            bench_repeats=2,
            emit_json=tmp_path / "report.json",
            write_csv=tmp_path / "universe.csv",
        )

        assert report["universe"]["bonds"] == 150
        assert report["universe"]["cashflows"] > 150
        assert report["round_trip"]["max_yield_error"] < 1e-10
        assert report["oracle_parity"]["max_abs_error"] < 1e-10
        assert report["oracle_parity"]["max_batch_vs_scalar"] < 1e-10
        assert report["curve"]["max_par_reprice_error"] < 1e-9
        assert report["elasticity"]["price_elasticity_of_demand"] < 0
        assert report["benchmark"]["speedup_batch_vs_scalar"] > 1.0

        assert (tmp_path / "report.json").exists()
        assert (tmp_path / "universe.csv").exists()

        out = capsys.readouterr().out
        assert "all invariants held" in out

    def test_argparse_entry_point(self, tmp_path):
        from bondlab.cli import main

        rc = main(
            [
                "--size",
                "60",
                "--seed",
                "11",
                "--oracle-sample",
                "10",
                "--bench-repeats",
                "1",
                "--json",
                str(tmp_path / "r.json"),
            ]
        )
        assert rc == 0
        assert (tmp_path / "r.json").exists()
