"""End-to-end demonstration and benchmark harness.

``python -m bondlab`` runs the whole pipeline on generated out-of-sample data:
universe construction, batch pricing, yield inversion, oracle parity, curve
bootstrap, Z-spread, issuance elasticity, and a throughput benchmark.  It
prints a human-readable report and, with ``--json``, a machine-readable one.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from .calendars import add_months
from .conventions import DayCount, Frequency
from .curve import bootstrap_from_par, key_rate_curve_durations, price_from_curve, z_spread
from .elasticity import analyse_issuance, calibrate_logistic_demand
from .engine import BatchPricer
from .exact import exact_dirty_price
from .pricing import dirty_price
from .risk import key_rate_durations, risk_profile
from .termsheet import TermSheet
from .universe import load_universe_csv, random_universe, write_universe_csv

_RULE = "-" * 78


def _h(title: str) -> None:
    print(f"\n{_RULE}\n{title}\n{_RULE}")


def _timeit(fn, repeats: int, *, warmup: int = 3) -> float:
    """Best-of-``repeats`` wall time in seconds (minimum, not mean).

    The minimum is the right estimator for a deterministic kernel: slower runs
    are contaminated by scheduler noise, never by the kernel being faster.

    ``warmup`` calls run untimed first. Without them the first timed call pays
    for cold caches and, on a laptop, for a CPU still at its idle clock - which
    was measured here producing a 4-5x spread between otherwise identical runs.
    A benchmark that noisy is worse than no benchmark, because it invites you
    to believe whichever number you liked best.
    """
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return min(samples)


def run(
    size: int,
    settlement: date,
    seed: int,
    oracle_sample: int,
    bench_repeats: int,
    emit_json: Path | None,
    write_csv: Path | None,
    universe_csv: Path | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "parameters": {
            "universe_size": size,
            "universe_csv": str(universe_csv) if universe_csv else None,
            "settlement": settlement.isoformat(),
            "seed": seed,
            "oracle_sample": oracle_sample,
        },
    }

    # ------------------------------------------------------------------ #
    _h("1. UNIVERSE")
    t0 = time.perf_counter()
    if universe_csv is not None:
        universe = load_universe_csv(universe_csv)
        source = f"CSV {universe_csv}"
    else:
        universe = random_universe(size, seed=seed, reference=settlement)
        source = f"generated (seed {seed})"
    gen_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pricer = BatchPricer(universe, settlement)
    build_s = time.perf_counter() - t0

    freq_mix: dict[str, int] = {}
    dc_mix: dict[str, int] = {}
    stubs = 0
    for b in universe:
        freq_mix[b.frequency.name] = freq_mix.get(b.frequency.name, 0) + 1
        dc_mix[b.day_count.value] = dc_mix.get(b.day_count.value, 0) + 1
    from .schedule import build_schedule

    for b in universe:
        if any(p.is_stub for p in build_schedule(b)):
            stubs += 1

    print(f"source                : {source}")
    print(f"bonds                 : {len(universe):,}")
    print(f"cash flows            : {pricer.n_cashflows:,}")
    print(f"bonds with stub period: {stubs:,}")
    print(f"frequency mix         : {freq_mix}")
    print(f"day-count mix         : {dc_mix}")
    print(f"generation            : {gen_s:.3f}s")
    print(f"grid build (one-off)  : {build_s:.3f}s  ({build_s / len(universe) * 1e6:,.0f} us/bond)")
    report["universe"] = {
        "source": source,
        "bonds": len(universe),
        "cashflows": pricer.n_cashflows,
        "stub_bonds": stubs,
        "frequency_mix": freq_mix,
        "day_count_mix": dc_mix,
        "generation_seconds": gen_s,
        "grid_build_seconds": build_s,
    }

    if write_csv is not None:
        write_universe_csv(universe, write_csv)
        print(f"universe written      : {write_csv}")

    # ------------------------------------------------------------------ #
    _h("2. BATCH PRICING AND YIELD INVERSION")
    rng = np.random.default_rng(seed)
    ytms = rng.uniform(0.001, 0.14, size=len(universe))

    clean = pricer.clean(ytms)
    recovered = pricer.solve_yields(clean)
    rt_err = float(np.max(np.abs(recovered - ytms)))
    px_err = float(np.max(np.abs(pricer.clean(recovered) - clean)))

    print(f"clean price range     : [{clean.min():.6f}, {clean.max():.6f}] per 100 face")
    print(f"max |y - solve(P(y))| : {rt_err:.3e}   (invariant: < 1e-10)")
    print(f"max price residual    : {px_err:.3e}")
    report["round_trip"] = {"max_yield_error": rt_err, "max_price_residual": px_err}
    assert rt_err < 1e-10, "yield round-trip invariant violated"

    # ------------------------------------------------------------------ #
    _h("3. ORACLE PARITY  (float64 kernel vs 60-digit Decimal reference)")
    idx = rng.choice(len(universe), size=min(oracle_sample, len(universe)), replace=False)
    diffs: list[float] = []
    t0 = time.perf_counter()
    for i in idx:
        ts = universe[int(i)]
        y = float(ytms[int(i)])
        fast = dirty_price(ts, settlement, y)
        ref = float(exact_dirty_price(ts, settlement, Decimal(repr(y))))
        diffs.append(abs(fast - ref))
    oracle_s = time.perf_counter() - t0

    batch = pricer.dirty(ytms)
    batch_scalar = max(
        abs(batch[int(i)] - dirty_price(universe[int(i)], settlement, float(ytms[int(i)])))
        for i in idx
    )

    print(f"sampled bonds         : {len(diffs):,}")
    print(f"max |float - decimal| : {max(diffs):.3e} per 100 face   (invariant: < 1e-10)")
    print(f"median                : {statistics.median(diffs):.3e}")
    print(f"max |batch - scalar|  : {batch_scalar:.3e}            (invariant: < 1e-10)")
    print(f"reference time        : {oracle_s:.3f}s for {len(diffs)} bonds")
    report["oracle_parity"] = {
        "sampled": len(diffs),
        "max_abs_error": max(diffs),
        "median_abs_error": statistics.median(diffs),
        "max_batch_vs_scalar": float(batch_scalar),
        "reference_seconds": oracle_s,
    }
    assert max(diffs) < 1e-10, "oracle parity invariant violated"
    assert batch_scalar < 1e-10, "batch/scalar parity invariant violated"

    # ------------------------------------------------------------------ #
    _h("4. ANALYTIC RISK vs FINITE DIFFERENCE")
    sample = [int(i) for i in idx[:200]]
    dur_err = conv_err = 0.0
    for i in sample:
        ts, y = universe[i], float(ytms[i])
        prof = risk_profile(ts, settlement, ytm=y)
        h = 1e-5
        up = dirty_price(ts, settlement, y + h)
        dn = dirty_price(ts, settlement, y - h)
        mid = prof.dirty_price
        fd_mod = -(up - dn) / (2 * h) / mid
        fd_conv = (up - 2 * mid + dn) / (h * h) / mid
        dur_err = max(dur_err, abs(fd_mod - prof.modified_duration))
        conv_err = max(conv_err, abs(fd_conv - prof.convexity) / max(1.0, abs(prof.convexity)))

    print(f"max |ModDur_analytic - ModDur_fd| : {dur_err:.3e} years")
    print(f"max relative convexity error      : {conv_err:.3e}")
    report["risk_validation"] = {"max_duration_error": dur_err, "max_rel_convexity_error": conv_err}

    # ------------------------------------------------------------------ #
    _h("5. CURVE BOOTSTRAP, Z-SPREAD AND KEY-RATE RISK")
    par = [
        (add_months(settlement, 12), 0.0625, 2),
        (add_months(settlement, 24), 0.0665, 2),
        (add_months(settlement, 60), 0.0702, 2),
        (add_months(settlement, 120), 0.0724, 2),
        (add_months(settlement, 360), 0.0731, 2),
    ]
    curve = bootstrap_from_par(settlement, par)
    repriced = []
    for maturity, rate, freq in par:
        ts = TermSheet(
            issue_date=settlement,
            maturity_date=maturity,
            coupon_rate=Decimal(repr(rate)),
            frequency=Frequency(freq),
            day_count=DayCount.ACT_365F,
            settlement_lag=0,
            identifier=f"PAR-{maturity.isoformat()}",
        )
        repriced.append(price_from_curve(ts, settlement, curve)[1])
    par_err = max(abs(p - 100.0) for p in repriced)

    bench = TermSheet(
        issue_date=add_months(settlement, -13),
        maturity_date=add_months(settlement, 120),
        coupon_rate=Decimal("0.0775"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_ACT_ICMA,
        identifier="BENCH-10Y",
    )
    bench_clean = price_from_curve(bench, settlement, curve)[0] - 1.25
    zs = z_spread(bench, settlement, curve, bench_clean)
    krd_curve = key_rate_curve_durations(bench, settlement, curve)
    prof = risk_profile(bench, settlement, clean=bench_clean)
    krd_flat = key_rate_durations(bench, settlement, prof.ytm)

    print(
        "pillar zero rates     : "
        + ", ".join(f"{t:5.2f}y {z * 100:6.4f}%" for t, z in zip(curve.times, curve.zeros))
    )
    print(f"max par reprice error : {par_err:.3e} per 100 face  (invariant: < 1e-9)")
    print(f"BENCH-10Y clean       : {bench_clean:.6f}   ytm {prof.ytm * 100:.4f}%")
    print(f"Z-spread              : {zs * 1e4:.2f} bp")
    print(f"modified duration     : {prof.modified_duration:.6f}   DV01 {prof.dv01:.6f}")
    print(
        "curve KRD             : " + ", ".join(f"{t:5.2f}y {d:7.4f}" for t, d in krd_curve.items())
    )
    print(
        f"sum(curve KRD)        : {sum(krd_curve.values()):.6f}  vs ModDur {prof.modified_duration:.6f}"
    )
    print(f"sum(flat KRD)         : {sum(krd_flat.values()):.6f}")
    report["curve"] = {
        "pillars": list(curve.times),
        "zeros": list(curve.zeros),
        "max_par_reprice_error": par_err,
        "bench_clean": bench_clean,
        "bench_ytm": prof.ytm,
        "z_spread_bp": zs * 1e4,
        "modified_duration": prof.modified_duration,
        "krd_sum": sum(krd_curve.values()),
    }
    assert par_err < 1e-9, "par bootstrap invariant violated"

    # ------------------------------------------------------------------ #
    _h("6. PRICE ELASTICITY OF DEMAND  (primary issuance)")
    # Synthetic order book: cumulative demand observed at five yield levels.
    book = [(0.0700, 120.0), (0.0715, 310.0), (0.0730, 640.0), (0.0745, 900.0), (0.0760, 1040.0)]
    demand = calibrate_logistic_demand(book, q_max=1200.0)
    analysis = analyse_issuance(bench, settlement, demand, target_size=750.0, fair_yield=0.0725)

    print(
        f"calibration           : y_mid {demand.y_mid * 100:.4f}%  beta {demand.beta * 1e4:.2f}bp  R2 {demand.r_squared:.6f}"
    )
    print(f"target size           : {analysis.target_size:,.0f} mm")
    print(
        f"clearing yield        : {analysis.clearing_yield * 100:.4f}%  ({analysis.concession_bp_vs_fair:+.2f} bp vs fair)"
    )
    print(
        f"clean price           : {analysis.clean_price:.6f}   concession {analysis.price_concession:+.6f} per 100"
    )
    print(
        f"price elast. of demand: {analysis.price_elasticity_of_demand:.4f}  (1% price cut -> {-analysis.price_elasticity_of_demand:.2f}% more demand)"
    )
    print(f"yield elast. of price : {analysis.yield_elasticity_of_price:.4f}")
    print(f"proceeds at target    : {analysis.proceeds:,.3f} mm")
    print(
        f"proceeds-maximising   : size {analysis.proceeds_maximising_size:,.1f} mm at {analysis.proceeds_maximising_yield * 100:.4f}%  -> {analysis.max_proceeds:,.3f} mm"
    )
    report["elasticity"] = asdict(analysis) | {
        "demand_y_mid": demand.y_mid,
        "demand_beta": demand.beta,
        "demand_r_squared": demand.r_squared,
    }

    # ------------------------------------------------------------------ #
    _h("7. THROUGHPUT BENCHMARK")
    y_bench = np.full(len(universe), 0.055)
    t_batch = _timeit(lambda: pricer.dirty(y_bench), bench_repeats)
    t_risk = _timeit(lambda: pricer.risk(y_bench), bench_repeats)
    t_solve = _timeit(lambda: pricer.solve_yields(clean), max(1, bench_repeats // 3))

    scalar_n = min(2000, len(universe))
    t_scalar = _timeit(
        lambda: [dirty_price(universe[i], settlement, 0.055) for i in range(scalar_n)], 3
    )

    shifts = [-0.02, -0.01, -0.005, -0.001, 0.0, 0.001, 0.005, 0.01, 0.02]
    t_scen = _timeit(lambda: pricer.scenario_matrix(shifts, ytms), max(1, bench_repeats // 3))

    rows = [
        ("batch dirty price", len(universe) / t_batch, t_batch),
        ("batch full risk (P, dP, d2P, dur, cvx)", len(universe) / t_risk, t_risk),
        ("batch yield solve (price -> yield)", len(universe) / t_solve, t_solve),
        (f"scenario grid ({len(shifts)} shifts)", len(universe) * len(shifts) / t_scen, t_scen),
        ("scalar reference path", scalar_n / t_scalar, t_scalar),
    ]
    print(f"{'kernel':<42}{'bonds/sec':>16}{'wall (s)':>12}")
    for name, rate, wall in rows:
        print(f"{name:<42}{rate:>16,.0f}{wall:>12.4f}")
    print(f"\nspeedup batch vs scalar : {(len(universe) / t_batch) / (scalar_n / t_scalar):,.1f}x")
    print(f"cash flows per second   : {pricer.n_cashflows / t_batch / 1e6:,.2f} M/s")
    report["benchmark"] = {
        name: {"bonds_per_second": rate, "wall_seconds": wall} for name, rate, wall in rows
    }
    report["benchmark"]["speedup_batch_vs_scalar"] = (len(universe) / t_batch) / (
        scalar_n / t_scalar
    )
    report["benchmark"]["cashflows_per_second"] = pricer.n_cashflows / t_batch

    # ------------------------------------------------------------------ #
    _h("SUMMARY")
    print("all invariants held:")
    print(f"  yield round-trip      max err {rt_err:.3e}  < 1e-10")
    print(f"  oracle parity         max err {max(diffs):.3e}  < 1e-10")
    print(f"  batch vs scalar       max err {batch_scalar:.3e}  < 1e-10")
    print(f"  par bootstrap         max err {par_err:.3e}  < 1e-09")
    print(f"  analytic vs fd duration        {dur_err:.3e}")

    if emit_json is not None:
        emit_json.parent.mkdir(parents=True, exist_ok=True)
        emit_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"\nJSON report written to {emit_json}")

    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="bondlab",
        description="Deterministic high-throughput bond pricing engine - demo and benchmark",
    )
    ap.add_argument("--size", type=int, default=5000, help="universe size (default: 5000)")
    ap.add_argument("--seed", type=int, default=20251207, help="RNG seed (default: 20251207)")
    ap.add_argument(
        "--settlement",
        type=date.fromisoformat,
        default=date(2025, 12, 8),
        help="settlement date, ISO format (default: 2025-12-08)",
    )
    ap.add_argument(
        "--oracle-sample",
        type=int,
        default=300,
        help="bonds checked against the Decimal oracle (default: 300)",
    )
    ap.add_argument("--bench-repeats", type=int, default=7, help="benchmark repeats (default: 7)")
    ap.add_argument("--json", type=Path, default=None, help="write a JSON report to this path")
    ap.add_argument("--write-csv", type=Path, default=None, help="dump the universe to CSV")
    ap.add_argument(
        "--universe",
        type=Path,
        default=None,
        help="price this CSV term-sheet file instead of generating a universe",
    )
    args = ap.parse_args(argv)

    run(
        size=args.size,
        settlement=args.settlement,
        seed=args.seed,
        oracle_sample=args.oracle_sample,
        bench_repeats=args.bench_repeats,
        emit_json=args.json,
        write_csv=args.write_csv,
        universe_csv=args.universe,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
