# bondlab — High-Precision Bond Pricing Engine

**Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine**

A deterministic, high-throughput fixed-income pricing engine. It handles market
data, term-sheet conventions, day-count fractions, cash-flow schedules, and
price elasticity of demand — and proves its own correctness against an
arbitrary-precision oracle rather than asserting it.

---

## One-command execution

Everything below builds and runs end-to-end in well under three minutes.

```bash
make docker-run      # build the pinned container and run the full pipeline
```

Equivalently, without Docker:

```bash
make                 # = make test && make run
```

Or with nothing but a Python 3.12+ interpreter and NumPy — no install, no
`PYTHONPATH`:

```bash
python -m pytest tests -q         # 230 tests
python run.py --size 5000         # full pipeline + benchmark
```

(`python -m bondlab` is the same entry point once the package is installed,
which `make`, the container and CI all do.)

Other entry points:

| Command | What it does |
|---|---|
| `make test` | Unit, edge-case, property-based and invariant suites |
| `make run` | Universe → pricing → invariants → curve → elasticity → benchmark |
| `make bench` | 50,000-bond throughput run |
| `make docker-test` | The suite inside the production container |
| `python run.py --universe data/sample_universe.csv` | Price the committed 250-bond sample universe |
| `python run.py --help` | All flags (`--size`, `--seed`, `--settlement`, `--json`, …) |

The run prints a seven-section report and, with `--json`, writes a
machine-readable one for benchmarking.

---

## What the pipeline actually does

```
 term sheets ──► schedule ──► cash flows ──► pricing grid ──► kernels ──► report
 (validated)    (stubs,       (exact        (amounts +        │
                 EOM roll,     Fractions     exponents)       ├─ scalar float64
                 calendars)    per 100)                       ├─ Decimal oracle (60 digits)
                                                              └─ NumPy batch (CSR layout)
```

1. **`TermSheet`** validates the instrument eagerly. Anything that cannot be
   priced *correctly* fails at construction — no silent convention defaults.
2. **`schedule`** generates accrual periods, classifies stubs, and decomposes
   irregular periods into ICMA **quasi-coupon periods** (Rule 251).
3. **`cashflows`** materialises amounts as exact `Fraction`s per 100 face,
   including ex-dividend sign flips.
4. **`pricing`** reduces every bond to *(amounts, discount exponents)* and
   computes price, `dP/dy` and `d²P/dy²` in closed form.
5. **Three kernels consume the identical grid**: a float64 scalar path, a
   60-digit `Decimal` oracle, and a vectorised NumPy batch path.
6. **`curve`**, **`risk`** and **`elasticity`** build on top: bootstrap,
   Z-spread, key-rate durations, and demand-curve issuance analysis.

---

## Why the design is shaped this way

**Exact rationals at the boundary, floats in the hot loop.** Day-count
fractions are `Fraction`, not `float`. `3/365` has no binary representation,
so rounding it early makes a float/Decimal comparison meaningless. Because
both kernels consume the *same exact rational*, cross-path parity to 1e-10 is
a real proof rather than a coincidence.

**An oracle, not a golden file.** `bondlab.exact` reimplements pricing in
`Decimal` at 60 significant digits, with a pure-bisection yield solver that
shares no code with the fast Newton solver. Two independent implementations
agreeing on thousands of randomly generated term sheets is a far stronger
claim than a hand-checked corpus.

**Ragged CSR layout for the batch path.** A universe is flattened into one
contiguous `amounts` array, one `exponents` array, and an `owner` map. Pricing
is then three NumPy kernels — a power, a multiply, and a segmented sum via
`bincount` — with no Python loop over bonds. Schedule construction happens
once per settlement and is reused across every yield scenario.

**`exp(-n·log b)` instead of `b**-n`.** `numpy.power` computes a logarithm per
*element*; factoring it out gives one log per *bond* and roughly doubles
kernel throughput on a universe averaging 30 cash flows per bond.

**Safeguarded Newton with a guaranteed finisher.** `P(y)` is strictly
decreasing, so a bracket always exists. A Newton step is accepted only if it
lands inside the bracket; otherwise the step bisects. The batch solver then
verifies its own output — any bond whose yield does not reprice to the target
raises, because a silently wrong yield is the worst failure this engine can
have.

**Log-linear discount interpolation.** Equivalent to piecewise-constant
forwards: arbitrage-free, local, and free of the oscillating forwards that
linear-in-zero-rate interpolation produces.

---

## Guaranteed invariants

| # | Invariant | Enforced at |
|---|---|---|
| I1 | float64 kernel == 60-digit Decimal oracle, < 1e-10 per 100 face | `test_invariants.py::TestNumericalParity` |
| I2 | vectorised kernel == scalar kernel, < 1e-10 | `TestNumericalParity::test_i2_*` |
| I3 | `solve(price(y)) == y`, < 1e-10 | `TestRoundTrip` |
| I4 | `P(y)` strictly decreasing | `TestShape::test_i4_*` |
| I5 | `P(y)` strictly convex; analytic convexity > 0 | `TestShape::test_i5_*` |
| I6 | analytic `dP/dy`, `d²P/dy²` match a finite difference | `TestDerivatives` |
| I7 | accrual splits conserve the coupon **exactly** (rational equality) | `TestConservationAndIdentities` |
| I8 | pull to par as settlement → maturity | `test_i8_pull_to_par` |
| I9 | `clean == dirty − accrued` exactly | `test_i9_*` |
| I10 | identical inputs → bit-identical outputs | `test_i10_determinism` |
| — | curve reprices its own par inputs to 100, < 1e-9 | `test_curve.py` |
| — | key-rate durations sum to modified duration | `test_i6_key_rate_durations_*` |

Invariants are checked against **randomly generated** term sheets (Hypothesis
plus seeded universe generators), not a fixed corpus, so a regression cannot
hide in a convention combination nobody wrote an example for. Seeds used in
the demo differ from those used in the suite.

### Edge cases explicitly covered

Stub periods (short/long, front/back) with ICMA quasi-period decomposition ·
end-of-month roll across leap years · ex-dividend windows with negative
accrued · settlement exactly on a coupon date · one day before maturity ·
zero-coupon bonds · negative yields · deep-discount 100-year bonds ·
30-year monthly schedules (350+ cash flows, where `0.02**-360` overflows
float64) · simple-interest final period · redemption above par · business-day
rolling at month boundaries · **30/360 is deliberately non-additive**, and a
test pins that so no future "optimisation" chains sub-intervals.

---

## Benchmarks

Default `make run`: 5,000 bonds, ~150k cash flows, NumPy 2.5.2,
single-threaded, 3 warm-up iterations then best-of-9.

* **Linux CI** — GitHub `ubuntu-24.04`, CPython 3.12.11, inside the pinned
  container. This is the reference environment; reproduce it from the
  `ci` workflow or `make docker-run`.
* **Win 11** — Intel i7 13th-gen laptop, CPython 3.14.7, via `make run`.

| Kernel | Linux CI | Win 11 |
|---|---:|---:|
| batch dirty price | 2,112,767 | 539,584 |
| batch full risk (P, dP, d²P, duration, convexity) | 694,092 | 155,390 |
| batch yield solve (price → yield) | 80,275 | 9,493 |
| scenario grid (9 parallel shifts) | 2,102,988 | 521,978 |
| scalar reference path | 22,987 | 3,860 |

(bonds/sec) — **92× / 140× batch-vs-scalar speedup · 67.9 / 16.1 M cash
flows/sec.**

The ~4× platform gap is not noise: the kernel is dominated by `np.exp`, and
the manylinux NumPy build dispatches it to much wider SIMD than the Windows
one. Worth knowing before quoting a single headline number — an earlier
revision of this README quoted 12.5 M flows/sec, measured on a laptop with a
background install running and no warm-up pass. `_timeit` now warms up before
timing, which collapsed a 4–5× run-to-run spread on the laptop.

Accuracy on the same run:

| Check | Max error |
|---|---|
| yield round-trip `|y − solve(P(y))|` | 3.7e-14 |
| oracle parity (200 bonds) | 1.2e-12 |
| batch vs scalar | 2.8e-14 |
| par bootstrap reprice | 1.4e-14 |
| analytic vs finite-difference duration | 2.2e-07 |

One-off grid construction costs ~2.3 ms/bond (exact `Fraction` arithmetic);
it is amortised across every subsequent scenario.

---

## Repository layout

```
.
├── README.md                 architectural execution flow and run commands
├── SUBMISSION.md             technical write-up (challenge template)
├── Dockerfile                digest-pinned, multi-stage, non-root
├── docker-entrypoint.sh
├── Makefile                  one-command execution routine
├── run.py                    zero-setup entry point (no install needed)
├── pyproject.toml            package + pytest + ruff config
├── requirements.lock         fully pinned transitive closure
├── data/sample_universe.csv  committed 250-bond sample universe
├── .github/workflows/ci.yml  lint, tests, container build, e2e run
├── src/bondlab/
│   ├── conventions.py        day-count / frequency / BDC / yield enums
│   ├── daycount.py           exact year fractions (ISDA 2006, ICMA 251)
│   ├── calendars.py          holiday calendars, rolling, month arithmetic
│   ├── termsheet.py          validated immutable instrument
│   ├── schedule.py           schedules, stubs, ICMA quasi-periods
│   ├── cashflows.py          cash flows, accrued interest, ex-dividend
│   ├── pricing.py            price↔yield, analytic derivatives, solver
│   ├── risk.py               duration, convexity, DV01, key-rate, elasticity
│   ├── curve.py              zero curve, bootstrap, Z-spread
│   ├── exact.py              60-digit Decimal reference oracle
│   ├── engine.py             vectorised batch pricer (CSR layout)
│   ├── elasticity.py         demand calibration, issuance analysis
│   ├── universe.py           seeded generation + CSV ingestion
│   └── cli.py                demo, invariant checks, benchmark harness
└── tests/                    230 tests across 8 modules
```

## Submission commit

The frozen submission commit is tagged `submission`:

```bash
git rev-parse submission^{commit}
```

It is an annotated tag, so a bare `git rev-parse submission` returns the tag
object rather than the commit — use the `^{commit}` form above. `SUBMISSION.md`
references the tag instead of printing a literal SHA, because a file cannot
contain the hash of the commit that introduces it.

## Reproducibility

* Base image pinned **by digest**
  (`python:3.12.11-slim-bookworm@sha256:519591d6…`).
* `requirements.lock` pins the full transitive closure and is installed with
  `--no-deps`, so pip resolves nothing at build time.
* Multi-stage build; the runtime image carries no build toolchain.
* Runs as UID 10001, non-root.
* `OMP/OPENBLAS/MKL_NUM_THREADS=1` so numbers are identical across machines.

## Library use

```python
from datetime import date
from decimal import Decimal
import bondlab as bl

ts = bl.TermSheet(
    issue_date=date(2020, 1, 15),
    maturity_date=date(2030, 1, 15),
    coupon_rate=Decimal("0.0725"),
    frequency=bl.Frequency.SEMI_ANNUAL,
    day_count=bl.DayCount.ACT_ACT_ICMA,
)

clean, dirty, accrued = bl.price_from_yield(ts, date(2025, 12, 8), 0.0637)
profile = bl.risk_profile(ts, date(2025, 12, 8), clean=clean)
print(profile.modified_duration, profile.dv01, profile.convexity)

pricer = bl.BatchPricer(bl.random_universe(10_000), date(2025, 12, 8))
yields = pricer.solve_yields(pricer.clean(0.05))
```

## License

MIT.
