# Submission Header: Problem 1 — High-Precision Bond Pricing Engine

**Candidate Name:** Madhur Yadav
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCT0067
**GitHub Repository Link:** https://github.com/madhurworksphere/yubi-challenge
**Target Commit Hash:** the commit tagged `submission` on `main` — resolve
with `git rev-parse submission^{commit}`. A literal SHA is not printed here
because a file cannot contain the hash of the commit that introduces it; the
tag is the only self-consistent reference. The resolved SHA is in the
submission email.

---

## 1. Problem Definition

Price fixed income deterministically and at scale. The hard part is not
discounting; it is that the inputs are a cross-product of conventions —
day-count, frequency, stubs, EOM roll, business-day adjustment, ex-dividend,
redemption — and any one silently defaulting yields a plausible number wrong
by basis points. It must also invert price to yield, expose risk and price
demand.

## 2. Solution Approach

1. An instrument is a **validated immutable `TermSheet`**; illegal
   combinations raise at construction, never downstream.
2. Generate the **schedule**, classifying stubs and decomposing irregular
   periods into ICMA quasi-coupon periods.
3. Materialise cash flows as **exact `Fraction`s** per 100 face, reducing
   each bond to *(amounts, discount exponents)* — one **pricing grid**.
4. Feed that grid to three kernels — float64 scalar, 60-digit `Decimal`
   oracle, vectorised NumPy batch — then layer curve bootstrap, Z-spread and
   elasticity on top.

**Trade-offs.** Exactness is paid once at grid build (~2.3 ms/bond), not per
price. Correctness comes from two independent implementations agreeing, not
golden files, which only encode bugs you already knew about. ACT/ACT ICMA
without period context raises rather than falling back.

## 3. User Interface

A CLI (`python run.py`, `make run`) runs the pipeline end-to-end on
out-of-sample data, printing a seven-section report — universe, round-trip
inversion, oracle parity, risk validation, curve, elasticity and throughput —
plus JSON. `--universe` prices a CSV feed.

## 4. System Architecture

Day-count fractions return `Fraction`, not `float`: `3/365` has no binary
representation, so rounding early would make the float/Decimal comparison
meaningless. Both kernels consume the *same* rational, turning parity into
proof.
The batch engine flattens the universe into a **ragged CSR layout** — one
contiguous `amounts` array, one `exponents` array, an `owner` map. Pricing is
three NumPy kernels (power, multiply, segmented sum via `bincount`), with no
Python loop over bonds. Discounting uses `exp(−n·log b)` not `b**−n`, moving
the log from per-cash-flow to per-bond and roughly doubling throughput.

Inversion is **safeguarded Newton**: analytic derivative, step taken only
inside the bracket, bisection otherwise. Curves interpolate log-linearly in
the discount factor (piecewise-constant forwards): local, arbitrage-free.
Demand is a logistic book curve; its logit transform linearises, so
calibration is closed-form OLS.

## 5. Invariants, Concurrency & Edge Conditions

Ten invariants hold over randomly generated term sheets (Hypothesis plus
seeded universes), not a fixed corpus: oracle parity < 1e-10; batch ==
scalar; round-trip < 1e-10; monotonicity; convexity; analytic == finite
difference; **exact rational** conservation of accruals; pull to par;
`clean == dirty − accrued`; determinism. Key-rate durations sum to modified
duration. The batch solver verifies its own output rather than return a
silently wrong yield.

The engine is pure and stateless; all shared state is immutable and hashable,
so memoised schedules are thread-safe.
Edge cases: short/long front/back stubs; EOM roll across leap years;
ex-dividend (negative accrued); settlement on a coupon date; one day before
maturity; zero-coupon; negative yields; century discounts; 30-year monthly
schedules where `0.02**−360` overflows float64.

## 6. Empirical Benchmarks

5,000 bonds; NumPy 2.5.2, single-threaded, 3 warm-up then best-of-9. The
pinned container is the reference environment; the laptop column is shown
because the gap is a finding.

| Kernel (bonds/sec) | Linux CI | Win 11 |
|---|---:|---:|
| batch dirty price | 2,112,767 | 539,584 |
| batch full risk | 694,092 | 155,390 |
| batch yield solve | 80,275 | 9,493 |
| scalar reference | 22,987 | 3,860 |

**92×/140× speedup; 67.9/16.1 M cash flows/sec.** The 4× platform gap is
`np.exp` SIMD dispatch: the kernel is exp-bound and the manylinux build
vectorises it better. Max errors: round-trip 3.7e-14, oracle parity 1.2e-12,
par bootstrap 1.4e-14. All 230 tests pass.

## 7. Trade-Offs & Scalability Limits

Exact arithmetic buys provable parity and costs build time. At **10× scale
(50k bonds, 1.5M cash flows)** the bottleneck is grid construction: ~2 minutes
of single-threaded `Fraction` work against 120 ms to price. Remediation:
(a) parallelise construction — embarrassingly parallel per bond; (b) cache
grids by `(term-sheet hash, settlement)`; (c) carry integer numerator/
denominator pairs instead of `Fraction`, dropping GCD normalisation.

## 8. AI Assistance Audit Log

Built with **Claude Opus via Claude Code**; `ruff` for lint/format. Three
flaws it introduced, caught by the suite:

1. **Bracket at the discount singularity.** Both solvers started at
   `y = −0.98·f`, where a 30-year monthly bond evaluates `0.02**−360` and
   overflows float64; round-trip error was 3.29, not 1e-13. *Fix:* bracket by
   geometric expansion from zero, treating overflow as `+inf`.
2. **Bootstrap on an idealised time grid.** Payment times built as `t−k/f`
   disagreed with real schedule dates, creating a phantom coupon; the curve
   mispriced its own inputs by 3.58 per 100. *Fix:* bootstrap from the real
   schedule generator — par repricing is now exact (1.4e-14).
3. **An over-general invariant.** It asserted day-count additivity for *all*
   conventions, but 30/360 is endpoint-dependent and genuinely non-additive.
   *Fix:* scope the property; pin 30/360's non-additivity in its own test.
