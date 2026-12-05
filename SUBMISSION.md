**Submission Header:** Problem 1 - High-Precision Bond Pricing Engine  
**Candidate Name:** Pragalbh Sharma  
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE11286  
**GitHub Repository Link:** https://github.com/sharmapragalbh565-lgtm/yubi-challenge  
**Target Commit Hash:** 3cbc63da4d844e5de9ce8d91bd77cca31c60fd21  

---

## 1. Problem Definition
Institutional bond pricing demands exact numerical determinism across complex term-sheet conventions, business-day calendars, and day-count fractions while sustaining high portfolio throughput. Standard floating-point implementations introduce rounding drift, break clean/dirty parity, or ignore market microstructure. This engine solves deterministic fixed-income valuation (zero-curve discounting, accrued interest, YTM, duration, convexity, DV01) alongside dynamic Price Elasticity of Demand to compute market-clearing prices under demand shocks.

## 2. Solution Approach with Usecase
**User Workflow:**
1. Supply a JSON portfolio of bond term sheets, demand shocks, and valuation dates.
2. Ingestion validates inputs into immutable value objects (`TermSheet`, `DemandInput`).
3. The curve engine bootstraps semi-annual par Treasury yields into zero-coupon spot rates and caches the resulting `CubicSpline`.
4. Stateless workers build backward cash-flow schedules, compute fixed-point Clean/Dirty prices, solve YTM, evaluate risk sensitivities, and predict demand elasticity.
5. Outputs pass runtime invariant guards, sort deterministically by `(bond_id, valuation_date)`, and export as pure JSON with latency telemetry.

**Trade-Off:** Isolating financial math in `Decimal` while running root-finding and ML inference in `float64` balances penny-accuracy with sub-millisecond speed.

## 3. User Interface Design wherever applicable
Not applicable. The pricing engine is a headless, non-interactive CLI/batch service designed for deterministic automation, minimal container size, and zero I/O blocking during evaluation.

## 4. System Architecture & Technical Approach
The codebase uses Hexagonal Architecture with Strategy-pattern conventions (`DayCountStrategy`, `BusinessDayAdjuster`).

* **Par-to-Zero Bootstrapping:** Semi-annual par yields from `treasury_curves.csv` (372 monthly U.S. Treasury curves, 1994–2024) are iteratively bootstrapped into zero-coupon discount factors and interpolated via natural `CubicSpline`, memoized with `@lru_cache`.
* **Cash-Flow & Pricing Math:** Schedules generate backward from maturity to handle short front stubs and EOM adjustments across `ACT/365F`, `ACT/360`, `30/360_US`, and `ACT/ACT (ISDA)`. Cash flows, accrued interest, and prices use 28-digit `Decimal` arithmetic quantized to 8 decimals.
* **Hybrid YTM Solver:** Newton-Raphson (tolerance 1e-10) converges in 4–6 iterations, falling back automatically to Brent's Method over [-0.50, 5.00] for negative-yield or distressed bonds.
* **Low-Latency ML Elasticity:** Trained offline via `RidgeCV` (L2 regularization prevents collinearity explosion across correlated Treasury tenors; out-of-sample R² = 0.99686, MAE = 0.04028). `StandardScaler` is mathematically folded into the raw weight vector (`elasticity_weights.json`), enabling pure NumPy dot-product inference without `scikit-learn` at runtime.

## 5. Invariants, Concurrency & Edge Conditions
* **Invariants:** Clean/Dirty parity (|Dirty - Clean - Accrued| <= 1e-8), Par Bond pricing on coupon dates, strict price monotonicity under yield shocks, positive convexity asymmetry, downward-sloping elasticity (<= -0.05), and bit-for-bit parallel determinism.
* **Concurrency:** Strictly immutable value objects and read-only cached curves eliminate shared mutable state, enabling lock-free `ThreadPoolExecutor` execution with curve-affinity batch partitioning.
* **Edge & Adversarial Tests:** 17 automated tests cover zero-coupon strips, Feb 29 leap-year maturities, short front stubs, negative yields (Brent fallback), matured bonds, invalid face values, and poisoned yield curves (500% tenor spikes rejected at bootstrap).

## 6. Empirical Benchmarks & Performance Metrics
* **Environment:** Python 3.11 / Linux x86_64, 4 worker threads, offline `treasury_curves.csv` (10 tenors: 0.25y–30y), 2,000-bond diverse batch.
* **Throughput:** 705.1 bonds/sec (2,000 bonds priced in 2.84s wall time).
* **End-to-End Latency:** p50 = 1.05 ms, p95 = 2.23 ms, p99 = 2.86 ms.
* **ML Inference Latency:** p50 = 62.9 us, p99 = 167.9 us; sklearn-vs-NumPy parity max diff = 8.88e-16.
* **Automated Tests:** 17/17 unit, edge-case, and invariant tests passing in 0.21s.

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Offs:** `Decimal` arithmetic increases CPU cost versus pure C/NumPy vectorization, but guarantees exact financial parity. Folding Ridge weights trades online retraining for microsecond latency and minimal Docker footprint.
* **10x Scale Remediation:** At 10x throughput (~7,000+ bonds/sec), Python's GIL and single-node CPU saturation become bottlenecks. Remediation: partition portfolios by `(curve_id, valuation_date)` over Kafka, store versioned bootstrapped curves in Redis, replace Python threads with multi-process/Cython or Rust workers, and autoscale stateless pods horizontally.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Gemini AI for architectural scaffolding, test generation, and optimization review.
* **AI Bugs Diagnosed & Fixed:** Initial AI-generated loader code assumed `TreasuryYields.xlsx` used row-0 headers and percentage-scale yields (dividing by 100), causing empty tenor parsing and distorted discount factors. Raw workbook inspection revealed headers at row index 3 (`header=3`), split `Year`/`Month` columns, and decimal yields (`0.029755`). Separately, an AI-authored par-bond test used `2024-01-01` (New Year's Day), triggering holiday shifts that broke exact par parity. Both bugs were diagnosed empirically and fixed.
