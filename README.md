# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing engine engineered with **Hexagonal (Ports & Adapters) Architecture**, 28-digit fixed-point `Decimal` financial arithmetic, **Par-to-Zero yield curve bootstrapping**, a **hybrid Newton-Raphson / Brent YTM solver**, and a **sub-millisecond RidgeCV ML layer** for **Price Elasticity of Demand ($\varepsilon_d$)** and market-clearing price discovery.

---

## Single-Command End-to-End Execution (< 3 Minutes)

The single command below builds the reproducible Docker container (with strictly pinned dependencies), runs the entire 17-test automated verification suite (`pytest -v`), prices the diverse sample bond portfolio offline, exports pure JSON output, and executes a 2,000-bond parallel throughput benchmark in **~15 seconds** (100% offline):

```bash
docker build -t yubi-bond-engine .; if ($?) { docker run --rm --network none yubi-bond-engine }
```

---

## System Architecture Diagram (HLD & Execution Flow)

```text
+---------------------------------------------------------------------------------------+
|                              INPUT & INGESTION LAYER                                  |
|  [ sample_portfolio.json / Evaluation Batch ]                                         |
|          |                                                                            |
|          v                                                                            |
|  src/main.py  --->  src/domain/models.py (Immutable TermSheet & DemandInput Guards)   |
+------------------------------------------+--------------------------------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------------+
|                        CURVE-AFFINITY PARTITIONING & CACHING                          |
|  src/pipeline/batch.py: Groups bonds by valuation_date to eliminate redundant work    |
|          |                                                                            |
|          +---> src/engine/curve.py (Read-Only CurveRepository + @lru_cache)           |
|                  ├── Loads src/data/treasury_curves.csv (372 monthly UST curves)      |
|                  ├── Validates against adversarial curve spikes (-10% to +50%)        |
|                  └── Bootstraps Semi-Annual Par Yields -> Zero-Coupon CubicSpline     |
+------------------------------------------+--------------------------------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------------+
|                     LOCK-FREE PARALLEL WORKER POOL (ThreadPoolExecutor)               |
|  Each worker executes stateless, thread-safe valuation per bond:                      |
|                                                                                       |
|  1. Conventions & Schedule (src/conventions/ + src/engine/scheduler.py)               |
|     ├── Day-Count Strategies: ACT/365F | ACT/360 | 30/360_US | ACT/ACT (ISDA)         |
|     ├── Business-Day Adjusters: FOLLOWING | MODIFIED_FOLLOWING | PRECEDING            |
|     └── Backward Schedule Generator (Handles Short Front Stubs, EOM, Leap Years)      |
|                                                                                       |
|  2. Deterministic Fixed-Point Pricer (src/engine/pricer.py)                           |
|     ├── 28-digit Decimal Accrued Interest, Dirty Price, and Clean Price (8 d.p.)      |
|     ├── Hybrid YTM Solver: Fast Newton-Raphson (tol 1e-10) -> Brent's Method Fallback |
|     ├── Risk Sensitivities: Macaulay Duration, Modified Duration, Convexity, DV01     |
|     └── Parallel Rate-Shift Stress Scenarios (-100, -50, +50, +100 bps MTM P&L)       |
|                                                                                       |
|  3. Low-Latency ML Elasticity Engine (src/ml/elasticity.py)                           |
|     ├── Loads frozen weights from src/models/elasticity_weights.json                  |
|     ├── Folded StandardScaler + RidgeCV -> Pure NumPy Dot-Product (~63 us p50)        |
|     └── Hard Economic Guard (ε_d <= -0.05) -> Computes Market-Clearing Price          |
+------------------------------------------+--------------------------------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------------+
|                      INVARIANT GUARD & DETERMINISTIC OUTPUT SINK                      |
|  src/pipeline/sink.py                                                                 |
|     ├── Runtime Assertions: Clean/Dirty Parity (<= 1e-8), Positive Price, ε_d Bounds  |
|     ├── Deterministic Sort by (bond_id, valuation_date) regardless of thread order    |
|     └── Exports Pure JSON (/tmp/bond_pricing_output.json) + p50/p95/p99 Telemetry     |
+---------------------------------------------------------------------------------------+
```

---

## Project Deep Dive

### 1. Problem & Engineering Goals
Institutional fixed-income valuation requires exact numerical determinism across heterogeneous bond structures, day-count rules, and holiday calendars—while remaining fast enough for large-scale portfolio pricing. Floating-point shortcuts introduce rounding drift, break Clean/Dirty price parity, and fail on edge cases like negative yields or leap-year maturities. Additionally, static fair-value pricing ignores order-book microstructure; predicting **Price Elasticity of Demand ($\varepsilon_d$)** allows the engine to estimate realistic **market-clearing prices** under buy/sell volume shocks.

### 2. Quantitative & Financial Core
* **Par-to-Zero Curve Bootstrapping (`src/engine/curve.py`):** Rather than discounting cash flows directly with raw par yields, the engine iteratively bootstraps semi-annual par Treasury yields from `src/data/treasury_curves.csv` (372 monthly U.S. Treasury curves from 1994–2024 across 10 tenors: `0.25y` to `30y`) into zero-coupon discount factors and fits a natural `CubicSpline`.
* **Backward Cash-Flow Scheduling (`src/engine/scheduler.py`):** Schedules are built backward from maturity to issue date, naturally handling **short front stubs**, **end-of-month (EOM) rules**, **Feb 29 leap years**, **zero-coupon strips**, and **holiday calendar adjustments**.
* **Fixed-Point Precision (`src/engine/pricer.py`):** All cash flows, accrued interest, clean prices, dirty prices, and market-clearing prices are computed in 28-digit `Decimal` arithmetic quantized to 8 decimal places (`ROUND_HALF_UP`).
* **Hybrid YTM & Risk Engine:** Uses Newton-Raphson (`tol = 1e-10`) for rapid convergence (4–6 iterations) with an automatic **Brent's Method** fallback over `[-0.50, 5.00]` to guarantee convergence even in negative-yield or distressed environments. Computes Macaulay Duration, Modified Duration, Convexity, DV01, and parallel-shift stress P&L.

### 3. Low-Latency ML Price Elasticity Layer (`src/ml/elasticity.py`)
* **Model Selection (`RidgeCV`):** Yield curve factors (Level, Slope, Curvature, 3-Month Rate Volatility) are strongly collinear. L2-regularized Ridge Regression prevents coefficient explosion while maintaining linear interpretability and deterministic inference (out-of-sample $R^2 = 0.99686$, $\text{MAE} = 0.04028$).
* **Zero-Overhead Runtime:** `StandardScaler` parameters are mathematically folded into the raw Ridge weight vector (`src/models/elasticity_weights.json`), eliminating `scikit-learn` from the Docker runtime and reducing inference to a single NumPy dot product (`p50 = 62.9 µs`, sklearn-vs-NumPy max diff $= 8.88 \times 10^{-16}$).
* **Economic Invariant Guard:** Enforces downward-sloping demand ($\varepsilon_d \le -0.05$) at runtime so demand surges strictly push market-clearing prices upward and sell-offs push prices downward.

### 4. Automated Verification & Empirical Benchmarks
The `tests/` directory contains **17 automated tests** across three tiers:
* **Unit Tests (`tests/unit/`):** Day-count fractions, business-day adjusters, flat-curve Par-to-Zero bootstrap parity, short front stubs, YTM solver accuracy, and parallel-shift stress scenarios.
* **Edge & Adversarial Tests (`tests/edge_cases/`):** Zero-coupon bonds, Feb 29 leap-year maturities, negative-yield Brent fallback, matured bonds, invalid term sheets, and poisoned yield curves (500% tenor spikes rejected at bootstrap).
* **System Invariants (`tests/invariants/`):** Clean/Dirty parity ($\le 10^{-8}$) across all convention combinations, Par Bond pricing on coupon dates, strict price monotonicity, positive convexity asymmetry, elasticity bounds, and bit-for-bit parallel determinism (1 worker vs. 4 workers).

| Metric | Measured Result (Python 3.11 / Linux x86_64, 4 Workers) |
| :--- | :--- |
| **Automated Test Suite** | 17 / 17 Passed in 0.16s |
| **Batch Throughput (2,000 bonds)** | **705.1 bonds/sec** (2.84s wall time) |
| **End-to-End Pricing Latency** | p50 = **1.05 ms** \| p95 = **2.23 ms** \| p99 = **2.86 ms** |
| **ML Inference Latency** | p50 = **62.9 µs** \| p99 = **167.9 µs** |

---

## Repository Structure

```text
yubi-challenge/
├── README.md        # Architecture diagram, project deep dive, and single execution command
├── SUBMISSION.md    # Technical engineering write-up (strictly <= 800 words)
├── Dockerfile       # Reproducible container with strictly pinned dependencies
├── src/             # Modular codebase, offline Treasury data, and frozen ML weights
│   ├── domain/      # Immutable TermSheet, DemandInput, CashFlow, PricingOutput
│   ├── conventions/ # Strategy-pattern Day-Count & Business-Day adjusters
│   ├── engine/      # Par-to-Zero Curve Bootstrapper, Scheduler, Deterministic Pricer
│   ├── ml/          # Folded RidgeCV NumPy inference for Price Elasticity of Demand
│   ├── pipeline/    # Curve-affinity parallel batch pool, pure JSON sink, benchmarks
│   ├── data/        # Cleaned treasury_curves.csv & 6-bond sample_portfolio.json
│   ├── models/      # Frozen elasticity_weights.json
│   └── main.py      # Non-interactive CLI entrypoint
└── tests/           # Automated unit, edge-case, and system invariant test suite
    ├── unit/
    ├── edge_cases/
    └── invariants/
```
