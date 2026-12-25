# Zigworld (PyWorld5)

A high-performance planetary system-dynamics and hybrid micro-agent simulation engine written in **Zig 0.13.0**.

Zigworld is the direct compiled successor to **[PyWorld4](https://github.com/AspectionStudios/pyworld4)** (and the classic Club of Rome **World3 / PyWorld3-03** lineage). Where PyWorld4 proved that World3's 4 coarse age buckets (`0–14`, `15–44`, `45–64`, `65+`) hit an unfixable mathematical ceiling against modern demographic waves, Zigworld rebuilds the entire planetary core from scratch with **SIMD-aligned single-year cohorts (`0–103+` by sex)** and extends it with modern macroeconomics, DICE climate dynamics, and spatial household agents.

---

## Architecture

### Core Biophysical & Economic Sectors (Zero-Heap, L1-Resident Stack PODs)
* **Population (`src/population_padded.zig`):** Single-year sex-disaggregated cohorts (`0..103+`) in 64-byte cache-aligned `[104]f64` arrays (832 bytes = 13 × 64-byte L1 cache lines), with continuous Lexis-consistent geometric survival exposure (`a0 = 0.15`), configurable Sex Ratio at Birth, UN WPP-style single-year fertility (`TFR ≈ 2.25`), and Siler/Gompertz-Makeham mortality (`e0 ≈ 75–80 yr`).
* **Economy (`src/economy.zig`):** Industrial & service capital stocks with `FCAOR` resource-extraction drag, `FIOAA` agricultural capital diversion, and World3 `ALIC` (14y) / `ALSC` (20y) depreciation.
* **Resources (`src/resources.zig`):** Non-renewable stock (`NRI = 10¹²`), Collision-Zone age-weighted consumption (`ResourceCurves`), nonlinear `PCRUM(IOPC)`, and `FCAOR(NRFR)`.
* **Agriculture (`src/agriculture.zig`):** Closed-system land conservation (`AL + PAL + UIL = 3.2082 × 10⁹ ha`) with land development, urban-industrial expansion, soil erosion, fertility regeneration/degradation, `LYMC(AIPH)`, `FIOAA`, and age-specific starvation mortality.
* **Pollution (`src/pollution.zig`):** Persistent pollution stock, 3rd-order transmission delay (`Delay3`, `PPTD = 20 yr`), saturating ecosystem assimilation (`PPASR`), and age-specific toxicological mortality.
* **Typed Unit Boundary (`src/units.zig`):** Zero-overhead POD wrappers (`UsdTrillions`, `UsdNominal`, `World3RealUsd`, `MonetaryScale`) ensuring atomic, dimensionally consistent conversion between nominal 2025 USD macro outputs and World3's 1968-USD empirical tables across Resources, Agriculture, and Pollution.

### PyWorld5 Extensions
* **New Keynesian Finance (`src/finance.zig`):** Taylor rule (with Zero Lower Bound), IS curve, Phillips curve, and Okun's law driving age-specific recession unemployment.
* **DICE Climate (`src/climate.zig`):** Fossil emissions, logarithmic radiative warming, quadratic Nordhaus economic/agricultural damages, and a natural ocean/biosphere carbon sink (`590 GtC` pre-industrial equilibrium).
* **Spatial Household ECS (`src/agents.zig`, `src/agents.metal`):** Struct-of-Arrays SIMD (`@Vector(16, f32)`) simulation scaled to **10,000,000 households** with poleward climate migration — runs cross-platform on CPU SIMD out of the box, with an optional Apple Silicon Metal compute shader (`src/agents.metal`).
* **Multi-Core Monte Carlo (`src/monte_carlo.zig`):** Lock-free multi-threaded ensemble runner reusing per-thread buffers cleanly across all CPU cores.
* **Live World Bank Ingestion (`ingest_live_data.py`):** Fetches global population (`SP.POP.TOTL`) and GDP (`NY.GDP.MKTP.CD`) to regenerate `src/calibration.zig`.
* **Built-In UN WPP2024 Assimilation & Held-Out Backtesting (`src/empirical_data.zig`, `src/assimilation.zig`, `src/backtest.zig`):** Embeds UN WPP2024 World 5-year-by-sex tables (`1950–2030`) with exact mass-preserving monotone cubic (PCHIP) single-year disaggregation, strictly causal Cohort-Survival Lee-Carter/Kannisto mortality + Tempo-Quantum Hybrid Log-ECM fertility (`AssimilatedState`), strictly causal 7-sector coupled planetary assimilation (`PlanetaryAssimilatedState`: Solow-World3 perpetual-inventory capital + robust Cobb-Douglas TFP, monotone-bisection equilibrium + residual agronomic yield TFP, Michaelis-Menten energy-income saturation, and `1965..origin` carbon budget ODE — zero lookahead leakage), and apples-to-apples held-out `2015–2023`, 13-curve coupled planetary (`2015–2025`), and `2026` validation against PyWorld4.

---

## Empirical Benchmark vs PyWorld4 (UN WPP2024 Held-Out Validation)

Using the exact same held-out protocol as [PyWorld4](https://github.com/AspectionStudios/pyworld4/blob/main/results/report.md) (20-year causal spin-up, zero leakage from unseen years), Zigworld's 104 single-year cohorts with causal WPP2024 Lee-Carter/Kannisto mortality and Tempo-Quantum Hybrid Log-ECM fertility break through World3's 4-bucket structural ceiling across both age cohorts and vital rates:

| Held-Out Metric (`2014–2022` origins / `2015–2023` test) | `pyworld4 v2` (4-bucket) | `pyworld4 v4` (4-bucket) | **`zigworld` (WPP-LC + ECM)** | Pre-COVID (`2015–2019`) |
|---|---:|---:|---:|---:|
| 1-yr Pop Forecast Mean `|err|` | `0.252%` | `0.155%` | **`0.025%`** (6.2× better) | — |
| 3-yr Pop Forecast Mean `|err|` | `0.667%` | `0.468%` | **`0.132%`** (3.5× better) | — |
| 5-yr Pop Forecast Mean `|err|` | `0.993%` | `0.794%` | **`0.225%`** (3.5× better) | — |
| Held-out Total Pop NRMSD | `0.0094` | — | **`0.0013`** (7.2× better) | **`0.0005`** |
| Held-out Age `65+` (`p4`) NRMSD | `0.1379` | — | **`0.0059`** (23.4× better) | **`0.0015`** |
| Held-out Birth Rate (`cbr`) NRMSD | `0.0947` | `0.0500` | **`0.0248`** (2.0× better) | **`0.0092`** |
| Held-out Death Rate (`cdr`) NRMSD | `0.0662` | `0.2246` | **`0.0555`** (1.2×–4.0× better) | **`0.0089`** |
| Held-out Life Expectancy (`le`) NRMSD | `0.0189` | `0.0188` | **`0.0092`** (2.0× better) | **`0.0014`** |
| Whole-Tree 13-Curve Weighted NRMSD (`2015–2025`) | `0.0713` | `0.1033` | **`0.0167`** (4.3×–6.2× better) | — |
| 2026 Total Pop vs UN WPP2024 (`8.3007B`) | `+0.74%` | `-0.35%` | **`-0.04%`** (`8.2973B`) | — |

---

## Quick Start

Requires **Zig 0.13.0**.

```bash
# Build library, main executable, Monte Carlo runner, and empirical backtest CLI
zig build

# Run all tests (unit + Tiers 1–4 E2E + Tier 2 empirical/zero-leakage + regressions + Tier 5)
zig build test --summary all

# Run tests in ReleaseFast (enforces Release latency ceilings)
zig build test -Doptimize=ReleaseFast --summary all

# Run apples-to-apples UN WPP2024 held-out backtest vs PyWorld4
zig build run-backtest -Doptimize=ReleaseFast

# Build and run the zero-heap 5-sector benchmark (10,000 x 103-year runs)
zig build -Doptimize=ReleaseFast
./zig-out/bin/zigworld

# Run with 10,000,000 spatial household agents (heap-allocated ~280 MB SoA)
./zig-out/bin/zigworld --agents

# Run multi-core Monte Carlo ensemble (10,000 x 103-year runs across all CPU cores)
./zig-out/bin/monte_carlo --runs 10000
```

Optionally refresh 2025 World Bank baseline calibration (`src/calibration.zig`):

```bash
python3 ingest_live_data.py
```

---

## Project Layout

```text
src/
├── root.zig              # Public library exports & unit-test aggregator
├── units.zig             # Zero-cost typed USD <-> World3 Real-USD boundary
├── population_padded.zig # Single-year [104]f64 demographics & UN-style vital rates
├── economy.zig           # Industrial/service capital, FIOAA & ALIC/ALSC ODEs
├── resources.zig         # Non-renewable resources, PCRUM, FCAOR, age-weighted usage
├── agriculture.zig       # Conserved AL/PAL/UIL land dynamics, fertility, food mortality
├── pollution.zig         # Delay3 persistent pollution, assimilation, toxic mortality
├── finance.zig           # New Keynesian 3-equation business cycle & Okun unemployment
├── climate.zig           # DICE carbon cycle with natural ocean/biosphere sink
├── agents.zig            # 10M-household SoA SIMD spatial ECS (+ Metal GPU hook)
├── agents.metal          # Apple Silicon Metal compute shader for spatial migration
├── calibration.zig       # Generated World Bank baseline calibration & UN WPP2024 2025 pyramid
├── empirical_data.zig    # Embedded UN WPP2024 + empirical world CSVs & PCHIP disaggregator
├── assimilation.zig      # Built-in causal WPP2024 Lee-Carter/Kannisto + Hybrid Log-ECM engine
├── backtest.zig          # Apples-to-apples UN WPP2024 held-out backtest CLI vs PyWorld4
├── data/                 # Embedded UN WPP2024 5-yr-by-sex & empirical 1960–2026 CSVs
├── main_padded.zig       # Unified benchmark CLI (core 5-sector & --agents modes)
└── monte_carlo.zig       # Multi-threaded lock-free Monte Carlo ensemble CLI
tests/
├── e2e_harness.zig       # Live-module 5-sector test harness
├── test_all_e2e.zig      # Tiers 1–4 E2E suite aggregator
├── test_tier2_empirical.zig # Zero-leakage proof & held-out superiority assertions vs PyWorld4
├── test_regression_pr1.zig # Unit boundary, live wiring & SIMD agent regressions
├── test_regression_pr2.zig # Land conservation, FIOAA, rsc_curves, climate & vital regressions
├── test_tier5_adversarial.zig # Extreme boundary & stress suite
└── run_all_e2e.sh        # Portable E2E + ReleaseFast benchmark gate script
```

---

## Status

**Complete across both Tier 1 (Engine & Release) and Tier 2 (Empirical Parity with PyWorld4):**
* Core 5-sector SIMD engine + New Keynesian Finance + DICE Climate with carbon sink + 10M-household SoA SIMD/Metal ECS + typed `units.zig` boundary.
* Embedded UN WPP2024 single-year cohort tables, causal built-in data assimilation, multi-measure held-out backtesting proving superiority over PyWorld4's 4-bucket ceiling, and automated GitHub Actions CI.

## License

Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).
