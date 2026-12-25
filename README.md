# Zigworld (PyWorld5)

A high-performance planetary system-dynamics and hybrid micro-agent simulation engine written in **Zig 0.13.0**.

Zigworld is the direct compiled successor to **[PyWorld4](https://github.com/AspectionStudios/pyworld4)** (and the classic Club of Rome **World3 / PyWorld3-03** lineage). Where PyWorld4 proved that World3's 4 coarse age buckets (`0–14`, `15–44`, `45–64`, `65+`) hit an unfixable mathematical ceiling against modern demographic waves, Zigworld rebuilds the entire planetary core from scratch with **SIMD-aligned single-year cohorts (`0–103+` by sex)** and extends it with endogenous New Keynesian macroeconomics, DICE climate dynamics, strictly causal conformal uncertainty quantification, counterfactual policy scenarios, and 10M-household spatial micro-agents.

---

## Architecture

### Core Biophysical & Economic Sectors (Zero-Heap, L1-Resident Stack PODs)
* **Population (`src/population_padded.zig`):** Single-year sex-disaggregated cohorts (`0..103+`) in `[104]f64` arrays (832 bytes = 13 × 64-byte L1 cache lines), with continuous Lexis-consistent geometric survival exposure (`a0 = 0.15`), configurable Sex Ratio at Birth, UN WPP-style single-year fertility (`TFR ≈ 2.25`), Siler/Gompertz-Makeham mortality (`e0 ≈ 75–80 yr`), and fused SIMD root-survival + in-place backward aging (`< 1,500 ns/step` unified 5-sector budget on idle desktop/turbo CPUs).
* **Economy (`src/economy.zig`):** Industrial & service capital stocks calibrated to Year-0 **`$31.50T` Industrial Output** and **`$64.40T` Services Output** (via UN WPP2024 2025 single-year pyramid + World Bank GDP in `src/calibration.zig`), with `FCAOR` resource-extraction drag, `FIOAA` agricultural capital diversion, and World3 `ALIC` (14y) / `ALSC` (20y) depreciation.
* **Resources (`src/resources.zig`):** Non-renewable stock (`NRI = 10¹²`), Collision-Zone age-weighted consumption (`ResourceCurves`), nonlinear `PCRUM(IOPC)`, and `FCAOR(NRFR)`.
* **Agriculture (`src/agriculture.zig`):** Closed-system land conservation (`AL + PAL + UIL = 3.2082 × 10⁹ ha`) with land development, urban-industrial expansion, soil erosion, fertility regeneration/degradation, `LYMC(AIPH)`, `FIOAA`, and age-specific starvation mortality.
* **Pollution (`src/pollution.zig`):** Persistent pollution stock, 3rd-order transmission delay (`Delay3`, `PPTD = 20 yr`), saturating ecosystem assimilation (`PPASR`), and age-specific toxicological mortality.
* **Typed Unit Boundary (`src/units.zig`):** Zero-overhead POD wrappers (`UsdTrillions`, `UsdNominal`, `World3RealUsd`, `MonetaryScale`) ensuring atomic, dimensionally consistent conversion between nominal 2025 USD macro outputs and World3's 1968-USD empirical tables across Resources, Agriculture, and Pollution.

### PyWorld5 V1.0 Extensions
* **Endogenous New Keynesian Finance (`src/finance.zig`):** Taylor rule (with Zero Lower Bound), IS curve, Phillips curve, and Okun's law with real planetary supply-shock coupling (`stepWithShocks(supply_drag, clim_damage, food_stress)`) driving stagflation and age-specific recession unemployment — wired endogenously into both the standalone 5-sector core and `PlanetaryAssimilatedState` (`--finance`).
* **DICE Climate (`src/climate.zig`):** Fossil emissions, logarithmic radiative warming, quadratic Nordhaus economic/agricultural damages, and a natural ocean/biosphere carbon sink (`590 GtC` pre-industrial equilibrium).
* **Spatial Household ECS (`src/agents.zig`, `src/agents.metal`):** Struct-of-Arrays SIMD (`@Vector(16, f32)`) simulation scaled to **10,000,000 households** with poleward climate migration, unemployment income/savings dynamics, energy scaling, and hardened NaN/±Inf/f32-overflow sanitization — runs cross-platform on CPU SIMD out of the box, with an optional Apple Silicon Metal compute shader (`src/agents.metal`).
* **Causal Planetary Assimilation, Conformal Uncertainty & Policy Scenarios (`src/empirical_data.zig`, `src/assimilation.zig`, `src/backtest.zig`):**
  * Embeds UN WPP2024 World 5-year-by-sex tables (`1950–2030`) with exact mass-preserving monotone cubic (PCHIP) single-year disaggregation.
  * Strictly causal Cohort-Survival Lee-Carter/Kannisto mortality + Tempo-Quantum Hybrid Log-ECM fertility (`AssimilatedState`) and 7-sector coupled planetary assimilation (`PlanetaryAssimilatedState`: Solow-World3 perpetual-inventory capital + robust Cobb-Douglas TFP, monotone-bisection equilibrium + residual agronomic yield TFP, Kaya structural decarbonization + Michaelis-Menten energy-income saturation, and `1965..origin` carbon budget ODE — proven bit-identical zero-leakage).
  * **Strictly Causal Conformal Calibrator (`ConformalCalibrator`):** Distribution-free, zero-leakage `P10 / P50 / P90` prediction intervals across all 9 core curves (`pop`, `cbr`, `cdr`, `le`, `io`, `so`, `fpc`, `co2`, `nrur`).
  * **Counterfactual Policy Engine (`PolicyScenario`):** Five named multi-sector policy presets (`baseline_bau`, `green_transition`, `demographic_education`, `circular_agriculture`, `combined_sustainability`) selectable via `--scenario`.
* **Multi-Core Monte Carlo (`src/monte_carlo.zig`):** Lock-free multi-threaded ensemble runner supporting both standalone 5-sector runs and calibrated `--planetary` P10/P50/P90 ensembles with deterministic per-trajectory seeding and JSON output.
* **Live World Bank Ingestion (`ingest_live_data.py`):** Fetches global population (`SP.POP.TOTL`) and GDP (`NY.GDP.MKTP.CD`) to regenerate `src/calibration.zig`.

---

## V1.0 Empirical Benchmark vs PyWorld4 (UN WPP2024 Held-Out Validation)

Using the exact same held-out protocol as [PyWorld4](https://github.com/AspectionStudios/pyworld4/blob/main/results/report.md) (20-year causal spin-up, bit-identical zero-leakage proof across all origins), Zigworld V1.0 breaks through World3's 4-bucket structural ceiling across demographics, macroeconomics, agriculture, energy, carbon, and calibrated uncertainty:

| Held-Out Metric (`2014–2022` origins / `2015–2025` test) | `pyworld4 v2` (4-bucket) | `pyworld4 v4` (4-bucket) | **`zigworld V1.0`** | Pre-COVID (`2015–2019`) |
|---|---:|---:|---:|---:|
| 1-yr Pop Forecast Mean `|err|` | `0.252%` | `0.155%` | **`0.025%`** (6.2× better) | — |
| 3-yr Pop Forecast Mean `|err|` | `0.667%` | `0.468%` | **`0.132%`** (3.5× better) | — |
| 5-yr Pop Forecast Mean `|err|` | `0.993%` | `0.794%` | **`0.225%`** (3.5× better) | — |
| Held-out Total Pop NRMSD | `0.0094` | — | **`0.0013`** (7.2× better) | **`0.0005`** |
| Held-out Age `65+` (`p4`) NRMSD | `0.1379` | — | **`0.0059`** (23.4× better) | **`0.0015`** |
| Held-out Birth Rate (`cbr`) NRMSD | `0.0947` | `0.0500` | **`0.0248`** (2.0× better) | **`0.0092`** |
| Held-out Death Rate (`cdr`) NRMSD | `0.0662` | `0.2246` | **`0.0555`** (1.2×–4.0× better) | **`0.0089`** |
| Held-out Life Expectancy (`le`) NRMSD | `0.0189` | `0.0188` | **`0.0092`** (2.0× better) | **`0.0014`** |
| Industrial Output (`io`) NRMSD (`2015–2025`) | — | — | **`0.0296`** | — |
| Services Output (`so`) NRMSD (`2015–2025`) | — | — | **`0.0214`** | — |
| Food Per Capita (`fpc`) NRMSD (`2015–2025`) | — | — | **`0.0038`** | — |
| Atmospheric CO₂ Excess (`co2`) NRMSD (`2015–2025`) | — | — | **`0.0049`** | — |
| Fossil Energy (`nrur`) NRMSD (`2015–2025`) | — | — | **`0.0194`** | — |
| **Whole-Tree 13-Curve Weighted NRMSD (`2015–2025`)** | `0.0713` | `0.1033` | **`0.0144`** (**4.95×–7.17× better**) | — |
| 2026 Total Pop vs UN WPP2024 (`8.3007B`) | `+0.74%` | `-0.35%` | **`-0.04%`** (`8.2973B`) | — |
| **Causal Conformal 80% Coverage (`P10..P90`, `2015–2023`)** | — | — | **`78.27%`** (`317/405`, Pinball `0.0069`, Winkler `0.1125`) | — |

### 100-Year Counterfactual `PolicyScenario` Comparison (`2025–2125` from Origin `2023`)

| Scenario | Peak Pop | 2125 Pop | Peak CO₂ (ppm) | Peak ΔT (°C) | Min Food Ratio | 2125 NRFR | 2125 IO Index (`2000=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_bau` | `9.51B` | `2.62B` | `490.1` | `+1.11` | `0.150` | `0.000` | `0.00` |
| `green_transition` | `9.57B` | `3.17B` | `437.6` | `+0.61` | `0.343` | `0.000` | `0.00` |
| `demographic_education` | `9.19B` | `2.90B` | `491.5` | `+1.12` | `0.154` | `0.000` | `0.00` |
| `circular_agriculture` | `9.99B` | `9.87B` | `540.1` | `+1.53` | `1.445` | `0.326` | `2.11` |
| `combined_sustainability` | `9.31B` | `7.34B` | `438.2` | `+0.62` | `1.446` | `0.359` | `1.65` |

---

## Quick Start

Requires **Zig 0.13.0**.

```bash
# Build library, main executable, Monte Carlo runner, and empirical backtest CLI
zig build -Doptimize=ReleaseFast

# Run full verification suite (280 tests across 7 test binaries: unit, E2E Tiers 1–4,
# Tier 2 empirical/zero-leakage/conformal/policy/finance, PR1/PR2 regressions, Tier 5 adversarial)
zig build test --summary all
zig build test -Doptimize=ReleaseFast --summary all

# Check repo-wide Zig formatting cleanliness
zig fmt --check src tests build.zig

# Run apples-to-apples UN WPP2024 held-out, conformal & 100-yr policy backtest
./zig-out/bin/backtest

# Run zero-heap 5-sector benchmark (10,000 x 103-year runs, Year-0 $31.50T IO / $64.40T SO)
./zig-out/bin/zigworld

# Run with 10,000,000 spatial household agents (heap-allocated ~280 MB SoA)
./zig-out/bin/zigworld --agents

# Inspect CLI flags and presets
./zig-out/bin/zigworld --help
./zig-out/bin/monte_carlo --help

# Strictly causal planetary forecast with conformal P10/P90 intervals (table, CSV, or JSON)
./zig-out/bin/zigworld --forecast --origin 2023 --horizon 10 --scenario green_transition --finance
./zig-out/bin/zigworld --forecast --origin 2023 --horizon 10 --scenario green_transition --csv
./zig-out/bin/zigworld --forecast --origin 2023 --horizon 10 --scenario green_transition --json

# Multi-core calibrated planetary Monte Carlo ensemble (P10/P50/P90)
./zig-out/bin/monte_carlo --runs 500 --planetary --origin 2023 --horizon 30 --scenario combined_sustainability --finance
./zig-out/bin/monte_carlo --runs 500 --planetary --origin 2023 --horizon 30 --scenario combined_sustainability --finance --json

# Standalone multi-core 5-sector Monte Carlo ensemble (10,000 x 103-year runs)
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
├── population_padded.zig # Single-year [104]f64 demographics, SIMD root-survival & UN-style vitals
├── economy.zig           # Industrial/service capital ($31.50T/$64.40T Year-0), FIOAA & ALIC/ALSC ODEs
├── resources.zig         # Non-renewable resources, PCRUM, FCAOR, age-weighted usage
├── agriculture.zig       # Conserved AL/PAL/UIL land dynamics, fertility, fused food mortality
├── pollution.zig         # Delay3 persistent pollution, assimilation, toxic mortality
├── finance.zig           # Endogenous New Keynesian 3-equation business cycle & supply-shock coupling
├── climate.zig           # DICE carbon cycle with natural ocean/biosphere sink
├── agents.zig            # 10M-household SoA SIMD spatial ECS (+ Metal GPU hook & hardened tests)
├── agents.metal          # Apple Silicon Metal compute shader for spatial migration
├── calibration.zig       # Generated World Bank baseline calibration & UN WPP2024 2025 pyramid
├── empirical_data.zig    # Embedded UN WPP2024 + empirical world CSVs & PCHIP disaggregator
├── assimilation.zig      # Causal WPP-LC + Log-ECM, PlanetaryAssimilatedState, ConformalCalibrator, PolicyScenario & formatters
├── backtest.zig          # Apples-to-apples UN WPP2024 held-out, conformal & 100-yr policy backtest CLI
├── data/                 # Embedded UN WPP2024 5-yr-by-sex & empirical 1960–2026 CSVs
├── main_padded.zig       # Unified benchmark, --agents & --forecast CLI
└── monte_carlo.zig       # Multi-threaded lock-free 5-sector & --planetary Monte Carlo ensemble CLI
tests/
├── e2e_harness.zig       # Live-module 5-sector SIMD test harness
├── test_all_e2e.zig      # Tiers 1–4 E2E suite aggregator (86 tests)
├── test_tier2_empirical.zig # Zero-leakage proofs, 13-curve superiority, conformal, policy & finance tests
├── test_regression_pr1.zig # Unit boundary, live wiring & SIMD agent regressions
├── test_regression_pr2.zig # Land conservation, FIOAA, rsc_curves, climate, fused mortality & POD regressions
├── test_tier5_adversarial.zig # Extreme boundary & unified 5-sector stress suite (35 tests)
└── run_all_e2e.sh        # Portable E2E + ReleaseFast benchmark gate script
```

---

## Status

**PyWorld5 V1.0 — Complete & Verified (Milestones M1–M5 DONE):**
* **280 / 280 tests passing** across all 7 test binaries in both Debug and uncached `ReleaseFast` builds, `100%` `zig fmt --check` clean, and cross-compiled cleanly to `aarch64-macos`.
* Core 5-sector fused SIMD engine (`< 1,500 ns/step` design budget, zero heap allocation in core loop, Year-0 `$31.50T` IO / `$64.40T` SO calibration) + endogenous New Keynesian `FinanceEngine` + DICE `ClimateEngine` with carbon sink + hardened 10M-household SoA SIMD/Metal `AgentSystem` + typed `units.zig` boundary.
* Embedded UN WPP2024 single-year cohort tables, causal 7-sector assimilation (`0.0144` 13-curve weighted NRMSD — `4.95×–7.17×` better than `pyworld4`), causal `ConformalCalibrator` (`78.27%` empirical 80% coverage), 5 counterfactual `PolicyScenario` presets, and full table/CSV/JSON CLI & planetary Monte Carlo support.

## License

Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).
