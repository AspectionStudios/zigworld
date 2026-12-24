# Zigworld (PyWorld5)

A high-performance planetary system-dynamics and hybrid micro-agent simulation engine written in **Zig 0.13.0**.

Zigworld is the direct compiled successor to **[PyWorld4](https://github.com/AspectionStudios/pyworld4)** (and the classic Club of Rome **World3 / PyWorld3-03** lineage). Where PyWorld4 proved that World3's 4 coarse age buckets (`0–14`, `15–44`, `45–64`, `65+`) hit an unfixable mathematical ceiling against modern demographic waves, Zigworld rebuilds the entire planetary core from scratch with **SIMD-aligned single-year cohorts (`0–103+` by sex)** and extends it with modern macroeconomics, DICE climate dynamics, and spatial household agents.

---

## Architecture

### Core Biophysical & Economic Sectors (Zero-Heap, L1-Resident Stack PODs)
* **Population (`src/population_padded.zig`):** Single-year sex-disaggregated cohorts (`0..103+`) in 64-byte cache-aligned `[104]f64` arrays (832 bytes = 13 × 64-byte L1 cache lines), with UN WPP-style single-year fertility (`TFR ≈ 2.25`) and Siler/Gompertz-Makeham mortality (`e0 ≈ 75–80 yr`).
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

---

## Quick Start

Requires **Zig 0.13.0**.

```bash
# Build library, main executable, and Monte Carlo runner
zig build

# Run all 225 tests (unit + Tiers 1–4 E2E + PR 1/2 regressions + Tier 5 adversarial)
zig build test --summary all

# Run tests in ReleaseFast (enforces Release latency ceilings)
zig build test -Doptimize=ReleaseFast --summary all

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
├── calibration.zig       # Generated World Bank baseline calibration & 2025 age pyramid
├── main_padded.zig       # Unified benchmark CLI (core 5-sector & --agents modes)
└── monte_carlo.zig       # Multi-threaded lock-free Monte Carlo ensemble CLI
tests/
├── e2e_harness.zig       # Live-module 5-sector test harness
├── test_all_e2e.zig      # Tiers 1–4 E2E suite aggregator
├── test_regression_pr1.zig # Unit boundary, live wiring & SIMD agent regressions
├── test_regression_pr2.zig # Land conservation, FIOAA, rsc_curves, climate & vital regressions
├── test_tier5_adversarial.zig # Extreme boundary & stress suite
└── run_all_e2e.sh        # Portable E2E + ReleaseFast benchmark gate script
```

---

## Roadmap

* **Completed:** Core 5-sector SIMD engine, typed `units.zig` boundary, closed-system land conservation, `FIOAA`-coupled capital evolution, DICE carbon sink, UN-style single-year vital rates, cross-platform SIMD agents + fixed `agents.metal`, 225-test suite & GitHub Actions CI.
* **Next (Empirical Parity with PyWorld4):** Direct ingestion of UN WPP2024 historical single-year cohort/fertility/mortality tables, built-in 1960–2014 data assimilation, and held-out 2015–2023 NRMSD backtest scoring against empirical observations.

## License

Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).
