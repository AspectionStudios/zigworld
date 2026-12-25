const std = @import("std");
const units = @import("units.zig");
const population = @import("population_padded.zig");
const economy = @import("economy.zig");
const resources = @import("resources.zig");
const pollution = @import("pollution.zig");
const agriculture = @import("agriculture.zig");
const finance = @import("finance.zig");
const climate = @import("climate.zig");
const agents = @import("agents.zig");
const empirical = @import("empirical_data.zig");
const assimilation = @import("assimilation.zig");

const Demographics = population.Demographics;
const EconomyEngine = economy.EconomyEngine;
const ResourceEngine = resources.ResourceEngine;
const PollutionEngine = pollution.PollutionEngine;
const AgricultureEngine = agriculture.AgricultureEngine;
const FinanceEngine = finance.FinanceEngine;
const ClimateEngine = climate.ClimateEngine;

pub const SimResult = struct {
    final_pop: f64,
    final_temp: f64,
    final_ic: f64,
    final_sc: f64,
    final_nrfr: f64,
    final_aiph: f64,
    peak_aiph: f64,
    final_ppolx: f64,
};

/// Run a single 103-year Monte Carlo simulation.
/// Accepts an optional reusable `agent_sys` buffer allocated ONCE per worker thread
/// to avoid allocating 280 MB inside the hot Monte Carlo loop.
pub fn runSimulation(prng: *std.Random, agent_sys: ?*agents.AgentSystem) SimResult {
    const calib = @import("calibration.zig").calib;
    const monetary_scale = units.MonetaryScale.MODERN_2025;

    // Generate Hardware-Aligned Curves
    const econ_curves = economy.generateDefaultCurves();
    const rsc_curves = resources.generateDefaultCurves();
    const pol_curves = pollution.generateDefaultCurves();
    const agr_curves = agriculture.generateDefaultCurves();
    const fin_curves = finance.generateDefaultCurves();
    const vitals = population.generateDefaultVitalRates();

    var dem = Demographics.init();
    var econ = EconomyEngine{
        .state = .{
            .industrial_capital = calib.industrial_capital * (0.95 + 0.10 * prng.float(f64)),
            .service_capital = calib.service_capital,
        },
    };
    var rsc = ResourceEngine.init();
    var pol = PollutionEngine.init();
    var agr = AgricultureEngine.init();
    var fin = FinanceEngine.init();
    var clim = ClimateEngine.init(calib.atmospheric_carbon_gtc, calib.temperature_anomaly);

    // Reuse worker-owned agent buffer in-place when agent mode is enabled
    if (agent_sys) |sys| {
        sys.reset();
        for (0..agents.NUM_HOUSEHOLDS) |i| {
            const perturb = 0.9 + 0.2 * prng.float(f32);
            sys.vulnerability[i] *= perturb;
        }
    }

    dem.loadInitialData(calib.init_m, calib.init_f);

    const initial_econ = econ.step(&dem.state.males, &dem.state.females, &econ_curves);
    const initial_bio = units.toBiophysicalInputs(
        units.UsdTrillions.init(initial_econ.industrial_output),
        dem.state.total_pop,
        monetary_scale,
    );
    const initial_rsc_pop = ResourceEngine.calculateEffectivePopulation(&dem.state.males, &dem.state.females, &rsc_curves);
    var last_rsc_out = rsc.step(initial_rsc_pop, initial_bio.iopc_w3_usd.value, 1.0);
    var last_pol_out = pol.step(dem.state.total_pop, last_rsc_out.pcrum, 5.0, 0.9e9, 1.0);
    var last_agr_out = agr.step(
        dem.state.total_pop,
        initial_bio.io_w3_usd.value,
        initial_bio.iopc_w3_usd.value,
        last_pol_out.ppolx,
        1.6e12,
        1.0,
    );
    var last_fin_out = fin.step();
    var peak_aiph: f64 = last_agr_out.aiph;

    for (0..103) |_| {
        last_fin_out = fin.step();
        const u_mult = last_fin_out.unemployment_multiplier;

        const total_pop = dem.state.total_pop;
        const V4 = @Vector(4, f64);
        const v_zero: V4 = @splat(0.0);
        const v_one: V4 = @splat(1.0);
        const v_u_drop: V4 = @splat(1.0 - u_mult);

        var v_labor0: V4 = v_zero;
        var v_labor1: V4 = v_zero;
        var v_food0: V4 = v_zero;
        var v_food1: V4 = v_zero;
        var v_energy0: V4 = v_zero;
        var v_energy1: V4 = v_zero;
        var v_rsc0: V4 = v_zero;
        var v_rsc1: V4 = v_zero;

        var age: usize = 0;
        while (age < 104) : (age += 8) {
            const m0: V4 = dem.state.males[age..][0..4].*;
            const f0: V4 = dem.state.females[age..][0..4].*;
            const m1: V4 = dem.state.males[age + 4 ..][0..4].*;
            const f1: V4 = dem.state.females[age + 4 ..][0..4].*;
            const pop0 = m0 + f0;
            const pop1 = m1 + f1;
            const vul0: V4 = fin_curves.unemployment_vulnerability[age..][0..4].*;
            const vul1: V4 = fin_curves.unemployment_vulnerability[age + 4 ..][0..4].*;
            const eff0 = @max(v_zero, v_one - (v_u_drop * vul0));
            const eff1 = @max(v_zero, v_one - (v_u_drop * vul1));
            const lp0: V4 = econ_curves.labor_participation[age..][0..4].*;
            const lp1: V4 = econ_curves.labor_participation[age + 4 ..][0..4].*;
            const fd0: V4 = agr_curves.food_demand_profile[age..][0..4].*;
            const fd1: V4 = agr_curves.food_demand_profile[age + 4 ..][0..4].*;
            const ed0: V4 = econ_curves.energy_demand_profile[age..][0..4].*;
            const ed1: V4 = econ_curves.energy_demand_profile[age + 4 ..][0..4].*;
            const rp0: V4 = rsc_curves.resource_usage_profile[age..][0..4].*;
            const rp1: V4 = rsc_curves.resource_usage_profile[age + 4 ..][0..4].*;

            v_labor0 += pop0 * (lp0 * eff0);
            v_labor1 += pop1 * (lp1 * eff1);
            v_food0 += pop0 * fd0;
            v_food1 += pop1 * fd1;
            v_energy0 += pop0 * ed0;
            v_energy1 += pop1 * ed1;
            v_rsc0 += pop0 * rp0;
            v_rsc1 += pop1 * rp1;
        }
        const total_labor = @reduce(.Add, v_labor0 + v_labor1);
        const total_food_demand = @reduce(.Add, v_food0 + v_food1);
        var total_energy = @reduce(.Add, v_energy0 + v_energy1);
        const total_rsc_pop = @reduce(.Add, v_rsc0 + v_rsc1);

        if (agent_sys) |sys| {
            const base_e_per_capita = total_energy / @max(1.0, total_pop);
            const agent_results = sys.step(u_mult, base_e_per_capita, clim.state.temperature_anomaly);
            const pop_scaling = total_pop / @as(f64, @floatFromInt(agents.NUM_HOUSEHOLDS));
            total_energy = agent_results.total_energy * pop_scaling;
            const total_savings_trillions = (agent_results.total_savings * pop_scaling) / units.TRILLION;
            econ.state.industrial_capital += total_savings_trillions * 0.01;
        }

        const clim_out = clim.step(total_energy, 1.0);
        econ.state.industrial_capital *= (1.0 - clim_out.damage_fraction);
        agr.state.land_fertility *= (1.0 - clim_out.damage_fraction * 0.1);

        const effective_ic = econ.state.industrial_capital * (1.0 - rsc.state.fcaor);
        const industrial_output_trillions = (@max(0.0, effective_ic) * 0.13184) * (total_labor / 1_000_000_000.0);

        // Atomic typed monetary-to-biophysical conversion (consistent World3 Real USD for both Resources & Agriculture)
        const bio = units.toBiophysicalInputs(
            units.UsdTrillions.init(industrial_output_trillions),
            total_pop,
            monetary_scale,
        );

        last_rsc_out = rsc.step(total_rsc_pop, bio.iopc_w3_usd.value, 1.0);
        last_agr_out = agr.step(
            total_pop,
            bio.io_w3_usd.value,
            bio.iopc_w3_usd.value,
            pol.state.ppolx,
            total_food_demand,
            1.0,
        );
        if (last_agr_out.aiph > peak_aiph) peak_aiph = last_agr_out.aiph;
        econ.updateCapital(industrial_output_trillions, last_agr_out.fioaa, 1.0);
        last_pol_out = pol.step(total_pop, last_rsc_out.pcrum, last_agr_out.aiph, last_agr_out.arable_land, 1.0);

        const food_params = AgricultureEngine.mortalityParams(last_agr_out.food_ratio);
        const v_food_val: V4 = @splat(food_params.value);
        const v_poll_dmg: V4 = @splat(@max(0.0, 1.0 - last_pol_out.lmp));
        const V4f = @Vector(4, f32);
        const V8f = @Vector(8, f32);

        var rm: [104]f32 align(64) = undefined;
        var rf: [104]f32 align(64) = undefined;
        var sm0_surv: f64 = 1.0;
        var sf0_surv: f64 = 1.0;
        var sm103_surv: f64 = 1.0;
        var sf103_surv: f64 = 1.0;

        var m_age: usize = 0;
        if (food_params.is_famine) {
            while (m_age < 104) : (m_age += 8) {
                const av0 = @max(v_zero, @as(V4, agr_curves.starvation_vulnerability[m_age..][0..4].*));
                const av1 = @max(v_zero, @as(V4, agr_curves.starvation_vulnerability[m_age + 4 ..][0..4].*));
                const pv0 = @max(v_zero, @as(V4, pol_curves.vulnerability_profile[m_age..][0..4].*));
                const pv1 = @max(v_zero, @as(V4, pol_curves.vulnerability_profile[m_age + 4 ..][0..4].*));
                const cm0 = @max(v_one, v_one + av0 * v_food_val) * @max(v_one, v_one + pv0 * v_poll_dmg);
                const cm1 = @max(v_one, v_one + av1 * v_food_val) * @max(v_one, v_one + pv1 * v_poll_dmg);
                const bm0: V4 = vitals.base_mort_m[m_age..][0..4].*;
                const bm1: V4 = vitals.base_mort_m[m_age + 4 ..][0..4].*;
                const bf0: V4 = vitals.base_mort_f[m_age..][0..4].*;
                const bf1: V4 = vitals.base_mort_f[m_age + 4 ..][0..4].*;
                const sm0_d = v_one - @min(v_one, @max(v_zero, bm0 * cm0));
                const sm1_d = v_one - @min(v_one, @max(v_zero, bm1 * cm1));
                const sf0_d = v_one - @min(v_one, @max(v_zero, bf0 * cm0));
                const sf1_d = v_one - @min(v_one, @max(v_zero, bf1 * cm1));
                if (m_age == 0) {
                    sm0_surv = sm0_d[0];
                    sf0_surv = sf0_d[0];
                } else if (m_age == 96) {
                    sm103_surv = sm1_d[3];
                    sf103_surv = sf1_d[3];
                }
                const sm8: V8f = std.simd.join(@as(V4f, @floatCast(sm0_d)), @as(V4f, @floatCast(sm1_d)));
                const sf8: V8f = std.simd.join(@as(V4f, @floatCast(sf0_d)), @as(V4f, @floatCast(sf1_d)));
                rm[m_age..][0..8].* = @sqrt(sm8);
                rf[m_age..][0..8].* = @sqrt(sf8);
            }
        } else {
            while (m_age < 104) : (m_age += 8) {
                const pv0 = @max(v_zero, @as(V4, pol_curves.vulnerability_profile[m_age..][0..4].*));
                const pv1 = @max(v_zero, @as(V4, pol_curves.vulnerability_profile[m_age + 4 ..][0..4].*));
                const cm0 = v_food_val * @max(v_one, v_one + pv0 * v_poll_dmg);
                const cm1 = v_food_val * @max(v_one, v_one + pv1 * v_poll_dmg);
                const bm0: V4 = vitals.base_mort_m[m_age..][0..4].*;
                const bm1: V4 = vitals.base_mort_m[m_age + 4 ..][0..4].*;
                const bf0: V4 = vitals.base_mort_f[m_age..][0..4].*;
                const bf1: V4 = vitals.base_mort_f[m_age + 4 ..][0..4].*;
                const sm0_d = v_one - @min(v_one, @max(v_zero, bm0 * cm0));
                const sm1_d = v_one - @min(v_one, @max(v_zero, bm1 * cm1));
                const sf0_d = v_one - @min(v_one, @max(v_zero, bf0 * cm0));
                const sf1_d = v_one - @min(v_one, @max(v_zero, bf1 * cm1));
                if (m_age == 0) {
                    sm0_surv = sm0_d[0];
                    sf0_surv = sf0_d[0];
                } else if (m_age == 96) {
                    sm103_surv = sm1_d[3];
                    sf103_surv = sf1_d[3];
                }
                const sm8: V8f = std.simd.join(@as(V4f, @floatCast(sm0_d)), @as(V4f, @floatCast(sm1_d)));
                const sf8: V8f = std.simd.join(@as(V4f, @floatCast(sf0_d)), @as(V4f, @floatCast(sf1_d)));
                rm[m_age..][0..8].* = @sqrt(sm8);
                rf[m_age..][0..8].* = @sqrt(sf8);
            }
        }

        dem.stepWithRootSurvivalPtr(&vitals.asfr, &rm, &rf, sm0_surv, sf0_surv, sm103_surv, sf103_surv, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);
    }

    // Prevent DCE
    std.mem.doNotOptimizeAway(&dem.state);

    return SimResult{
        .final_pop = dem.state.total_pop,
        .final_temp = clim.state.temperature_anomaly,
        .final_ic = econ.state.industrial_capital,
        .final_sc = econ.state.service_capital,
        .final_nrfr = last_rsc_out.nrfr,
        .final_aiph = last_agr_out.aiph,
        .peak_aiph = peak_aiph,
        .final_ppolx = last_pol_out.ppolx,
    };
}

const WorkerResult = struct {
    sum_pop: f64 = 0.0,
    sum_temp: f64 = 0.0,
    sum_ic: f64 = 0.0,
    sum_sc: f64 = 0.0,
    sum_nrfr: f64 = 0.0,
};

fn worker(runs: usize, seed: u64, use_agents: bool, out: *WorkerResult) void {
    var prng_engine = std.Random.DefaultPrng.init(seed);
    var random = prng_engine.random();

    // Allocate AT MOST ONE AgentSystem per worker thread (eliminates 280 MB/run heap churn)
    var agent_sys: ?*agents.AgentSystem = null;
    if (use_agents) {
        agent_sys = agents.AgentSystem.initHeap() catch @panic("OOM allocating per-thread AgentSystem");
    }
    defer if (agent_sys) |sys| sys.deinit();

    var acc = WorkerResult{};
    for (0..runs) |_| {
        const res = runSimulation(&random, agent_sys);
        acc.sum_pop += res.final_pop;
        acc.sum_temp += res.final_temp;
        acc.sum_ic += res.final_ic;
        acc.sum_sc += res.final_sc;
        acc.sum_nrfr += res.final_nrfr;
    }
    out.* = acc;
}

// ============================================================================
// PLANETARY CALIBRATED MONTE CARLO ENSEMBLE (LOCK-FREE MULTI-THREADED P10/P50/P90)
// ============================================================================

pub const PercentileSummary = struct {
    p10: f64,
    p50: f64,
    p90: f64,
};

pub const PlanetaryEnsembleConfig = struct {
    runs: usize = 1000,
    origin_year: u16 = 2023,
    horizon: u16 = 30,
    policy: assimilation.PolicyScenario = assimilation.PolicyScenario.baseline_bau,
    enable_finance: bool = false,
    seed: u64 = 20260405,
    max_threads: usize = 0, // 0 => auto CPU count
};

pub const PlanetarySample = struct {
    pop: f64,
    io_const_usd: f64,
    so_const_usd: f64,
    fpc_kcal: f64,
    co2_above_280_ppm: f64,
    fossil_twh: f64,
    temperature_anomaly: f64,
    food_ratio: f64,
    fcaor: f64,
};

pub const PlanetaryEnsembleResult = struct {
    runs: usize,
    origin_year: u16,
    horizon: u16,
    target_year: u16,
    pop: PercentileSummary,
    io_const_usd: PercentileSummary,
    so_const_usd: PercentileSummary,
    fpc_kcal: PercentileSummary,
    co2_above_280_ppm: PercentileSummary,
    fossil_twh: PercentileSummary,
    temperature_anomaly: PercentileSummary,
    food_ratio: PercentileSummary,
    fcaor: PercentileSummary,
};

inline fn splitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

inline fn normalClamped(rng: *std.Random) f64 {
    const r1 = @max(1.0e-12, rng.float(f64));
    const r2 = rng.float(f64);
    const z = @sqrt(-2.0 * @log(r1)) * @cos(2.0 * std.math.pi * r2);
    if (!std.math.isFinite(z)) return 0.0;
    return @max(-3.0, @min(3.0, z));
}

inline fn finiteOrZero(v: f64) f64 {
    return if (std.math.isFinite(v)) v else 0.0;
}

/// Run one stochastic planetary trajectory from a pre-assimilated stack-POD `base_planet`.
/// Zero heap allocations; applies calibrated parametric TFP/climate/demographic uncertainty
/// plus annual harvest, mortality, and productivity shock perturbations.
pub fn runPlanetarySimulation(
    base_planet: *const assimilation.PlanetaryAssimilatedState,
    horizon: u16,
    policy: assimilation.PolicyScenario,
    run_seed: u64,
) PlanetarySample {
    std.debug.assert(horizon >= 1);
    var prng = std.Random.DefaultPrng.init(run_seed);
    var rng = prng.random();

    var planet = base_planet.*;

    // 1. Calibrated initial structural/parametric uncertainty (TFP, climate, demographics)
    planet.g_a_io = @max(-0.03, @min(0.05, planet.g_a_io + 0.004 * normalClamped(&rng)));
    planet.g_a_so = @max(-0.03, @min(0.05, planet.g_a_so + 0.004 * normalClamped(&rng)));
    planet.g_agr_tfp = @max(-0.02, @min(0.04, planet.g_agr_tfp + 0.003 * normalClamped(&rng)));
    planet.alpha_c = @max(0.00002, @min(0.00025, planet.alpha_c * @exp(0.08 * normalClamped(&rng))));
    planet.lambda_c = @max(0.002, @min(0.03, planet.lambda_c * @exp(0.12 * normalClamped(&rng))));
    planet.assim.d_tfr = @max(-0.08, @min(0.04, planet.assim.d_tfr + 0.005 * normalClamped(&rng)));
    planet.assim.d_mort_alpha = @max(-0.06, @min(0.04, planet.assim.d_mort_alpha + 0.004 * normalClamped(&rng)));

    var pt: assimilation.PlanetaryPoint = undefined;
    for (0..horizon) |_| {
        // 2. Annual stochastic macro, harvest, and mortality shock perturbations
        const tfp_shock_io = 0.008 * normalClamped(&rng);
        const tfp_shock_so = 0.008 * normalClamped(&rng);
        planet.log_a_io = @max(planet.log_a_io_origin - 6.0, @min(planet.log_a_io_origin + 6.0, planet.log_a_io + tfp_shock_io));
        planet.log_a_so = @max(planet.log_a_so_origin - 6.0, @min(planet.log_a_so_origin + 6.0, planet.log_a_so + tfp_shock_so));

        const shock_food = @max(0.65, @min(1.35, @exp(0.035 * normalClamped(&rng))));
        var shock_mort = @max(0.85, @min(2.5, @exp(0.015 * normalClamped(&rng))));
        // 1.5%/yr rare acute pandemic/mortality tail pulse
        if (rng.float(f64) < 0.015) {
            shock_mort *= 1.10 + 0.25 * rng.float(f64);
        }

        pt = planet.stepWithPolicy(policy, shock_food, shock_mort);
    }

    return .{
        .pop = finiteOrZero(pt.pop),
        .io_const_usd = finiteOrZero(pt.io_const_usd),
        .so_const_usd = finiteOrZero(pt.so_const_usd),
        .fpc_kcal = finiteOrZero(pt.fpc_kcal),
        .co2_above_280_ppm = finiteOrZero(pt.co2_above_280_ppm),
        .fossil_twh = finiteOrZero(pt.fossil_twh),
        .temperature_anomaly = finiteOrZero(pt.temperature_anomaly),
        .food_ratio = finiteOrZero(pt.food_ratio),
        .fcaor = finiteOrZero(pt.fcaor),
    };
}

fn planetaryWorker(
    base_planet: *const assimilation.PlanetaryAssimilatedState,
    horizon: u16,
    policy: assimilation.PolicyScenario,
    base_seed: u64,
    start_idx: usize,
    out_slice: []PlanetarySample,
) void {
    for (out_slice, 0..) |*slot, offset| {
        const run_idx: u64 = @intCast(start_idx + offset);
        const run_seed = splitMix64(base_seed ^ (run_idx *% 0x9e3779b97f4a7c15));
        slot.* = runPlanetarySimulation(base_planet, horizon, policy, run_seed);
    }
}

fn percentileSorted(sorted: []const f64, q: f64) f64 {
    if (sorted.len == 0) return 0.0;
    if (sorted.len == 1) return sorted[0];
    const pos = q * @as(f64, @floatFromInt(sorted.len - 1));
    const lo: usize = @intFromFloat(@floor(pos));
    const hi: usize = @min(sorted.len - 1, lo + 1);
    const frac = pos - @as(f64, @floatFromInt(lo));
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

fn summarizeMetric(samples: []const PlanetarySample, scratch: []f64, comptime field_name: []const u8) PercentileSummary {
    for (samples, 0..) |s, i| {
        scratch[i] = @field(s, field_name);
    }
    std.mem.sort(f64, scratch, {}, std.sort.asc(f64));
    return .{
        .p10 = percentileSorted(scratch, 0.10),
        .p50 = percentileSorted(scratch, 0.50),
        .p90 = percentileSorted(scratch, 0.90),
    };
}

/// Run a multi-threaded, lock-free, deterministic calibrated planetary Monte Carlo ensemble
/// reporting exact P10 / P50 / P90 percentiles across all 9 planetary metrics.
pub fn runPlanetaryEnsemble(
    allocator: std.mem.Allocator,
    ds: *const empirical.EmpiricalDataset,
    cfg: PlanetaryEnsembleConfig,
) !PlanetaryEnsembleResult {
    std.debug.assert(cfg.runs >= 1);
    std.debug.assert(cfg.horizon >= 1 and cfg.horizon <= 200);
    std.debug.assert(cfg.origin_year >= empirical.EMP_START_YEAR and cfg.origin_year <= empirical.EMP_END_YEAR);

    const base_planet = assimilation.PlanetaryAssimilatedState.assimilate(ds, .{
        .origin_year = cfg.origin_year,
        .spinup_years = 20,
        .enable_finance = cfg.enable_finance,
    });

    const samples = try allocator.alloc(PlanetarySample, cfg.runs);
    defer allocator.free(samples);

    const detected_cpus = if (cfg.max_threads > 0) cfg.max_threads else (std.Thread.getCpuCount() catch 1);
    const thread_count = @max(@as(usize, 1), @min(cfg.runs, detected_cpus));

    if (thread_count == 1) {
        planetaryWorker(&base_planet, cfg.horizon, cfg.policy, cfg.seed, 0, samples);
    } else {
        const threads = try allocator.alloc(std.Thread, thread_count);
        defer allocator.free(threads);

        const base_chunk = cfg.runs / thread_count;
        const remainder = cfg.runs % thread_count;
        var start: usize = 0;
        var spawned: usize = 0;
        errdefer {
            for (0..spawned) |j| threads[j].join();
        }
        for (0..thread_count) |i| {
            const count = base_chunk + (if (i < remainder) @as(usize, 1) else @as(usize, 0));
            threads[i] = try std.Thread.spawn(.{}, planetaryWorker, .{
                &base_planet,
                cfg.horizon,
                cfg.policy,
                cfg.seed,
                start,
                samples[start .. start + count],
            });
            spawned += 1;
            start += count;
        }
        for (0..thread_count) |i| {
            threads[i].join();
        }
    }

    const scratch = try allocator.alloc(f64, cfg.runs);
    defer allocator.free(scratch);

    return .{
        .runs = cfg.runs,
        .origin_year = cfg.origin_year,
        .horizon = cfg.horizon,
        .target_year = cfg.origin_year + cfg.horizon,
        .pop = summarizeMetric(samples, scratch, "pop"),
        .io_const_usd = summarizeMetric(samples, scratch, "io_const_usd"),
        .so_const_usd = summarizeMetric(samples, scratch, "so_const_usd"),
        .fpc_kcal = summarizeMetric(samples, scratch, "fpc_kcal"),
        .co2_above_280_ppm = summarizeMetric(samples, scratch, "co2_above_280_ppm"),
        .fossil_twh = summarizeMetric(samples, scratch, "fossil_twh"),
        .temperature_anomaly = summarizeMetric(samples, scratch, "temperature_anomaly"),
        .food_ratio = summarizeMetric(samples, scratch, "food_ratio"),
        .fcaor = summarizeMetric(samples, scratch, "fcaor"),
    };
}

pub fn writePlanetaryEnsembleJson(
    writer: anytype,
    ens: PlanetaryEnsembleResult,
    scenario_name: []const u8,
    enable_finance: bool,
    seed: u64,
    elapsed_s: f64,
) !void {
    try writer.print(
        \\{{
        \\  "mode": "planetary",
        \\  "runs": {d},
        \\  "origin_year": {d},
        \\  "horizon": {d},
        \\  "target_year": {d},
        \\  "scenario": "{s}",
        \\  "finance_enabled": {s},
        \\  "seed": {d},
        \\  "elapsed_seconds": {d:.6},
        \\  "metrics": {{
        \\
    , .{
        ens.runs,
        ens.origin_year,
        ens.horizon,
        ens.target_year,
        scenario_name,
        if (enable_finance) "true" else "false",
        seed,
        finiteOrZero(elapsed_s),
    });
    try writer.print(
        \\    "pop": {{ "p10": {d:.2}, "p50": {d:.2}, "p90": {d:.2} }},
        \\    "io_const_usd": {{ "p10": {d:.2}, "p50": {d:.2}, "p90": {d:.2} }},
        \\    "so_const_usd": {{ "p10": {d:.2}, "p50": {d:.2}, "p90": {d:.2} }},
        \\    "fpc_kcal": {{ "p10": {d:.4}, "p50": {d:.4}, "p90": {d:.4} }},
        \\    "co2_above_280_ppm": {{ "p10": {d:.6}, "p50": {d:.6}, "p90": {d:.6} }},
        \\    "fossil_twh": {{ "p10": {d:.4}, "p50": {d:.4}, "p90": {d:.4} }},
        \\    "temperature_anomaly": {{ "p10": {d:.6}, "p50": {d:.6}, "p90": {d:.6} }},
        \\    "food_ratio": {{ "p10": {d:.6}, "p50": {d:.6}, "p90": {d:.6} }},
        \\    "fcaor": {{ "p10": {d:.6}, "p50": {d:.6}, "p90": {d:.6} }}
        \\  }}
        \\}}
        \\
    , .{
        ens.pop.p10,
        ens.pop.p50,
        ens.pop.p90,
        ens.io_const_usd.p10,
        ens.io_const_usd.p50,
        ens.io_const_usd.p90,
        ens.so_const_usd.p10,
        ens.so_const_usd.p50,
        ens.so_const_usd.p90,
        ens.fpc_kcal.p10,
        ens.fpc_kcal.p50,
        ens.fpc_kcal.p90,
        ens.co2_above_280_ppm.p10,
        ens.co2_above_280_ppm.p50,
        ens.co2_above_280_ppm.p90,
        ens.fossil_twh.p10,
        ens.fossil_twh.p50,
        ens.fossil_twh.p90,
        ens.temperature_anomaly.p10,
        ens.temperature_anomaly.p50,
        ens.temperature_anomaly.p90,
        ens.food_ratio.p10,
        ens.food_ratio.p50,
        ens.food_ratio.p90,
        ens.fcaor.p10,
        ens.fcaor.p50,
        ens.fcaor.p90,
    });
}

fn printUsage(writer: anytype) !void {
    try writer.print(
        \\Usage: monte_carlo [OPTIONS]
        \\
        \\Modes:
        \\  (default)             Multi-core 5-sector standalone Monte Carlo (10,000 runs)
        \\  --agents              10M Spatial Agents mode (default: 8 runs)
        \\  --planetary           Calibrated PlanetaryAssimilatedState ensemble reporting P10/P50/P90
        \\
        \\Options:
        \\  --runs <N>            Number of Monte Carlo trajectories (>= 1)
        \\  --origin <yr>         Assimilation origin year (--planetary, default: 2023, valid: 1960..2026)
        \\  --horizon <yrs>       Forecast horizon in years (--planetary, default: 30, valid: 1..200)
        \\  --scenario <name>     Policy preset (--planetary, default: baseline_bau):
        \\                          baseline_bau, green_transition, demographic_education,
        \\                          circular_agriculture, combined_sustainability
        \\  --finance             Enable endogenous FinanceEngine coupling (--planetary)
        \\  --seed <u64>          Deterministic PRNG seed override (--planetary)
        \\  --json                Emit machine-readable JSON output (--planetary)
        \\  --help, -h            Show this help message and exit
        \\
    , .{});
}

fn failCli(comptime fmt: []const u8, args: anytype) noreturn {
    const stderr = std.io.getStdErr().writer();
    stderr.print("Error: " ++ fmt ++ "\nRun with --help for usage.\n", args) catch {};
    std.process.exit(1);
}

pub fn main() !void {
    const stdout = std.io.getStdOut().writer();

    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const allocator = gpa.allocator();
    defer _ = gpa.deinit();

    var use_agents = false;
    var use_planetary = false;
    var saw_planetary_opt = false;
    var saw_runs = false;
    var total_runs: usize = 10_000;
    var origin_year: u16 = 2023;
    var horizon: u16 = 30;
    var scenario_name: []const u8 = "baseline_bau";
    var policy = assimilation.PolicyScenario.baseline_bau;
    var enable_finance = false;
    var emit_json = false;
    var seed_override: ?u64 = null;

    var arg_it = try std.process.argsWithAllocator(allocator);
    defer arg_it.deinit();
    _ = arg_it.skip();
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try printUsage(stdout);
            return;
        } else if (std.mem.eql(u8, arg, "--agents")) {
            use_agents = true;
            if (!saw_runs) total_runs = 8;
        } else if (std.mem.eql(u8, arg, "--planetary")) {
            use_planetary = true;
            if (!saw_runs) total_runs = 1000;
        } else if (std.mem.eql(u8, arg, "--runs")) {
            const val = arg_it.next() orelse failCli("missing value for --runs (expected integer >= 1)", .{});
            const parsed = std.fmt.parseInt(usize, val, 10) catch failCli("invalid --runs '{s}' (expected integer >= 1)", .{val});
            if (parsed == 0) failCli("--runs must be >= 1", .{});
            total_runs = parsed;
            saw_runs = true;
        } else if (std.mem.eql(u8, arg, "--origin")) {
            saw_planetary_opt = true;
            const val = arg_it.next() orelse failCli("missing value for --origin (expected 1960..2026)", .{});
            const parsed = std.fmt.parseInt(u16, val, 10) catch failCli("invalid --origin '{s}' (expected integer 1960..2026)", .{val});
            if (parsed < empirical.EMP_START_YEAR or parsed > empirical.EMP_END_YEAR) {
                failCli("--origin {d} out of range (valid: {d}..{d})", .{ parsed, empirical.EMP_START_YEAR, empirical.EMP_END_YEAR });
            }
            origin_year = parsed;
        } else if (std.mem.eql(u8, arg, "--horizon")) {
            saw_planetary_opt = true;
            const val = arg_it.next() orelse failCli("missing value for --horizon (expected 1..200)", .{});
            const parsed = std.fmt.parseInt(u16, val, 10) catch failCli("invalid --horizon '{s}' (expected integer 1..200)", .{val});
            if (parsed < 1 or parsed > 200) failCli("--horizon {d} out of range (valid: 1..200)", .{parsed});
            horizon = parsed;
        } else if (std.mem.eql(u8, arg, "--scenario")) {
            saw_planetary_opt = true;
            const val = arg_it.next() orelse failCli("missing value for --scenario", .{});
            const pol = assimilation.PolicyScenario.fromName(val) orelse failCli(
                "unknown --scenario '{s}' (valid: baseline_bau, green_transition, demographic_education, circular_agriculture, combined_sustainability)",
                .{val},
            );
            scenario_name = assimilation.PolicyScenario.canonicalName(val).?;
            policy = pol;
        } else if (std.mem.eql(u8, arg, "--finance")) {
            saw_planetary_opt = true;
            enable_finance = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            saw_planetary_opt = true;
            emit_json = true;
        } else if (std.mem.eql(u8, arg, "--seed")) {
            saw_planetary_opt = true;
            const val = arg_it.next() orelse failCli("missing value for --seed (expected u64)", .{});
            seed_override = std.fmt.parseInt(u64, val, 10) catch failCli("invalid --seed '{s}' (expected unsigned 64-bit integer)", .{val});
        } else {
            failCli("unknown argument '{s}'", .{arg});
        }
    }

    if (use_agents and use_planetary) {
        failCli("--agents and --planetary cannot be combined", .{});
    }
    if (saw_planetary_opt and !use_planetary) {
        failCli("planetary options (--origin/--horizon/--scenario/--finance/--json/--seed) require --planetary", .{});
    }

    if (use_planetary) {
        const ds = try empirical.EmpiricalDataset.load(allocator);
        defer ds.deinit(allocator);

        const seed = seed_override orelse @as(u64, @intCast(@max(0, std.time.timestamp())));
        var timer = try std.time.Timer.start();
        const ens = try runPlanetaryEnsemble(allocator, ds, .{
            .runs = total_runs,
            .origin_year = origin_year,
            .horizon = horizon,
            .policy = policy,
            .enable_finance = enable_finance,
            .seed = seed,
        });
        const elapsed_s = @as(f64, @floatFromInt(timer.read())) / 1_000_000_000.0;

        if (emit_json) {
            try writePlanetaryEnsembleJson(stdout, ens, scenario_name, enable_finance, seed, elapsed_s);
        } else {
            try stdout.print("=== Zigworld Planetary Calibrated Monte Carlo Ensemble ===\n", .{});
            try stdout.print("Runs: {d} | Origin: {d} | Horizon: {d} yr (Target: {d}) | Scenario: {s} | Finance: {s} | Time: {d:.3} s\n\n", .{
                ens.runs,
                ens.origin_year,
                ens.horizon,
                ens.target_year,
                scenario_name,
                if (enable_finance) "ON" else "OFF",
                elapsed_s,
            });
            try stdout.print("Metric               |           P10 |           P50 |           P90\n", .{});
            try stdout.print("---------------------+---------------+---------------+--------------\n", .{});
            try stdout.print("pop (Billion)        | {d:13.4} | {d:13.4} | {d:13.4}\n", .{ ens.pop.p10 / 1e9, ens.pop.p50 / 1e9, ens.pop.p90 / 1e9 });
            try stdout.print("io_const_usd ($T)    | {d:13.4} | {d:13.4} | {d:13.4}\n", .{ ens.io_const_usd.p10 / 1e12, ens.io_const_usd.p50 / 1e12, ens.io_const_usd.p90 / 1e12 });
            try stdout.print("so_const_usd ($T)    | {d:13.4} | {d:13.4} | {d:13.4}\n", .{ ens.so_const_usd.p10 / 1e12, ens.so_const_usd.p50 / 1e12, ens.so_const_usd.p90 / 1e12 });
            try stdout.print("fpc_kcal (kcal/d)    | {d:13.2} | {d:13.2} | {d:13.2}\n", .{ ens.fpc_kcal.p10, ens.fpc_kcal.p50, ens.fpc_kcal.p90 });
            try stdout.print("co2_above_280 (ppm)  | {d:13.2} | {d:13.2} | {d:13.2}\n", .{ ens.co2_above_280_ppm.p10, ens.co2_above_280_ppm.p50, ens.co2_above_280_ppm.p90 });
            try stdout.print("fossil_twh (TWh/yr)  | {d:13.1} | {d:13.1} | {d:13.1}\n", .{ ens.fossil_twh.p10, ens.fossil_twh.p50, ens.fossil_twh.p90 });
            try stdout.print("temp_anomaly (deg C) | {d:13.4} | {d:13.4} | {d:13.4}\n", .{ ens.temperature_anomaly.p10, ens.temperature_anomaly.p50, ens.temperature_anomaly.p90 });
            try stdout.print("food_ratio           | {d:13.4} | {d:13.4} | {d:13.4}\n", .{ ens.food_ratio.p10, ens.food_ratio.p50, ens.food_ratio.p90 });
            try stdout.print("fcaor                | {d:13.4} | {d:13.4} | {d:13.4}\n", .{ ens.fcaor.p10, ens.fcaor.p50, ens.fcaor.p90 });
        }
        return;
    }

    const detected_cpus = std.Thread.getCpuCount() catch 1;
    const cpu_count = @max(@as(usize, 1), @min(total_runs, detected_cpus));
    try stdout.print("=== Zigworld Massive Monte Carlo ===\n", .{});
    try stdout.print("Detected CPU cores: {d} | Mode: {s}\n", .{
        cpu_count,
        if (use_agents) "10M Spatial Agents (1 buffer/thread)" else "Zero-Heap Macro 5-Sector",
    });

    const runs_per_thread = total_runs / cpu_count;
    const remaining_runs = total_runs % cpu_count;

    try stdout.print("Starting {d} runs across {d} threads...\n", .{ total_runs, cpu_count });

    const threads = try allocator.alloc(std.Thread, cpu_count);
    defer allocator.free(threads);

    const results = try allocator.alloc(WorkerResult, cpu_count);
    defer allocator.free(results);

    var timer = try std.time.Timer.start();
    var seed_prng = std.Random.DefaultPrng.init(@as(u64, @intCast(@max(0, std.time.timestamp()))));

    for (0..cpu_count) |i| {
        const runs = if (i == cpu_count - 1) runs_per_thread + remaining_runs else runs_per_thread;
        results[i] = .{};
        threads[i] = try std.Thread.spawn(.{}, worker, .{ runs, seed_prng.random().int(u64), use_agents, &results[i] });
    }

    var total = WorkerResult{};
    for (0..cpu_count) |i| {
        threads[i].join();
        total.sum_pop += results[i].sum_pop;
        total.sum_temp += results[i].sum_temp;
        total.sum_ic += results[i].sum_ic;
        total.sum_sc += results[i].sum_sc;
        total.sum_nrfr += results[i].sum_nrfr;
    }

    const elapsed_ns = timer.read();
    const elapsed_s = @as(f64, @floatFromInt(elapsed_ns)) / 1_000_000_000.0;
    const n_f: f64 = @floatFromInt(total_runs);

    try stdout.print("\n=== Results ===\n", .{});
    try stdout.print("Total execution time: {d:.3} s\n", .{elapsed_s});
    try stdout.print("Average time per simulation: {d:.2} us\n", .{(elapsed_s * 1_000_000.0) / n_f});
    try stdout.print("Average Final Population: {d:.2} million\n", .{(total.sum_pop / n_f) / 1_000_000.0});
    try stdout.print("Average Final Temperature Anomaly: +{d:.2} C\n", .{total.sum_temp / n_f});
    try stdout.print("Average Final Industrial Capital: ${d:.2} Trillion\n", .{total.sum_ic / n_f});
    try stdout.print("Average Final Service Capital:    ${d:.2} Trillion\n", .{total.sum_sc / n_f});
    try stdout.print("Average Final Resource Fraction (NRFR): {d:.4}\n", .{total.sum_nrfr / n_f});
}

test "monte_carlo: single simulation depletes resources, evolves capital, and avoids unit collapse" {
    var prng_engine = std.Random.DefaultPrng.init(42);
    var rng = prng_engine.random();
    const res = runSimulation(&rng, null);

    try std.testing.expect(!std.math.isNan(res.final_pop) and res.final_pop > 1.0e9);
    try std.testing.expect(!std.math.isNan(res.final_temp));
    // Resources deplete meaningfully over 103 years
    try std.testing.expect(res.final_nrfr < 0.80);
    // Service capital actually evolved (not frozen at Year-0 calib.service_capital)
    try std.testing.expect(@abs(res.final_sc - @import("calibration.zig").calib.service_capital) > 1.0);
    // Agriculture receives real mid-century capital rather than collapsing to $0.10/ha
    try std.testing.expect(res.peak_aiph > 50.0);
    // No half-deflation pollution explosion
    try std.testing.expect(res.final_ppolx < 50.0);
}

fn expectOrderedFinite(p: PercentileSummary) !void {
    try std.testing.expect(std.math.isFinite(p.p10));
    try std.testing.expect(std.math.isFinite(p.p50));
    try std.testing.expect(std.math.isFinite(p.p90));
    try std.testing.expect(p.p10 <= p.p50);
    try std.testing.expect(p.p50 <= p.p90);
}

test "monte_carlo: planetary ensemble determinism, finiteness, and P10 <= P50 <= P90 ordering" {
    const ds = try empirical.EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    const cfg_1t = PlanetaryEnsembleConfig{
        .runs = 64,
        .origin_year = 2023,
        .horizon = 25,
        .policy = assimilation.PolicyScenario.combined_sustainability,
        .enable_finance = true,
        .seed = 123456789,
        .max_threads = 1,
    };
    const cfg_mt = PlanetaryEnsembleConfig{
        .runs = 64,
        .origin_year = 2023,
        .horizon = 25,
        .policy = assimilation.PolicyScenario.combined_sustainability,
        .enable_finance = true,
        .seed = 123456789,
        .max_threads = 4,
    };

    const a = try runPlanetaryEnsemble(std.testing.allocator, ds, cfg_1t);
    const b = try runPlanetaryEnsemble(std.testing.allocator, ds, cfg_mt);

    // Exact bit-identical determinism regardless of thread count
    try std.testing.expectEqual(a.pop, b.pop);
    try std.testing.expectEqual(a.io_const_usd, b.io_const_usd);
    try std.testing.expectEqual(a.so_const_usd, b.so_const_usd);
    try std.testing.expectEqual(a.fpc_kcal, b.fpc_kcal);
    try std.testing.expectEqual(a.co2_above_280_ppm, b.co2_above_280_ppm);
    try std.testing.expectEqual(a.fossil_twh, b.fossil_twh);
    try std.testing.expectEqual(a.temperature_anomaly, b.temperature_anomaly);
    try std.testing.expectEqual(a.food_ratio, b.food_ratio);
    try std.testing.expectEqual(a.fcaor, b.fcaor);

    // Finiteness & P10 <= P50 <= P90 across all 9 metrics
    try expectOrderedFinite(a.pop);
    try expectOrderedFinite(a.io_const_usd);
    try expectOrderedFinite(a.so_const_usd);
    try expectOrderedFinite(a.fpc_kcal);
    try expectOrderedFinite(a.co2_above_280_ppm);
    try expectOrderedFinite(a.fossil_twh);
    try expectOrderedFinite(a.temperature_anomaly);
    try expectOrderedFinite(a.food_ratio);
    try expectOrderedFinite(a.fcaor);

    // Non-degenerate physical spread and realistic magnitudes
    try std.testing.expect(a.pop.p10 > 5.0e9 and a.pop.p90 < 14.0e9);
    try std.testing.expect(a.pop.p90 > a.pop.p10);
    try std.testing.expect(a.io_const_usd.p90 > a.io_const_usd.p10);
    try std.testing.expect(a.co2_above_280_ppm.p90 > a.co2_above_280_ppm.p10);
    try std.testing.expect(a.fcaor.p10 >= 0.05 and a.fcaor.p90 <= 1.0);
}

test "monte_carlo: percentileSorted boundary cases and linear interpolation" {
    try std.testing.expectEqual(@as(f64, 0.0), percentileSorted(&[_]f64{}, 0.50));
    try std.testing.expectEqual(@as(f64, 42.0), percentileSorted(&[_]f64{42.0}, 0.10));
    try std.testing.expectEqual(@as(f64, 42.0), percentileSorted(&[_]f64{42.0}, 0.90));

    const vals = [_]f64{ 10.0, 20.0, 30.0, 40.0, 50.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 14.0), percentileSorted(&vals, 0.10), 1.0e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 30.0), percentileSorted(&vals, 0.50), 1.0e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 46.0), percentileSorted(&vals, 0.90), 1.0e-12);
}

test "monte_carlo: planetary ensemble policy differentiation across BAU vs sustainability scenarios" {
    const ds = try empirical.EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    const bau = try runPlanetaryEnsemble(std.testing.allocator, ds, .{
        .runs = 24,
        .origin_year = 2023,
        .horizon = 60,
        .policy = assimilation.PolicyScenario.baseline_bau,
        .enable_finance = false,
        .seed = 20260405,
        .max_threads = 2,
    });
    const green = try runPlanetaryEnsemble(std.testing.allocator, ds, .{
        .runs = 24,
        .origin_year = 2023,
        .horizon = 60,
        .policy = assimilation.PolicyScenario.green_transition,
        .enable_finance = false,
        .seed = 20260405,
        .max_threads = 2,
    });
    const circ = try runPlanetaryEnsemble(std.testing.allocator, ds, .{
        .runs = 24,
        .origin_year = 2023,
        .horizon = 60,
        .policy = assimilation.PolicyScenario.circular_agriculture,
        .enable_finance = false,
        .seed = 20260405,
        .max_threads = 2,
    });

    try std.testing.expect(green.co2_above_280_ppm.p50 < bau.co2_above_280_ppm.p50 - 20.0);
    try std.testing.expect(green.temperature_anomaly.p50 < bau.temperature_anomaly.p50 - 0.15);
    try std.testing.expect(circ.food_ratio.p50 > bau.food_ratio.p50 + 0.10);
}

test "monte_carlo: writePlanetaryEnsembleJson emits valid parseable JSON with all 9 metrics" {
    const ds = try empirical.EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    const ens = try runPlanetaryEnsemble(std.testing.allocator, ds, .{
        .runs = 16,
        .origin_year = 2023,
        .horizon = 15,
        .policy = assimilation.PolicyScenario.combined_sustainability,
        .enable_finance = true,
        .seed = 777,
        .max_threads = 2,
    });

    var buf = std.ArrayList(u8).init(std.testing.allocator);
    defer buf.deinit();
    try writePlanetaryEnsembleJson(buf.writer(), ens, "combined_sustainability", true, 777, 0.123456);

    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, buf.items, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqualStrings("planetary", obj.get("mode").?.string);
    try std.testing.expectEqual(@as(i64, 16), obj.get("runs").?.integer);
    try std.testing.expectEqual(@as(i64, 2038), obj.get("target_year").?.integer);
    try std.testing.expectEqual(true, obj.get("finance_enabled").?.bool);

    const metrics = obj.get("metrics").?.object;
    const keys = [_][]const u8{
        "pop",               "io_const_usd", "so_const_usd",        "fpc_kcal",
        "co2_above_280_ppm", "fossil_twh",   "temperature_anomaly", "food_ratio",
        "fcaor",
    };
    for (keys) |k| {
        const m = metrics.get(k).?.object;
        const p10 = switch (m.get("p10").?) {
            .float => |v| v,
            .integer => |v| @as(f64, @floatFromInt(v)),
            else => return error.TestUnexpectedResult,
        };
        const p50 = switch (m.get("p50").?) {
            .float => |v| v,
            .integer => |v| @as(f64, @floatFromInt(v)),
            else => return error.TestUnexpectedResult,
        };
        const p90 = switch (m.get("p90").?) {
            .float => |v| v,
            .integer => |v| @as(f64, @floatFromInt(v)),
            else => return error.TestUnexpectedResult,
        };
        try std.testing.expect(p10 <= p50 and p50 <= p90);
    }
}
