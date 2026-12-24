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
        var total_labor: f64 = 0.0;
        var total_food_demand: f64 = 0.0;
        var total_energy: f64 = 0.0;
        var total_rsc_pop: f64 = 0.0;

        for (0..104) |age| {
            const cohort_pop = dem.state.males[age] + dem.state.females[age];
            const vul = fin_curves.unemployment_vulnerability[age];
            const loss = (1.0 - u_mult) * vul;
            const eff_labor_mult = @max(0.0, 1.0 - loss);

            total_labor += cohort_pop * (econ_curves.labor_participation[age] * eff_labor_mult);
            total_food_demand += cohort_pop * agr_curves.food_demand_profile[age];
            total_energy += cohort_pop * econ_curves.energy_demand_profile[age];
            total_rsc_pop += cohort_pop * rsc_curves.resource_usage_profile[age];
        }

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

        const food_mort = AgricultureEngine.calculateMortalityMultiplier(last_agr_out.food_ratio, &agr_curves.starvation_vulnerability);
        const poll_mort = PollutionEngine.calculateMortalityMultiplier(last_pol_out.ppolx, &pol_curves.vulnerability_profile);

        var eff_mort_m: [104]f64 = undefined;
        var eff_mort_f: [104]f64 = undefined;

        for (0..104) |age| {
            const combined_mult = food_mort[age] * poll_mort[age];
            eff_mort_m[age] = @min(1.0, @max(0.0, vitals.base_mort_m[age] * combined_mult));
            eff_mort_f[age] = @min(1.0, @max(0.0, vitals.base_mort_f[age] * combined_mult));
        }

        dem.step(vitals.asfr, eff_mort_m, eff_mort_f);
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

pub fn main() !void {
    const stdout = std.io.getStdOut().writer();

    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    const allocator = gpa.allocator();
    defer _ = gpa.deinit();

    var use_agents = false;
    var total_runs: usize = 10_000;
    var arg_it = try std.process.argsWithAllocator(allocator);
    defer arg_it.deinit();
    _ = arg_it.skip();
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--agents")) {
            use_agents = true;
            if (total_runs == 10_000) total_runs = 8; // sensible default with 10M agents
        } else if (std.mem.eql(u8, arg, "--runs")) {
            if (arg_it.next()) |val| {
                total_runs = std.fmt.parseInt(usize, val, 10) catch total_runs;
            }
        }
    }

    const cpu_count = @min(total_runs, try std.Thread.getCpuCount());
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
    try stdout.print("Average time per simulation: {d:.2} us\n", .{ (elapsed_s * 1_000_000.0) / n_f });
    try stdout.print("Average Final Population: {d:.2} million\n", .{ (total.sum_pop / n_f) / 1_000_000.0 });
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
