const std = @import("std");
const empirical = @import("empirical_data.zig");
const assimilation = @import("assimilation.zig");

const EmpiricalDataset = empirical.EmpiricalDataset;
const AssimilatedState = assimilation.AssimilatedState;
const PlanetaryAssimilatedState = assimilation.PlanetaryAssimilatedState;
const PolicyScenario = assimilation.PolicyScenario;
const ConformalCalibrator = assimilation.ConformalCalibrator;
const ConformalCurve = assimilation.ConformalCurve;

pub const HorizonSkill = struct {
    n: usize = 0,
    mean_abs_pct: f64 = 0.0,
    signed_pct: f64 = 0.0,
};

pub const HeldoutRatesNrmsd = struct {
    pop: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
    cbr: f64,
    cdr: f64,
    le: f64,
};

pub const Nowcast2026 = struct {
    pop: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
    pop_vs_un_pct: f64,
    p1_vs_un_pct: f64,
    p2_vs_un_pct: f64,
    p3_vs_un_pct: f64,
    p4_vs_un_pct: f64,
};

pub const WholeTree13Report = struct {
    pop: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
    cbr: f64,
    cdr: f64,
    le: f64,
    io: f64,
    so: f64,
    fpc: f64,
    ppolx_co2: f64,
    nrur_energy: f64,
    weighted_total: f64,
};

pub const BacktestReport = struct {
    // Held-out population forecasts: origins 2014..2022, horizons 1..5 yr (exact pyworld4 protocol)
    horizon_skill: [5]HorizonSkill,
    // Held-out 2015..2023 free-run NRMSD from origin 2014 (9 unseen years, includes COVID-19)
    heldout_2015_2023: HeldoutRatesNrmsd,
    // Held-out 2015..2019 pre-COVID free-run NRMSD from origin 2014 (5 unseen non-pandemic years)
    precovid_2015_2019: HeldoutRatesNrmsd,
    // 2026 forecast from origin 2023 vs UN WPP2024 Medium projection
    nowcast_2026: Nowcast2026,
    // Diagnostic effective mortality logit slope at 2014 and 2023
    beta_2014: f64,
    beta_2023: f64,
};

pub fn computeNrmsd(model: []const f64, obs: []const f64) f64 {
    std.debug.assert(model.len == obs.len and model.len > 0);
    var sq_sum: f64 = 0.0;
    var obs_sum: f64 = 0.0;
    var n: f64 = 0.0;
    for (model, obs) |m, d| {
        if (std.math.isNan(m) or std.math.isNan(d)) continue;
        const diff = m - d;
        sq_sum += diff * diff;
        obs_sum += d;
        n += 1.0;
    }
    if (n == 0.0 or obs_sum == 0.0) return std.math.nan(f64);
    const rmse = @sqrt(sq_sum / n);
    const mean_obs = obs_sum / n;
    return rmse / mean_obs;
}

/// Run the full apples-to-apples held-out benchmark matching `pyworld4/results/report.md`:
/// - Origins 2014..2022, horizons 1..5 yr, 20-year causal spin-up (zero leakage)
/// - Held-out 2015..2023 (and pre-COVID 2015..2019) demographic rates & 4-cohort NRMSD from origin 2014
/// - 2026 forecast from origin 2023 compared to UN WPP2024 Medium projection
pub fn runApplesToApplesBacktest(ds: *const EmpiricalDataset, spinup_years: u16) BacktestReport {
    const last_obs_year: u16 = 2023;

    // 1. Multi-origin held-out population forecast skill (origins 2014..2022, h = 1..5)
    var abs_sum = [_]f64{0.0} ** 5;
    var signed_sum = [_]f64{0.0} ** 5;
    var counts = [_]usize{0} ** 5;

    var origin: u16 = 2014;
    while (origin < last_obs_year) : (origin += 1) {
        var st = AssimilatedState.assimilate(ds, .{
            .origin_year = origin,
            .spinup_years = spinup_years,
        });
        const h_max: usize = @min(@as(usize, 5), @as(usize, last_obs_year - origin));
        for (0..h_max) |hi| {
            const pt = st.stepFree();
            const obs_pop = ds.row(pt.year).pop;
            const err_pct = 100.0 * (pt.pop / obs_pop - 1.0);
            abs_sum[hi] += @abs(err_pct);
            signed_sum[hi] += err_pct;
            counts[hi] += 1;
        }
    }

    var skill: [5]HorizonSkill = undefined;
    for (0..5) |hi| {
        const nf: f64 = @floatFromInt(counts[hi]);
        skill[hi] = .{
            .n = counts[hi],
            .mean_abs_pct = if (counts[hi] > 0) abs_sum[hi] / nf else 0.0,
            .signed_pct = if (counts[hi] > 0) signed_sum[hi] / nf else 0.0,
        };
    }

    // 2. Held-out 2015..2023 free-run multi-measure NRMSD from origin = 2014 (9 unseen years)
    var st2014 = AssimilatedState.assimilate(ds, .{
        .origin_year = 2014,
        .spinup_years = spinup_years,
    });
    const beta_2014 = st2014.mort_beta;

    var m_pop: [9]f64 = undefined;
    var o_pop: [9]f64 = undefined;
    var m_p1: [9]f64 = undefined;
    var o_p1: [9]f64 = undefined;
    var m_p2: [9]f64 = undefined;
    var o_p2: [9]f64 = undefined;
    var m_p3: [9]f64 = undefined;
    var o_p3: [9]f64 = undefined;
    var m_p4: [9]f64 = undefined;
    var o_p4: [9]f64 = undefined;
    var m_cbr: [9]f64 = undefined;
    var o_cbr: [9]f64 = undefined;
    var m_cdr: [9]f64 = undefined;
    var o_cdr: [9]f64 = undefined;
    var m_le: [9]f64 = undefined;
    var o_le: [9]f64 = undefined;

    for (0..9) |i| {
        const pt = st2014.stepFree();
        const r = ds.row(pt.year);
        m_pop[i] = pt.pop;
        o_pop[i] = r.pop;
        m_p1[i] = pt.p1;
        o_p1[i] = r.p1;
        m_p2[i] = pt.p2;
        o_p2[i] = r.p2;
        m_p3[i] = pt.p3;
        o_p3[i] = r.p3;
        m_p4[i] = pt.p4;
        o_p4[i] = r.p4;
        m_cbr[i] = pt.cbr;
        o_cbr[i] = r.cbr;
        m_cdr[i] = pt.cdr;
        o_cdr[i] = r.cdr;
        m_le[i] = pt.le;
        o_le[i] = r.le;
    }

    const rates = HeldoutRatesNrmsd{
        .pop = computeNrmsd(&m_pop, &o_pop),
        .p1 = computeNrmsd(&m_p1, &o_p1),
        .p2 = computeNrmsd(&m_p2, &o_p2),
        .p3 = computeNrmsd(&m_p3, &o_p3),
        .p4 = computeNrmsd(&m_p4, &o_p4),
        .cbr = computeNrmsd(&m_cbr, &o_cbr),
        .cdr = computeNrmsd(&m_cdr, &o_cdr),
        .le = computeNrmsd(&m_le, &o_le),
    };

    const precovid = HeldoutRatesNrmsd{
        .pop = computeNrmsd(m_pop[0..5], o_pop[0..5]),
        .p1 = computeNrmsd(m_p1[0..5], o_p1[0..5]),
        .p2 = computeNrmsd(m_p2[0..5], o_p2[0..5]),
        .p3 = computeNrmsd(m_p3[0..5], o_p3[0..5]),
        .p4 = computeNrmsd(m_p4[0..5], o_p4[0..5]),
        .cbr = computeNrmsd(m_cbr[0..5], o_cbr[0..5]),
        .cdr = computeNrmsd(m_cdr[0..5], o_cdr[0..5]),
        .le = computeNrmsd(m_le[0..5], o_le[0..5]),
    };

    // 3. 2026 forecast from origin = 2023 vs UN WPP2024 Medium projection
    var st2023 = AssimilatedState.assimilate(ds, .{
        .origin_year = 2023,
        .spinup_years = spinup_years,
    });
    const beta_2023 = st2023.mort_beta;

    var pt2026: assimilation.AnnualPoint = undefined;
    for (0..3) |_| pt2026 = st2023.stepFree();
    const un2026 = ds.row(2026);

    const nowcast = Nowcast2026{
        .pop = pt2026.pop,
        .p1 = pt2026.p1,
        .p2 = pt2026.p2,
        .p3 = pt2026.p3,
        .p4 = pt2026.p4,
        .pop_vs_un_pct = 100.0 * (pt2026.pop / un2026.pop - 1.0),
        .p1_vs_un_pct = 100.0 * (pt2026.p1 / un2026.p1 - 1.0),
        .p2_vs_un_pct = 100.0 * (pt2026.p2 / un2026.p2 - 1.0),
        .p3_vs_un_pct = 100.0 * (pt2026.p3 / un2026.p3 - 1.0),
        .p4_vs_un_pct = 100.0 * (pt2026.p4 / un2026.p4 - 1.0),
    };

    return .{
        .horizon_skill = skill,
        .heldout_2015_2023 = rates,
        .precovid_2015_2019 = precovid,
        .nowcast_2026 = nowcast,
        .beta_2014 = beta_2014,
        .beta_2023 = beta_2023,
    };
}

/// Strictly causal 7-sector coupled planetary tree simulator producing ALL 13 `pyworld4/targets.py`
/// forecast trajectories (`pop`, `p1..p4`, `cbr`, `cdr`, `le`, plus `2000 = 1.0`-indexed `io`, `so`,
/// `fpc`, `ppolx_co2`, `nrur_energy`) over `2015..2025` from `origin_year = 2014`.
/// Never reads any observation with `year > 2014`.
pub fn simulateWholeTree13Curves(ds: *const EmpiricalDataset, spinup_years: u16) [13][11]f64 {
    const origin: u16 = 2014;
    const r_2000 = ds.row(2000);

    var planet = PlanetaryAssimilatedState.assimilate(ds, .{
        .origin_year = origin,
        .spinup_years = spinup_years,
    });

    var mod_v: [13][11]f64 = undefined;
    for (0..11) |i| {
        const pt = planet.step();
        mod_v[0][i] = pt.pop;
        mod_v[1][i] = pt.p1;
        mod_v[2][i] = pt.p2;
        mod_v[3][i] = pt.p3;
        mod_v[4][i] = pt.p4;
        mod_v[5][i] = pt.cbr;
        mod_v[6][i] = pt.cdr;
        mod_v[7][i] = pt.le;
        mod_v[8][i] = pt.io_const_usd / r_2000.io_const;
        mod_v[9][i] = pt.so_const_usd / r_2000.so_const;
        mod_v[10][i] = pt.fpc_kcal / r_2000.fpc_kcal;
        mod_v[11][i] = pt.co2_above_280_ppm / r_2000.co2_above_280;
        mod_v[12][i] = pt.fossil_twh / r_2000.fossil_twh;
    }

    return mod_v;
}

/// Strictly causal 7-sector coupled planetary tree backtest scoring ALL 13 `pyworld4/targets.py`
/// empirical curves (`pop`, `p1..p4`, `cbr`, `cdr`, `le`, plus indexed `io`, `so`, `fpc`, `ppolx`,
/// `nrur` anchored to `2000 = 1.0`) over held-out `2015..2025` from `origin_year = 2014`.
pub fn runWholeTree13CurveBacktest(ds: *const EmpiricalDataset, spinup_years: u16) WholeTree13Report {
    const mod_v = simulateWholeTree13Curves(ds, spinup_years);
    const r_2000 = ds.row(2000);
    var obs_v: [13][11]f64 = undefined;

    for (0..11) |i| {
        const yr: u16 = @intCast(2015 + i);
        const r = ds.row(yr);
        obs_v[0][i] = if (yr <= 2023) r.pop else std.math.nan(f64);
        obs_v[1][i] = if (yr <= 2023) r.p1 else std.math.nan(f64);
        obs_v[2][i] = if (yr <= 2023) r.p2 else std.math.nan(f64);
        obs_v[3][i] = if (yr <= 2023) r.p3 else std.math.nan(f64);
        obs_v[4][i] = if (yr <= 2023) r.p4 else std.math.nan(f64);
        obs_v[5][i] = r.cbr;
        obs_v[6][i] = r.cdr;
        obs_v[7][i] = r.le;
        obs_v[8][i] = r.io_const / r_2000.io_const;
        obs_v[9][i] = r.so_const / r_2000.so_const;
        obs_v[10][i] = r.fpc_kcal / r_2000.fpc_kcal;
        obs_v[11][i] = r.co2_above_280 / r_2000.co2_above_280;
        obs_v[12][i] = r.fossil_twh / r_2000.fossil_twh;
    }

    // Exact pyworld4/targets.py weights
    const weights = [13]f64{ 1.0, 0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.7, 0.5, 0.5 };
    var sc: [13]f64 = undefined;
    var wnum: f64 = 0.0;
    var wden: f64 = 0.0;
    for (0..13) |k| {
        sc[k] = computeNrmsd(&mod_v[k], &obs_v[k]);
        wnum += weights[k] * sc[k];
        wden += weights[k];
    }

    return .{
        .pop = sc[0],
        .p1 = sc[1],
        .p2 = sc[2],
        .p3 = sc[3],
        .p4 = sc[4],
        .cbr = sc[5],
        .cdr = sc[6],
        .le = sc[7],
        .io = sc[8],
        .so = sc[9],
        .fpc = sc[10],
        .ppolx_co2 = sc[11],
        .nrur_energy = sc[12],
        .weighted_total = wnum / wden,
    };
}

pub const ProbabilisticBacktestReport = struct {
    total_evals: usize,
    total_covered: usize,
    overall_coverage_pct: f64,
    mean_norm_pinball: f64,
    mean_norm_winkler: f64,
    curve_evals: [assimilation.CONFORMAL_NUM_CURVES]usize,
    curve_covered: [assimilation.CONFORMAL_NUM_CURVES]usize,
    curve_coverage_pct: [assimilation.CONFORMAL_NUM_CURVES]f64,
};

pub const PolicyScenarioSummary = struct {
    name: []const u8,
    peak_pop: f64,
    end_pop: f64,
    peak_co2_ppm: f64,
    peak_temp_c: f64,
    min_food_ratio: f64,
    mean_food_ratio: f64,
    end_food_ratio: f64,
    end_nrfr: f64,
    end_io_idx: f64,
    end_le: f64,
};

/// Out-of-sample strictly causal probabilistic conformal backtest across origins `2014..2022`
/// targeting held-out `2015..2023` observations for all 9 core curves (`pop`, `cbr`, `cdr`,
/// `le`, `io`, `so`, `fpc`, `co2`, `nrur`).
/// Evaluates empirical 80%-interval (`P10..P90`) coverage, mean normalized pinball loss,
/// and mean normalized Winkler interval score (`alpha = 0.20`).
pub fn runProbabilisticConformalBacktest(ds: *const EmpiricalDataset, spinup_years: u16) ProbabilisticBacktestReport {
    const alpha: f64 = 0.20;
    const last_obs_year: u16 = 2023;

    var total_evals: usize = 0;
    var total_covered: usize = 0;
    var curve_evals = [_]usize{0} ** assimilation.CONFORMAL_NUM_CURVES;
    var curve_covered = [_]usize{0} ** assimilation.CONFORMAL_NUM_CURVES;
    var pinball_sum: f64 = 0.0;
    var winkler_sum: f64 = 0.0;

    var origin: u16 = 2014;
    while (origin <= 2022) : (origin += 1) {
        const h_len: u16 = @min(@as(u16, assimilation.CONFORMAL_MAX_HORIZON), last_obs_year - origin);
        const fc = ConformalCalibrator.forecastWithBands(ds, .{
            .origin_year = origin,
            .horizon_len = h_len,
            .spinup_years = spinup_years,
            .cal_window_years = 20,
            .alpha = alpha,
        });
        for (0..h_len) |hi| {
            const bp = fc.points[hi];
            const obs_row = ds.row(bp.year);
            const obs_vals = [assimilation.CONFORMAL_NUM_CURVES]f64{
                obs_row.pop,
                obs_row.cbr,
                obs_row.cdr,
                obs_row.le,
                obs_row.io_const,
                obs_row.so_const,
                obs_row.fpc_kcal,
                obs_row.co2_above_280,
                obs_row.fossil_twh,
            };
            for (0..assimilation.CONFORMAL_NUM_CURVES) |ci| {
                const y = obs_vals[ci];
                if (!std.math.isFinite(y) or y <= 1.0e-12) continue;
                const band = bp.bandFor(@enumFromInt(ci));
                const covered = (y >= band.p10 and y <= band.p90);
                total_evals += 1;
                curve_evals[ci] += 1;
                if (covered) {
                    total_covered += 1;
                    curve_covered[ci] += 1;
                }
                const winkler_raw = (band.p90 - band.p10) + (2.0 / alpha) * (@max(0.0, band.p10 - y) + @max(0.0, y - band.p90));
                winkler_sum += winkler_raw / y;

                const pb10 = @max(0.10 * (y - band.p10), -0.90 * (y - band.p10));
                const pb50 = 0.50 * @abs(y - band.p50);
                const pb90 = @max(0.90 * (y - band.p90), -0.10 * (y - band.p90));
                pinball_sum += ((pb10 + pb50 + pb90) / 3.0) / y;
            }
        }
    }

    var curve_cov_pct = [_]f64{0.0} ** assimilation.CONFORMAL_NUM_CURVES;
    for (0..assimilation.CONFORMAL_NUM_CURVES) |ci| {
        curve_cov_pct[ci] = if (curve_evals[ci] > 0)
            100.0 * @as(f64, @floatFromInt(curve_covered[ci])) / @as(f64, @floatFromInt(curve_evals[ci]))
        else
            0.0;
    }

    const total_f: f64 = @floatFromInt(@max(@as(usize, 1), total_evals));
    return .{
        .total_evals = total_evals,
        .total_covered = total_covered,
        .overall_coverage_pct = 100.0 * @as(f64, @floatFromInt(total_covered)) / total_f,
        .mean_norm_pinball = pinball_sum / total_f,
        .mean_norm_winkler = winkler_sum / total_f,
        .curve_evals = curve_evals,
        .curve_covered = curve_covered,
        .curve_coverage_pct = curve_cov_pct,
    };
}

/// Simulate a single 100-year (`2025..2125` from `origin = 2023`) counterfactual policy scenario.
pub fn runPolicyScenarioSummary(
    ds: *const EmpiricalDataset,
    name: []const u8,
    policy: PolicyScenario,
    spinup_years: u16,
) PolicyScenarioSummary {
    const r_2000 = ds.row(2000);
    var planet = PlanetaryAssimilatedState.assimilate(ds, .{
        .origin_year = 2023,
        .spinup_years = spinup_years,
    });

    var peak_pop: f64 = 0.0;
    var peak_co2_ppm: f64 = 0.0;
    var peak_temp_c: f64 = -100.0;
    var min_food_ratio: f64 = std.math.inf(f64);
    var sum_food_ratio: f64 = 0.0;
    var cnt_food_ratio: f64 = 0.0;
    var end_pt: assimilation.PlanetaryPoint = undefined;

    // 102 annual steps from origin 2023 -> years 2024..2125; aggregate comparative stats over 2025..2125.
    for (0..102) |_| {
        end_pt = planet.stepWithPolicy(policy, 1.0, 1.0);
        if (end_pt.year >= 2025) {
            if (end_pt.pop > peak_pop) peak_pop = end_pt.pop;
            const total_co2 = 280.0 + end_pt.co2_above_280_ppm;
            if (total_co2 > peak_co2_ppm) peak_co2_ppm = total_co2;
            if (end_pt.temperature_anomaly > peak_temp_c) peak_temp_c = end_pt.temperature_anomaly;
            if (end_pt.food_ratio < min_food_ratio) min_food_ratio = end_pt.food_ratio;
            sum_food_ratio += end_pt.food_ratio;
            cnt_food_ratio += 1.0;
        }
    }

    return .{
        .name = name,
        .peak_pop = peak_pop,
        .end_pop = end_pt.pop,
        .peak_co2_ppm = peak_co2_ppm,
        .peak_temp_c = peak_temp_c,
        .min_food_ratio = min_food_ratio,
        .mean_food_ratio = sum_food_ratio / @max(1.0, cnt_food_ratio),
        .end_food_ratio = end_pt.food_ratio,
        .end_nrfr = end_pt.nrfr,
        .end_io_idx = end_pt.io_const_usd / r_2000.io_const,
        .end_le = end_pt.le,
    };
}

/// Evaluate all 5 named `PolicyScenario` presets over `2025..2125` from `origin = 2023`.
pub fn runAllPolicyScenarios(ds: *const EmpiricalDataset, spinup_years: u16) [5]PolicyScenarioSummary {
    return .{
        runPolicyScenarioSummary(ds, "baseline_bau", PolicyScenario.baseline_bau, spinup_years),
        runPolicyScenarioSummary(ds, "green_transition", PolicyScenario.green_transition, spinup_years),
        runPolicyScenarioSummary(ds, "demographic_education", PolicyScenario.demographic_education, spinup_years),
        runPolicyScenarioSummary(ds, "circular_agriculture", PolicyScenario.circular_agriculture, spinup_years),
        runPolicyScenarioSummary(ds, "combined_sustainability", PolicyScenario.combined_sustainability, spinup_years),
    };
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const stdout = std.io.getStdOut().writer();
    const ds = try EmpiricalDataset.load(alloc);
    defer ds.deinit(alloc);

    var timer = try std.time.Timer.start();
    const rep = runApplesToApplesBacktest(ds, 20);
    const wt13 = runWholeTree13CurveBacktest(ds, 20);
    const core_elapsed_us = @as(f64, @floatFromInt(timer.read())) / 1000.0;
    const prob_rep = runProbabilisticConformalBacktest(ds, 20);
    const policy_reps = runAllPolicyScenarios(ds, 20);

    try stdout.print("=== Zigworld Tier 2: Empirical Held-Out Backtest vs PyWorld4 (UN WPP2024) ===\n", .{});
    try stdout.print("Computed 9-origin + 2015-2023 + 13-curve whole-tree + 2026 in {d:.2} us (Eff slope: 2014={d:.3}, 2023={d:.3})\n\n", .{
        core_elapsed_us,
        rep.beta_2014,
        rep.beta_2023,
    });

    try stdout.print("1. Held-Out Population Forecasts (origins 2014-2022, 20-yr spin-up, mean |err|% [signed%]):\n", .{});
    try stdout.print("   Model                     | 1 yr            | 2 yr            | 3 yr            | 4 yr            | 5 yr\n", .{});
    try stdout.print("   --------------------------+-----------------+-----------------+-----------------+-----------------+-----------------\n", .{});
    try stdout.print("   pyworld4 v2 (4-bucket)    | 0.252 (+0.252)  | 0.473 (+0.473)  | 0.667 (+0.667)  | 0.836 (+0.836)  | 0.993 (+0.993)\n", .{});
    try stdout.print("   pyworld4 v4 (4-bucket)    | 0.155 (-0.155)  | 0.309 (-0.309)  | 0.468 (-0.468)  | 0.632 (-0.632)  | 0.794 (-0.794)\n", .{});
    try stdout.print("   zigworld (WPP-LC + ECM)   |", .{});
    for (rep.horizon_skill) |h| {
        const sgn: []const u8 = if (h.signed_pct >= 0.0) "+" else "-";
        try stdout.print(" {d:.3} ({s}{d:.3}) |", .{ h.mean_abs_pct, sgn, @abs(h.signed_pct) });
    }
    try stdout.print("\n\n", .{});

    try stdout.print("2. Held-Out 2015-2023 Multi-Measure NRMSD (free run from origin 2014, lower is better):\n", .{});
    try stdout.print("   Metric          | pyworld4 v2 (+restart) | pyworld4 v4 | zigworld (15-23) | pre-COVID (15-19)\n", .{});
    try stdout.print("   ----------------+------------------------+-------------+------------------+------------------\n", .{});
    try stdout.print("   Total Pop       | 0.0094                 | —           | {d:.4}           | {d:.4}\n", .{ rep.heldout_2015_2023.pop, rep.precovid_2015_2019.pop });
    try stdout.print("   Age 0-14  (p1)  | 0.0152                 | —           | {d:.4}           | {d:.4}\n", .{ rep.heldout_2015_2023.p1, rep.precovid_2015_2019.p1 });
    try stdout.print("   Age 15-44 (p2)  | 0.0116                 | —           | {d:.4}           | {d:.4}\n", .{ rep.heldout_2015_2023.p2, rep.precovid_2015_2019.p2 });
    try stdout.print("   Age 45-64 (p3)  | 0.0099                 | —           | {d:.4}           | {d:.4}\n", .{ rep.heldout_2015_2023.p3, rep.precovid_2015_2019.p3 });
    try stdout.print("   Age 65+   (p4)  | 0.1379                 | —           | {d:.4}           | {d:.4}\n", .{ rep.heldout_2015_2023.p4, rep.precovid_2015_2019.p4 });
    try stdout.print("   Birth Rate (cbr)| 0.0947                 | 0.0500      | {d:.4}           | {d:.4}\n", .{ rep.heldout_2015_2023.cbr, rep.precovid_2015_2019.cbr });
    try stdout.print("   Death Rate (cdr)| 0.0662                 | 0.2246      | {d:.4}           | {d:.4}\n", .{ rep.heldout_2015_2023.cdr, rep.precovid_2015_2019.cdr });
    try stdout.print("   Life Exp   (le) | 0.0189                 | 0.0188      | {d:.4}           | {d:.4}\n\n", .{ rep.heldout_2015_2023.le, rep.precovid_2015_2019.le });

    try stdout.print("3. Whole-Tree Coupled Planetary 13-Curve Held-Out NRMSD (2015-2025, 2000=1.0 index):\n", .{});
    try stdout.print("   io={d:.4} so={d:.4} fpc={d:.4} co2={d:.4} nrur={d:.4} | 13-Curve Weighted Total: {d:.4} (pyworld4 v2+restart: 0.0713, v4: 0.1033)\n\n", .{
        wt13.io, wt13.so, wt13.fpc, wt13.ppolx_co2, wt13.nrur_energy, wt13.weighted_total,
    });

    try stdout.print("4. 2026 Forecast vs UN WPP2024 Medium Projection (3 yrs free from origin 2023):\n", .{});
    const un2026 = ds.row(2026);
    const fmt_rows = [_]struct {
        label: []const u8,
        zw_val: f64,
        un_val: f64,
        pct: f64,
        v2_str: []const u8,
        v4_str: []const u8,
    }{
        .{ .label = "Total Pop ", .zw_val = rep.nowcast_2026.pop, .un_val = un2026.pop, .pct = rep.nowcast_2026.pop_vs_un_pct, .v2_str = "+0.74%", .v4_str = "-0.35%" },
        .{ .label = "0-14  (p1)", .zw_val = rep.nowcast_2026.p1, .un_val = un2026.p1, .pct = rep.nowcast_2026.p1_vs_un_pct, .v2_str = "+2.92%", .v4_str = "     —" },
        .{ .label = "15-44 (p2)", .zw_val = rep.nowcast_2026.p2, .un_val = un2026.p2, .pct = rep.nowcast_2026.p2_vs_un_pct, .v2_str = "-1.39%", .v4_str = "     —" },
        .{ .label = "45-64 (p3)", .zw_val = rep.nowcast_2026.p3, .un_val = un2026.p3, .pct = rep.nowcast_2026.p3_vs_un_pct, .v2_str = "-1.00%", .v4_str = "     —" },
        .{ .label = "65+   (p4)", .zw_val = rep.nowcast_2026.p4, .un_val = un2026.p4, .pct = rep.nowcast_2026.p4_vs_un_pct, .v2_str = "+6.50%", .v4_str = "+0.26%" },
    };
    try stdout.print("   Cohort     | zigworld (B) | UN WPP2024 (B) | zigworld vs UN | pyworld4 v2 | pyworld4 v4\n", .{});
    try stdout.print("   -----------+--------------+----------------+----------------+-------------+------------\n", .{});
    for (fmt_rows) |fr| {
        const sgn: []const u8 = if (fr.pct >= 0.0) "+" else "-";
        try stdout.print("   {s} | {d:12.4} | {d:14.4} |       {s}{d:6.2}% |      {s} |      {s}\n", .{
            fr.label, fr.zw_val / 1e9, fr.un_val / 1e9, sgn, @abs(fr.pct), fr.v2_str, fr.v4_str,
        });
    }

    try stdout.print("\n5. Strictly Causal Probabilistic Uncertainty Backtest (Conformal P10/P50/P90, origins 2014-2022 -> 2015-2023):\n", .{});
    try stdout.print("   Overall 80% Interval Coverage: {d:.2}% ({d}/{d}) | Mean Norm Pinball: {d:.4} | Mean Norm Winkler: {d:.4}\n", .{
        prob_rep.overall_coverage_pct,
        prob_rep.total_covered,
        prob_rep.total_evals,
        prob_rep.mean_norm_pinball,
        prob_rep.mean_norm_winkler,
    });
    const curve_labels = [assimilation.CONFORMAL_NUM_CURVES][]const u8{ "pop", "cbr", "cdr", "le", "io", "so", "fpc", "co2", "nrur" };
    try stdout.print("   Per-Curve Coverage:", .{});
    for (0..assimilation.CONFORMAL_NUM_CURVES) |ci| {
        try stdout.print(" {s}={d:.1}%", .{ curve_labels[ci], prob_rep.curve_coverage_pct[ci] });
    }
    try stdout.print("\n\n6. 100-Year Counterfactual Policy Scenarios (2025-2125 from origin 2023):\n", .{});
    try stdout.print("   Scenario                | peak_pop | end_pop | peak_co2_ppm | peak_temp_c | min_food_ratio | end_nrfr | end_io_idx\n", .{});
    try stdout.print("   ------------------------+----------+---------+--------------+-------------+----------------+----------+-----------\n", .{});
    for (policy_reps) |ps| {
        try stdout.print("   {s:<23} |   {d:5.2}B |  {d:5.2}B |       {d:6.1} |      {d:6.2} |          {d:5.3} |    {d:5.3} |      {d:5.2}\n", .{
            ps.name,
            ps.peak_pop / 1e9,
            ps.end_pop / 1e9,
            ps.peak_co2_ppm,
            ps.peak_temp_c,
            ps.min_food_ratio,
            ps.end_nrfr,
            ps.end_io_idx,
        });
    }
}
