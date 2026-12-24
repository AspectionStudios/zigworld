const std = @import("std");
const empirical = @import("empirical_data.zig");
const assimilation = @import("assimilation.zig");

const EmpiricalDataset = empirical.EmpiricalDataset;
const AssimilatedState = assimilation.AssimilatedState;
const AssimilationConfig = assimilation.AssimilationConfig;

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

pub const BacktestReport = struct {
    // Held-out population forecasts: origins 2014..2022, horizons 1..5 yr (exact pyworld4 protocol)
    horizon_skill: [5]HorizonSkill,
    // Held-out 2015..2023 free-run NRMSD from origin 2014 (9 unseen years)
    heldout_2015_2023: HeldoutRatesNrmsd,
    // 2026 forecast from origin 2023 vs UN WPP2024 Medium projection
    nowcast_2026: Nowcast2026,
    // Assimilated Brass age-slope beta at 2014 and 2023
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
/// - Held-out 2015..2023 demographic rates & 4-cohort NRMSD from origin 2014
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
        .nowcast_2026 = nowcast,
        .beta_2014 = beta_2014,
        .beta_2023 = beta_2023,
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
    const elapsed_us = @as(f64, @floatFromInt(timer.read())) / 1000.0;

    try stdout.print("=== Zigworld Tier 2: Empirical Held-Out Backtest vs PyWorld4 (UN WPP2024) ===\n", .{});
    try stdout.print("Computed full 9-origin + 2015-2023 + 2026 backtest in {d:.2} us (Brass beta: 2014={d:.3}, 2023={d:.3})\n\n", .{
        elapsed_us,
        rep.beta_2014,
        rep.beta_2023,
    });

    try stdout.print("1. Held-Out Population Forecasts (origins 2014-2022, 20-yr spin-up, mean |err|% [signed%]):\n", .{});
    try stdout.print("   Model                     | 1 yr            | 2 yr            | 3 yr            | 4 yr            | 5 yr\n", .{});
    try stdout.print("   --------------------------+-----------------+-----------------+-----------------+-----------------+-----------------\n", .{});
    try stdout.print("   pyworld4 v2 (4-bucket)    | 0.252 (+0.252)  | 0.473 (+0.473)  | 0.667 (+0.667)  | 0.836 (+0.836)  | 0.993 (+0.993)\n", .{});
    try stdout.print("   pyworld4 v4 (4-bucket)    | 0.155 (-0.155)  | 0.309 (-0.309)  | 0.468 (-0.468)  | 0.632 (-0.632)  | 0.794 (-0.794)\n", .{});
    try stdout.print("   zigworld (104-cohort)     |", .{});
    for (rep.horizon_skill) |h| {
        const sgn: []const u8 = if (h.signed_pct >= 0.0) "+" else "-";
        try stdout.print(" {d:.3} ({s}{d:.3}) |", .{ h.mean_abs_pct, sgn, @abs(h.signed_pct) });
    }
    try stdout.print("\n\n", .{});

    try stdout.print("2. Held-Out 2015-2023 Multi-Measure NRMSD (free run from origin 2014, lower is better):\n", .{});
    try stdout.print("   Metric          | pyworld4 v2 (+restart) | pyworld4 v4 | zigworld (104-cohort)\n", .{});
    try stdout.print("   ----------------+------------------------+-------------+----------------------\n", .{});
    try stdout.print("   Total Pop       | 0.0094                 | —           | {d:.4}\n", .{rep.heldout_2015_2023.pop});
    try stdout.print("   Age 0-14  (p1)  | 0.0152                 | —           | {d:.4}\n", .{rep.heldout_2015_2023.p1});
    try stdout.print("   Age 15-44 (p2)  | 0.0116                 | —           | {d:.4}\n", .{rep.heldout_2015_2023.p2});
    try stdout.print("   Age 45-64 (p3)  | 0.0099                 | —           | {d:.4}\n", .{rep.heldout_2015_2023.p3});
    try stdout.print("   Age 65+   (p4)  | 0.1379                 | —           | {d:.4}\n", .{rep.heldout_2015_2023.p4});
    try stdout.print("   Birth Rate (cbr)| 0.0947                 | 0.0500      | {d:.4}\n", .{rep.heldout_2015_2023.cbr});
    try stdout.print("   Death Rate (cdr)| 0.0662                 | 0.2246      | {d:.4}\n", .{rep.heldout_2015_2023.cdr});
    try stdout.print("   Life Exp   (le) | 0.0189                 | 0.0188      | {d:.4}\n\n", .{rep.heldout_2015_2023.le});

    try stdout.print("3. 2026 Forecast vs UN WPP2024 Medium Projection (3 yrs free from origin 2023):\n", .{});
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
}
