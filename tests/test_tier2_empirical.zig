const std = @import("std");
const zw = @import("zigworld");

const EmpiricalDataset = zw.empirical_data.EmpiricalDataset;
const AssimilatedState = zw.assimilation.AssimilatedState;
const backtest = zw.backtest;

test "Tier 2 Empirical: strict zero-leakage causality proof (corrupting future >2014 leaves forecast bit-identical)" {
    const clean = try EmpiricalDataset.load(std.testing.allocator);
    defer clean.deinit(std.testing.allocator);

    const poisoned = try EmpiricalDataset.load(std.testing.allocator);
    defer poisoned.deinit(std.testing.allocator);

    // Poison every observation strictly after origin = 2014 with NaN / absurd values
    for (2015..2027) |y_usize| {
        const y: u16 = @intCast(y_usize);
        const r = &poisoned.rows[y - zw.empirical_data.EMP_START_YEAR];
        r.pop = std.math.nan(f64);
        r.p1 = 9.9e12;
        r.p4 = 9.9e12;
        r.cbr = 999.0;
        r.cdr = 999.0;
        r.le = 1.0;

        const p = &poisoned.pyramids[y - zw.empirical_data.WPP_START_YEAR];
        @memset(&p.males, 0.0);
        @memset(&p.females, 0.0);
    }

    var st_clean = AssimilatedState.assimilate(clean, .{ .origin_year = 2014, .spinup_years = 20 });
    var st_poisoned = AssimilatedState.assimilate(poisoned, .{ .origin_year = 2014, .spinup_years = 20 });

    try std.testing.expectEqual(st_clean.tfr, st_poisoned.tfr);
    try std.testing.expectEqual(st_clean.mort_alpha, st_poisoned.mort_alpha);
    try std.testing.expectEqual(st_clean.mort_beta, st_poisoned.mort_beta);

    for (0..5) |_| {
        const a = st_clean.stepFree();
        const b = st_poisoned.stepFree();
        try std.testing.expectEqual(a.pop, b.pop);
        try std.testing.expectEqual(a.p4, b.p4);
        try std.testing.expectEqual(a.cbr, b.cbr);
        try std.testing.expectEqual(a.cdr, b.cdr);
        try std.testing.expectEqual(a.le, b.le);
    }
}

test "Tier 2 Empirical: single-year 104-cohort engine beats pyworld4 v4 4-bucket structural ceiling" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    const rep = backtest.runApplesToApplesBacktest(ds, 20);

    // 1. Held-out population forecast skill (origins 2014..2022) beats pyworld4 v4 (0.155% .. 0.794%)
    try std.testing.expect(rep.horizon_skill[0].mean_abs_pct < 0.10); // 1-yr (pyworld4 v4: 0.155%)
    try std.testing.expect(rep.horizon_skill[2].mean_abs_pct < 0.30); // 3-yr (pyworld4 v4: 0.468%)
    try std.testing.expect(rep.horizon_skill[4].mean_abs_pct < 0.55); // 5-yr (pyworld4 v4: 0.794%)

    // 2. Held-out 2015..2023 demographic rates & cohort NRMSDs beat pyworld4
    try std.testing.expect(rep.heldout_2015_2023.pop < 0.008);  // pyworld4 v2: 0.0094
    try std.testing.expect(rep.heldout_2015_2023.p2 < 0.005);   // pyworld4 v2: 0.0116
    try std.testing.expect(rep.heldout_2015_2023.p3 < 0.005);   // pyworld4 v2: 0.0099
    try std.testing.expect(rep.heldout_2015_2023.p4 < 0.050);   // pyworld4 v2: 0.1379 (Baby Boomer ceiling!)
    try std.testing.expect(rep.heldout_2015_2023.cdr < 0.060);  // pyworld4 v4: 0.2246 (over-mortality distortion!)
    try std.testing.expect(rep.heldout_2015_2023.le < 0.015);   // pyworld4 v4: 0.0188

    // 3. 2026 forecast vs UN WPP2024 Medium projection (8.3007B, p4 = 0.8802B)
    try std.testing.expect(@abs(rep.nowcast_2026.pop_vs_un_pct) < 0.50);
    try std.testing.expect(@abs(rep.nowcast_2026.p4_vs_un_pct) < 2.00); // pyworld4 v2: +6.50%
}
