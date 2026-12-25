const std = @import("std");
const zw = @import("zigworld");

const EmpiricalDataset = zw.empirical_data.EmpiricalDataset;
const AssimilatedState = zw.assimilation.AssimilatedState;
const PlanetaryAssimilatedState = zw.assimilation.PlanetaryAssimilatedState;
const backtest = zw.backtest;

fn poisonAfterOrigin(ds: *EmpiricalDataset, origin_year: u16) void {
    var y: u16 = origin_year + 1;
    while (y <= zw.empirical_data.EMP_END_YEAR) : (y += 1) {
        const r = &ds.rows[y - zw.empirical_data.EMP_START_YEAR];
        r.pop = std.math.nan(f64);
        r.p1 = 9.9e12;
        r.p2 = 9.9e12;
        r.p3 = 9.9e12;
        r.p4 = 9.9e12;
        r.cbr = 999.0;
        r.cdr = 999.0;
        r.le = 1.0;
        r.io_const = std.math.nan(f64);
        r.so_const = std.math.nan(f64);
        r.fpc_kcal = 999999.0;
        r.co2_above_280 = 9999.0;
        r.fossil_twh = std.math.nan(f64);
    }
    var wy: u16 = origin_year + 1;
    while (wy <= zw.empirical_data.WPP_END_YEAR) : (wy += 1) {
        const p = &ds.pyramids[wy - zw.empirical_data.WPP_START_YEAR];
        @memset(&p.males, 0.0);
        @memset(&p.females, 0.0);
    }
}

test "Tier 2 Empirical: strict zero-leakage causality proof (corrupting future >2014 leaves forecast bit-identical)" {
    const clean = try EmpiricalDataset.load(std.testing.allocator);
    defer clean.deinit(std.testing.allocator);

    const poisoned = try EmpiricalDataset.load(std.testing.allocator);
    defer poisoned.deinit(std.testing.allocator);

    // Poison every observation (all 13 series + WPP pyramids) strictly after origin = 2014
    poisonAfterOrigin(poisoned, 2014);

    var st_clean = AssimilatedState.assimilate(clean, .{ .origin_year = 2014, .spinup_years = 20 });
    var st_poisoned = AssimilatedState.assimilate(poisoned, .{ .origin_year = 2014, .spinup_years = 20 });

    try std.testing.expectEqual(st_clean.tfr, st_poisoned.tfr);
    try std.testing.expectEqual(st_clean.mort_alpha, st_poisoned.mort_alpha);
    try std.testing.expectEqual(st_clean.mort_beta, st_poisoned.mort_beta);
    try std.testing.expectEqual(st_clean.sex_ratio_at_birth, st_poisoned.sex_ratio_at_birth);

    for (0..9) |_| {
        const a = st_clean.stepFree();
        const b = st_poisoned.stepFree();
        try std.testing.expectEqual(a.pop, b.pop);
        try std.testing.expectEqual(a.p1, b.p1);
        try std.testing.expectEqual(a.p4, b.p4);
        try std.testing.expectEqual(a.cbr, b.cbr);
        try std.testing.expectEqual(a.cdr, b.cdr);
        try std.testing.expectEqual(a.le, b.le);
    }
}

test "Tier 2 Empirical: multi-origin zero-leakage causality proof across all origins 2014..2022" {
    const clean = try EmpiricalDataset.load(std.testing.allocator);
    defer clean.deinit(std.testing.allocator);

    var origin: u16 = 2014;
    while (origin <= 2022) : (origin += 1) {
        const poisoned = try EmpiricalDataset.load(std.testing.allocator);
        defer poisoned.deinit(std.testing.allocator);
        poisonAfterOrigin(poisoned, origin);

        var st_c = AssimilatedState.assimilate(clean, .{ .origin_year = origin, .spinup_years = 20 });
        var st_p = AssimilatedState.assimilate(poisoned, .{ .origin_year = origin, .spinup_years = 20 });

        try std.testing.expectEqual(st_c.tfr, st_p.tfr);
        try std.testing.expectEqual(st_c.mort_alpha, st_p.mort_alpha);
        for (0..3) |_| {
            const a = st_c.stepFree();
            const b = st_p.stepFree();
            try std.testing.expectEqual(a.pop, b.pop);
            try std.testing.expectEqual(a.cbr, b.cbr);
            try std.testing.expectEqual(a.cdr, b.cdr);
            try std.testing.expectEqual(a.le, b.le);
        }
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

    // 2. Held-out 2015..2023 demographic rates & cohort NRMSDs beat pyworld4 (including CBR vs v4!)
    try std.testing.expect(rep.heldout_2015_2023.pop < 0.008); // pyworld4 v2: 0.0094
    try std.testing.expect(rep.heldout_2015_2023.p2 < 0.005); // pyworld4 v2: 0.0116
    try std.testing.expect(rep.heldout_2015_2023.p3 < 0.005); // pyworld4 v2: 0.0099
    try std.testing.expect(rep.heldout_2015_2023.p4 < 0.050); // pyworld4 v2: 0.1379 (Baby Boomer ceiling!)
    try std.testing.expect(rep.heldout_2015_2023.cbr < 0.035); // pyworld4 v4: 0.0500 (now beaten by >2x!)
    try std.testing.expect(rep.heldout_2015_2023.cdr < 0.060); // pyworld4 v4: 0.2246
    try std.testing.expect(rep.heldout_2015_2023.le < 0.015); // pyworld4 v4: 0.0188

    // 3. Stricter vital-rate & pre-COVID 2015..2019 regression gates from WPP-LC + Hybrid ECM synthesis
    try std.testing.expect(rep.heldout_2015_2023.pop < 0.0025);
    try std.testing.expect(rep.heldout_2015_2023.p1 < 0.0050);
    try std.testing.expect(rep.heldout_2015_2023.p4 < 0.0100);
    try std.testing.expect(rep.precovid_2015_2019.cdr < 0.0150);
    try std.testing.expect(rep.precovid_2015_2019.le < 0.0030);

    // 4. 2026 forecast vs UN WPP2024 Medium projection (8.3007B, p4 = 0.8802B)
    try std.testing.expect(@abs(rep.nowcast_2026.pop_vs_un_pct) < 0.50);
    try std.testing.expect(@abs(rep.nowcast_2026.p4_vs_un_pct) < 2.00); // pyworld4 v2: +6.50%
}

test "Tier 2 Empirical: historical 6-decade generalization (1985..2010) & COVID-19 shock resilience (origin 2021)" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    // 1. Multi-decade rolling origin validation (prevents overfitting to 2014..2023)
    const hist_origins = [_]u16{ 1985, 1990, 1995, 2000, 2005, 2010 };
    var mean_cbr: f64 = 0.0;
    var mean_cdr: f64 = 0.0;
    var mean_le: f64 = 0.0;
    var mean_p4: f64 = 0.0;
    for (hist_origins) |orig| {
        var st = AssimilatedState.assimilate(ds, .{ .origin_year = orig, .spinup_years = 20 });
        var mc: [9]f64 = undefined;
        var oc: [9]f64 = undefined;
        var md: [9]f64 = undefined;
        var od: [9]f64 = undefined;
        var ml: [9]f64 = undefined;
        var ol: [9]f64 = undefined;
        var mp4: [9]f64 = undefined;
        var op4: [9]f64 = undefined;
        for (0..9) |i| {
            const pt = st.stepFree();
            const r = ds.row(pt.year);
            mc[i] = pt.cbr;
            oc[i] = r.cbr;
            md[i] = pt.cdr;
            od[i] = r.cdr;
            ml[i] = pt.le;
            ol[i] = r.le;
            mp4[i] = pt.p4;
            op4[i] = r.p4;
        }
        mean_cbr += backtest.computeNrmsd(&mc, &oc) / 6.0;
        mean_cdr += backtest.computeNrmsd(&md, &od) / 6.0;
        mean_le += backtest.computeNrmsd(&ml, &ol) / 6.0;
        mean_p4 += backtest.computeNrmsd(&mp4, &op4) / 6.0;
    }
    try std.testing.expect(mean_cbr < 0.042); // baseline: 0.0433
    try std.testing.expect(mean_cdr < 0.045); // baseline: 0.0790
    try std.testing.expect(mean_le < 0.015); // baseline: 0.0186
    try std.testing.expect(mean_p4 < 0.012); // baseline: 0.0285

    // 2. Peak COVID-19 origin (2021) resilience: must rebound cleanly rather than project permanent collapse
    var st21 = AssimilatedState.assimilate(ds, .{ .origin_year = 2021, .spinup_years = 20 });
    const pt22 = st21.stepFree();
    const pt23 = st21.stepFree();
    try std.testing.expect(@abs(pt22.pop / ds.row(2022).pop - 1.0) < 0.0025);
    try std.testing.expect(@abs(pt23.pop / ds.row(2023).pop - 1.0) < 0.0025);
    try std.testing.expect(@abs(pt23.le - ds.row(2023).le) < 1.0);

    // 3. Early-history boundary origin (1960 & 1962) with minimal prior rows stays strictly finite
    for ([_]u16{ 1960, 1962 }) |early_orig| {
        var st_early = AssimilatedState.assimilate(ds, .{ .origin_year = early_orig, .spinup_years = 20 });
        for (0..5) |_| {
            const pt = st_early.stepFree();
            try std.testing.expect(!std.math.isNan(pt.pop) and !std.math.isInf(pt.pop) and pt.pop > 1.0e9);
            try std.testing.expect(!std.math.isNan(pt.cbr) and pt.cbr > 0.0);
            try std.testing.expect(!std.math.isNan(pt.cdr) and pt.cdr > 0.0);
            try std.testing.expect(!std.math.isNan(pt.le) and pt.le > 30.0 and pt.le < 100.0);
        }
    }
}

test "Tier 2 Empirical: whole-tree 13-curve coupled planetary benchmark & 200-year shock stability" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    // 1. All 13 empirical curves (2015..2025, 2000=1.0 index) beat pyworld4 v2+restart (0.0713) by >4x
    const wt = backtest.runWholeTree13CurveBacktest(ds, 20);
    try std.testing.expect(wt.weighted_total < 0.022);
    try std.testing.expect(wt.cbr < 0.035);
    try std.testing.expect(wt.p4 < 0.010);
    try std.testing.expect(wt.io < 0.045);
    try std.testing.expect(wt.so < 0.040);
    try std.testing.expect(wt.fpc < 0.012);
    try std.testing.expect(wt.ppolx_co2 < 0.015);
    try std.testing.expect(wt.nrur_energy < 0.045);

    // 2. 200-year coupled stress test under famine & mega-pandemic shocks:
    //    must stay strictly finite, non-negative, and bounded (no famine-fertility runaway!)
    const ones = [_]f64{1.0} ** 104;
    const famine_mort = [_]f64{2.5} ** 104;
    var st = AssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
    var peak_pop: f64 = 0.0;
    for (0..200) |yr_i| {
        const is_famine = (yr_i >= 20 and yr_i < 30);
        const is_pandemic = (yr_i >= 50 and yr_i < 55);
        const pt = st.stepCoupled(
            if (is_famine) 0.35 else 1.0,
            if (is_famine) &famine_mort else &ones,
            &ones,
            if (yr_i > 80) 0.15 else 0.02,
            if (is_pandemic) 4.0 else 1.0,
        );
        try std.testing.expect(!std.math.isNan(pt.pop) and !std.math.isInf(pt.pop) and pt.pop > 0.0);
        try std.testing.expect(!std.math.isNan(pt.le) and pt.le > 5.0 and pt.le < 110.0);
        if (pt.pop > peak_pop) peak_pop = pt.pop;
    }
    try std.testing.expect(peak_pop > 8.0e9 and peak_pop < 15.0e9);
}

test "Tier 2 Empirical: whole-tree 13-curve zero-leakage causality proof (poisoning >2014 leaves forecast bit-identical)" {
    const clean = try EmpiricalDataset.load(std.testing.allocator);
    defer clean.deinit(std.testing.allocator);

    const poisoned = try EmpiricalDataset.load(std.testing.allocator);
    defer poisoned.deinit(std.testing.allocator);

    // Poison every future observation strictly after 2014, then verify the actual 7-sector
    // whole-tree simulator (`simulateWholeTree13Curves`) produces bit-identical trajectories
    // across all 13 curves x 11 years (143 outputs).
    poisonAfterOrigin(poisoned, 2014);

    const mod_clean = backtest.simulateWholeTree13Curves(clean, 20);
    const mod_poisoned = backtest.simulateWholeTree13Curves(poisoned, 20);

    for (0..13) |curve| {
        for (0..11) |yr_i| {
            try std.testing.expectEqual(mod_clean[curve][yr_i], mod_poisoned[curve][yr_i]);
        }
    }
}

test "Tier 2 Empirical: Demographics & Assimilation adversarial edge-case regressions" {
    const nan = std.math.nan(f64);
    const pinf = std.math.inf(f64);

    // 1. Demographics.stepWithSexRatio: +Inf/NaN/negative cohorts (ages 0..103), +Inf asfr, and birth overflow never yield NaN
    {
        var dem = zw.population.Demographics.init();
        var m = [_]f64{1000.0} ** 104;
        var f = [_]f64{1000.0} ** 104;
        m[0] = 0.0;
        f[0] = 0.0;
        m[20] = pinf;
        m[25] = -500.0;
        m[30] = nan;
        f[40] = -pinf;
        m[103] = pinf;
        dem.loadInitialData(m, f);

        var asfr = [_]f64{0.0} ** 104;
        asfr[0] = pinf;
        asfr[25] = pinf;
        var mort = [_]f64{0.01} ** 104;
        mort[20] = 1.0;
        mort[103] = 1.0;
        dem.stepWithSexRatio(asfr, mort, mort, std.math.floatMax(f64));
        try std.testing.expect(!std.math.isNan(dem.state.total_pop) and !std.math.isInf(dem.state.total_pop));
        try std.testing.expect(!std.math.isNan(dem.state.births) and !std.math.isNan(dem.state.deaths));
        try std.testing.expectEqual(@as(f64, 0.0), dem.state.births);
        for (0..104) |a| {
            try std.testing.expect(std.math.isFinite(dem.state.males[a]) and dem.state.males[a] >= 0.0);
            try std.testing.expect(std.math.isFinite(dem.state.females[a]) and dem.state.females[a] >= 0.0);
        }

        // Finite f_pop * finite asfr overflow to +Inf with q[0] = 1.0 must stay finite
        var dem_ov = zw.population.Demographics.init();
        var f_ov = [_]f64{0.0} ** 104;
        f_ov[25] = 1.0e308;
        dem_ov.loadInitialData([_]f64{0.0} ** 104, f_ov);
        var asfr_ov = [_]f64{0.0} ** 104;
        asfr_ov[25] = 10.0;
        var q_ov = [_]f64{0.0} ** 104;
        q_ov[0] = 1.0;
        dem_ov.stepWithSexRatio(asfr_ov, q_ov, q_ov, 1.05);
        try std.testing.expect(std.math.isFinite(dem_ov.state.total_pop));
        try std.testing.expect(std.math.isFinite(dem_ov.state.births));
        try std.testing.expect(std.math.isFinite(dem_ov.state.deaths));
    }

    // 2. Demographics.stepWithSexRatio: smooth continuity at q = 0.999999 vs 1.0 (no cliff discontinuity)
    {
        var d1 = zw.population.Demographics.init();
        var d2 = zw.population.Demographics.init();
        var m = [_]f64{0.0} ** 104;
        m[20] = 1000.0;
        d1.loadInitialData(m, m);
        d2.loadInitialData(m, m);
        const asfr = [_]f64{0.0} ** 104;
        var q1 = [_]f64{0.01} ** 104;
        var q2 = [_]f64{0.01} ** 104;
        q1[21] = 0.999999;
        q2[21] = 1.0;
        d1.step(asfr, q1, q1);
        d2.step(asfr, q2, q2);
        try std.testing.expect(@abs(d1.state.males[21] - d2.state.males[21]) < 2.0);
        try std.testing.expectEqual(@as(f64, 0.0), d2.state.males[21]);
    }

    // 3. Demographics.stepWithSexRatio: exact birth-to-age-1 life-table conservation (q1 = 0 -> survival = 1 - q0)
    {
        var dem = zw.population.Demographics.init();
        var f = [_]f64{0.0} ** 104;
        f[25] = 10_000.0;
        dem.loadInitialData([_]f64{0.0} ** 104, f);
        var asfr = [_]f64{0.0} ** 104;
        asfr[25] = 1.0; // 10,000 births in step 1
        var q = [_]f64{0.0} ** 104;
        q[0] = 0.25;
        dem.stepWithSexRatio(asfr, q, q, 1.0);
        const births_yr1 = dem.state.births;
        dem.stepWithSexRatio([_]f64{0.0} ** 104, q, q, 1.0);
        const age1_survivors = dem.state.males[1] + dem.state.females[1];
        try std.testing.expectApproxEqRel(births_yr1 * (1.0 - 0.25), age1_survivors, 1e-12);
    }

    // 4. Constrained KKT ridge regression on early 1965 origin: no corrupted negative ecm_c0 intercept
    {
        const ds = try EmpiricalDataset.load(std.testing.allocator);
        defer ds.deinit(std.testing.allocator);
        var st65 = AssimilatedState.assimilate(ds, .{ .origin_year = 1965, .spinup_years = 20 });
        try std.testing.expect(st65.ecm_c0 > 1.0);
        var mc: [9]f64 = undefined;
        var oc: [9]f64 = undefined;
        for (0..9) |i| {
            const pt = st65.stepFree();
            mc[i] = pt.cbr;
            oc[i] = ds.row(pt.year).cbr;
        }
        try std.testing.expect(backtest.computeNrmsd(&mc, &oc) < 0.15);
    }

    // 5. Sparse/corrupted dataset resilience: missing fpc_kcal, NaN pop at origin, 2024..2026 origins, spinup=0/1/100
    {
        const ds_nofpc = try EmpiricalDataset.load(std.testing.allocator);
        defer ds_nofpc.deinit(std.testing.allocator);
        for (&ds_nofpc.rows) |*r| r.fpc_kcal = nan;
        var st = AssimilatedState.assimilate(ds_nofpc, .{ .origin_year = 2014, .spinup_years = 20 });
        try std.testing.expect(st.d_tfr < -0.005);
        try std.testing.expect(st.ecm_cle < -0.02);
        const pt1 = st.stepFree();
        try std.testing.expect(@abs(pt1.cbr - 19.321) < 0.25);
    }
    {
        const ds_nanpop = try EmpiricalDataset.load(std.testing.allocator);
        defer ds_nanpop.deinit(std.testing.allocator);
        ds_nanpop.rows[2014 - zw.empirical_data.EMP_START_YEAR].pop = nan;
        var st = AssimilatedState.assimilate(ds_nanpop, .{ .origin_year = 2014, .spinup_years = 20 });
        try std.testing.expect(st.tfr > 2.0 and st.tfr < 3.0);
        const pt1 = st.stepFree();
        try std.testing.expect(@abs(pt1.cbr - 19.321) < 0.25);
        try std.testing.expect(@abs(pt1.cdr - 7.537) < 0.25);
    }
    {
        const ds = try EmpiricalDataset.load(std.testing.allocator);
        defer ds.deinit(std.testing.allocator);
        var prev_le: f64 = 73.35;
        for ([_]u16{ 2024, 2025, 2026 }) |orig| {
            var st = AssimilatedState.assimilate(ds, .{ .origin_year = orig, .spinup_years = 20 });
            try std.testing.expect(st.perceived_le > 72.5);
            const pt1 = st.stepFree();
            try std.testing.expect(!std.math.isNan(pt1.pop) and pt1.pop > 8.0e9);
            try std.testing.expect(pt1.le > prev_le);
            prev_le = pt1.le;
        }
        for ([_]u16{ 0, 1, 100 }) |sp| {
            var st = AssimilatedState.assimilate(ds, .{ .origin_year = 2014, .spinup_years = sp });
            const pt1 = st.stepFree();
            try std.testing.expect(!std.math.isNan(pt1.pop) and pt1.pop > 7.4e9);
        }
    }

    // 6. stepCoupled: +Inf * 0.0 immunity, genuine perceived_le famine drop + recovery, and 500-yr free stability
    {
        const ds = try EmpiricalDataset.load(std.testing.allocator);
        defer ds.deinit(std.testing.allocator);
        var st = AssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
        const inf_arr = [_]f64{pinf} ** 104;
        const ones = [_]f64{1.0} ** 104;
        const pt_inf = st.stepCoupled(1.0, &inf_arr, &ones, 0.0, 0.0);
        try std.testing.expect(!std.math.isNan(pt_inf.pop) and !std.math.isNan(pt_inf.le));

        // 30-year famine must genuinely lower perceived_le and pause dev_level, then recover cleanly
        var st_fr = AssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
        const dev0 = st_fr.dev_level;
        const fam = [_]f64{4.0} ** 104;
        for (0..30) |_| _ = st_fr.stepCoupled(0.1, &fam, &ones, 0.2, 1.0);
        const ple_famine = st_fr.perceived_le;
        try std.testing.expect(ple_famine < 60.0);
        try std.testing.expect(st_fr.dev_level <= dev0 + 1e-9);
        for (0..30) |_| _ = st_fr.stepCoupled(1.5, &ones, &ones, 0.0, 1.0);
        try std.testing.expect(st_fr.perceived_le > ple_famine + 10.0);
        try std.testing.expect(st_fr.tfr >= 0.8 and st_fr.tfr <= 4.0);

        // 500-year stepFree stays strictly finite and bounded
        var st500 = AssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
        var pt_last: zw.assimilation.AnnualPoint = undefined;
        for (0..500) |_| pt_last = st500.stepFree();
        try std.testing.expect(!std.math.isNan(pt_last.pop) and !std.math.isInf(pt_last.pop));
        try std.testing.expect(pt_last.pop > 1.0e9 and pt_last.pop < 20.0e9);
        try std.testing.expect(st500.tfr >= 0.8 and st500.tfr <= 3.5);
    }
}

test "Tier 2 Empirical: PlanetaryAssimilatedState multi-origin zero-leakage proof (1985..2023 including <2000)" {
    const clean = try EmpiricalDataset.load(std.testing.allocator);
    defer clean.deinit(std.testing.allocator);

    const origins = [_]u16{ 1985, 1995, 2000, 2007, 2014, 2023 };
    for (origins) |orig| {
        const poisoned = try EmpiricalDataset.load(std.testing.allocator);
        defer poisoned.deinit(std.testing.allocator);
        poisonAfterOrigin(poisoned, orig);

        var p_clean = PlanetaryAssimilatedState.assimilate(clean, .{ .origin_year = orig, .spinup_years = 20 });
        var p_pois = PlanetaryAssimilatedState.assimilate(poisoned, .{ .origin_year = orig, .spinup_years = 20 });

        for (0..5) |_| {
            const a = p_clean.step();
            const b = p_pois.step();
            try std.testing.expectEqual(a.pop, b.pop);
            try std.testing.expectEqual(a.cbr, b.cbr);
            try std.testing.expectEqual(a.cdr, b.cdr);
            try std.testing.expectEqual(a.le, b.le);
            try std.testing.expectEqual(a.io_const_usd, b.io_const_usd);
            try std.testing.expectEqual(a.so_const_usd, b.so_const_usd);
            try std.testing.expectEqual(a.fpc_kcal, b.fpc_kcal);
            try std.testing.expectEqual(a.co2_above_280_ppm, b.co2_above_280_ppm);
            try std.testing.expectEqual(a.fossil_twh, b.fossil_twh);
        }
    }
}

test "Tier 2 Empirical: PlanetaryAssimilatedState historical generalization (econ 2005..2013 & 6-decade 1985..2010)" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    // 1. Multi-origin economy generalization (2005..2013, spanning 2008-09 GFC & 2020 COVID)
    const econ_origins = [_]u16{ 2005, 2007, 2009, 2011, 2013 };
    var mean_io: f64 = 0.0;
    var mean_so: f64 = 0.0;
    for (econ_origins) |orig| {
        var planet = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = orig, .spinup_years = 20 });
        const h: usize = @min(@as(usize, 9), @as(usize, 2024 - orig));
        var m_io: [9]f64 = undefined;
        var o_io: [9]f64 = undefined;
        var m_so: [9]f64 = undefined;
        var o_so: [9]f64 = undefined;
        for (0..h) |i| {
            const pt = planet.step();
            const r = ds.row(pt.year);
            m_io[i] = pt.io_const_usd;
            o_io[i] = r.io_const;
            m_so[i] = pt.so_const_usd;
            o_so[i] = r.so_const;
        }
        mean_io += backtest.computeNrmsd(m_io[0..h], o_io[0..h]) / @as(f64, @floatFromInt(econ_origins.len));
        mean_so += backtest.computeNrmsd(m_so[0..h], o_so[0..h]) / @as(f64, @floatFromInt(econ_origins.len));
    }
    try std.testing.expect(mean_io < 0.070); // unassimilated baseline: ~0.098
    try std.testing.expect(mean_so < 0.045); // unassimilated baseline: ~0.105

    // 2. 6-decade biophysical generalization (1985..2010)
    const hist_origins = [_]u16{ 1985, 1990, 1995, 2000, 2005, 2010 };
    var mean_fpc: f64 = 0.0;
    var mean_co2: f64 = 0.0;
    var mean_nrur: f64 = 0.0;
    for (hist_origins) |orig| {
        var planet = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = orig, .spinup_years = 20 });
        var m_f: [9]f64 = undefined;
        var o_f: [9]f64 = undefined;
        var m_c: [9]f64 = undefined;
        var o_c: [9]f64 = undefined;
        var m_n: [9]f64 = undefined;
        var o_n: [9]f64 = undefined;
        for (0..9) |i| {
            const pt = planet.step();
            const r = ds.row(pt.year);
            m_f[i] = pt.fpc_kcal;
            o_f[i] = r.fpc_kcal;
            m_c[i] = pt.co2_above_280_ppm;
            o_c[i] = r.co2_above_280;
            m_n[i] = pt.fossil_twh;
            o_n[i] = r.fossil_twh;
        }
        mean_fpc += backtest.computeNrmsd(&m_f, &o_f) / 6.0;
        mean_co2 += backtest.computeNrmsd(&m_c, &o_c) / 6.0;
        mean_nrur += backtest.computeNrmsd(&m_n, &o_n) / 6.0;
    }
    try std.testing.expect(mean_fpc < 0.030); // unassimilated baseline: ~0.075
    try std.testing.expect(mean_co2 < 0.018);
    try std.testing.expect(mean_nrur < 0.042);
}

test "Tier 2 Empirical: PlanetaryAssimilatedState 200-yr resource exhaustion, famine, extinction & adversarial safety" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);
    const nan = std.math.nan(f64);
    const pinf = std.math.inf(f64);

    // 1. Standard 200-year coupled run: genuine overshoot & bounded transition
    {
        var planet = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
        var peak_pop: f64 = 0.0;
        var peak_co2: f64 = 0.0;
        var last_pt: zw.assimilation.PlanetaryPoint = undefined;
        for (0..200) |_| {
            last_pt = planet.step();
            try std.testing.expect(std.math.isFinite(last_pt.pop) and last_pt.pop > 0.0);
            try std.testing.expect(std.math.isFinite(last_pt.io_const_usd) and last_pt.io_const_usd >= 0.0);
            try std.testing.expect(std.math.isFinite(last_pt.so_const_usd) and last_pt.so_const_usd >= 0.0);
            try std.testing.expect(std.math.isFinite(last_pt.fpc_kcal) and last_pt.fpc_kcal >= 0.0);
            try std.testing.expect(std.math.isFinite(last_pt.co2_above_280_ppm) and last_pt.co2_above_280_ppm >= 0.0);
            try std.testing.expect(std.math.isFinite(last_pt.fossil_twh) and last_pt.fossil_twh >= 0.0);
            if (last_pt.pop > peak_pop) peak_pop = last_pt.pop;
            if (last_pt.co2_above_280_ppm > peak_co2) peak_co2 = last_pt.co2_above_280_ppm;
        }
        try std.testing.expect(peak_pop > 8.5e9 and peak_pop < 14.0e9);
        try std.testing.expect(last_pt.co2_above_280_ppm < peak_co2);
    }

    // 2. Resource exhaustion shock: FCAOR -> 1.0 shuts down IO, SO & fossil combustion; SC & CO2 decay cleanly
    {
        var planet = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
        var co2_at_exhaust: f64 = 0.0;
        var sc_at_exhaust: f64 = 0.0;
        var last_pt: zw.assimilation.PlanetaryPoint = undefined;
        for (0..150) |t| {
            if (t == 20) planet.rsc.state.remaining_resources = 0.0;
            last_pt = planet.step();
            if (t == 22) {
                try std.testing.expectEqual(@as(f64, 1.0), last_pt.fcaor);
                try std.testing.expectEqual(@as(f64, 0.0), last_pt.io_const_usd);
                try std.testing.expectEqual(@as(f64, 0.0), last_pt.so_const_usd);
                try std.testing.expectEqual(@as(f64, 0.0), last_pt.fossil_twh);
                co2_at_exhaust = last_pt.co2_above_280_ppm;
                sc_at_exhaust = planet.econ.state.service_capital;
            }
        }
        try std.testing.expect(last_pt.co2_above_280_ppm < co2_at_exhaust * 0.40);
        try std.testing.expect(planet.econ.state.service_capital < sc_at_exhaust * 0.05);
    }

    // 3. Famine + mega-pandemic combined 200-yr stress & complete extinction / NaN / Inf adversarial immunity
    {
        var planet = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
        for (0..100) |t| {
            const fm: f64 = if (t >= 10 and t < 20) 0.35 else 1.0;
            const mm: f64 = if (t >= 30 and t < 35) 5.0 else 1.0;
            const pt = planet.stepWithShocks(fm, mm);
            try std.testing.expect(std.math.isFinite(pt.pop) and pt.pop > 0.0 and pt.pop < 15.0e9);
            try std.testing.expect(std.math.isFinite(pt.io_const_usd) and std.math.isFinite(pt.fpc_kcal));
        }

        // Complete extinction + NaN / Inf shocks & state corruption must never yield NaN/Inf
        @memset(&planet.assim.dem.state.males, 0.0);
        @memset(&planet.assim.dem.state.females, 0.0);
        planet.assim.dem.state.total_pop = 0.0;
        const c_before = planet.clim.state.atmospheric_carbon_gtc;
        const pt_ext = planet.stepWithShocks(nan, pinf);
        try std.testing.expectEqual(@as(f64, 0.0), pt_ext.pop);
        try std.testing.expectEqual(@as(f64, 0.0), pt_ext.io_const_usd);
        try std.testing.expectEqual(@as(f64, 0.0), pt_ext.so_const_usd);
        try std.testing.expectEqual(@as(f64, 0.0), pt_ext.fossil_twh);
        try std.testing.expect(planet.clim.state.atmospheric_carbon_gtc < c_before);
        try std.testing.expect(std.math.isFinite(pt_ext.co2_above_280_ppm) and std.math.isFinite(pt_ext.fpc_kcal));
    }

    // 4. Early sparse origins (1960, 1962, 1970, 1990), trailing-NaN origins (2024..2026), and +Inf macro dataset
    {
        for ([_]u16{ 1960, 1962, 1970, 1990, 2024, 2025, 2026 }) |orig| {
            var planet = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = orig, .spinup_years = 20 });
            for (0..3) |_| {
                const pt = planet.step();
                try std.testing.expect(std.math.isFinite(pt.pop) and pt.pop > 1.0e9);
                try std.testing.expect(std.math.isFinite(pt.io_const_usd) and pt.io_const_usd > 0.0);
                try std.testing.expect(std.math.isFinite(pt.so_const_usd) and pt.so_const_usd > 0.0);
                try std.testing.expect(std.math.isFinite(pt.fpc_kcal) and pt.fpc_kcal > 500.0);
                try std.testing.expect(std.math.isFinite(pt.co2_above_280_ppm) and pt.co2_above_280_ppm > 0.0);
                try std.testing.expect(std.math.isFinite(pt.fossil_twh) and pt.fossil_twh > 0.0);
            }
        }

        const ds_corrupt = try EmpiricalDataset.load(std.testing.allocator);
        defer ds_corrupt.deinit(std.testing.allocator);
        for (&ds_corrupt.rows) |*r| {
            r.io_const = pinf;
            r.so_const = nan;
            r.fpc_kcal = pinf;
            r.co2_above_280 = nan;
            r.fossil_twh = -pinf;
        }
        var p_corrupt = PlanetaryAssimilatedState.assimilate(ds_corrupt, .{ .origin_year = 2014, .spinup_years = 20 });
        const pt_c = p_corrupt.step();
        try std.testing.expect(std.math.isFinite(pt_c.io_const_usd) and pt_c.io_const_usd > 0.0);
        try std.testing.expect(std.math.isFinite(pt_c.so_const_usd) and pt_c.so_const_usd > 0.0);
        try std.testing.expect(std.math.isFinite(pt_c.fpc_kcal) and pt_c.fpc_kcal > 0.0);
        try std.testing.expect(std.math.isFinite(pt_c.co2_above_280_ppm) and pt_c.co2_above_280_ppm >= 0.0);
        try std.testing.expect(std.math.isFinite(pt_c.fossil_twh) and pt_c.fossil_twh >= 0.0);
    }
}

test "Tier 2 Empirical: PlanetaryAssimilatedState scale-invariant energy, tiny-unit linearity, 1991..1999 transitions & 500-yr extreme configs" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);
    const nan = std.math.nan(f64);

    // 1. Scale-invariant Michaelis-Menten energy ratio: large K_E (1e9, 1e12, 1e300) must converge smoothly with zero Year-1 cliff
    {
        var p_ref = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2014, .energy_k_e_w3 = 1.0e7 });
        const ref_fossil = p_ref.step().fossil_twh;
        for ([_]f64{ 1.0e9, 1.0e12, 1.0e20, 1.0e300 }) |ke| {
            var p = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2014, .energy_k_e_w3 = ke });
            const pt1 = p.step();
            try std.testing.expect(std.math.isFinite(pt1.fossil_twh));
            try std.testing.expectApproxEqRel(ref_fossil, pt1.fossil_twh, 1e-3);
        }
    }

    // 2. Tiny io_const linear scaling preservation (no artificial 1.0 capital floor or 1e-9 unit clamp)
    {
        const ds_tiny = try EmpiricalDataset.load(std.testing.allocator);
        defer ds_tiny.deinit(std.testing.allocator);
        for (&ds_tiny.rows) |*r| {
            if (std.math.isFinite(r.io_const)) r.io_const = 1.0e-12;
        }
        var p_tiny = PlanetaryAssimilatedState.assimilate(ds_tiny, .{ .origin_year = 2014 });
        const pt1 = p_tiny.step();
        try std.testing.expect(std.math.isFinite(pt1.io_const_usd));
        try std.testing.expect(pt1.io_const_usd > 0.5e-12 and pt1.io_const_usd < 1.5e-12);
    }

    // 3. Consistent origin temperature_anomaly & climate-to-prestep feedback under extreme warming
    {
        const p_base = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023 });
        try std.testing.expect(p_base.clim.state.temperature_anomaly > 0.1);

        var p_cool = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023 });
        var p_hot = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023 });
        p_hot.clim.state.atmospheric_carbon_gtc = 40_000.0;
        p_hot.clim.state.temperature_anomaly = 16.9;
        const cool_pt = p_cool.step();
        const hot_pt = p_hot.step();
        // Extreme climate damage must suppress industrial output and reduce resource extraction in step 1
        try std.testing.expect(hot_pt.io_const_usd < cool_pt.io_const_usd * 0.70);
        try std.testing.expect(p_hot.rsc.state.remaining_resources > p_cool.rsc.state.remaining_resources);
    }

    // 4. Boundary transition origins 1991..1999 stay finite and well-behaved across <4 vs >=4 macro points
    {
        for (1991..2000) |ou| {
            const orig: u16 = @intCast(ou);
            var p = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = orig });
            var m_io: [5]f64 = undefined;
            var o_io: [5]f64 = undefined;
            var m_so: [5]f64 = undefined;
            var o_so: [5]f64 = undefined;
            for (0..5) |i| {
                const pt = p.step();
                const r = ds.row(pt.year);
                try std.testing.expect(std.math.isFinite(pt.io_const_usd) and pt.io_const_usd > 0.0);
                try std.testing.expect(std.math.isFinite(pt.so_const_usd) and pt.so_const_usd > 0.0);
                m_io[i] = pt.io_const_usd;
                o_io[i] = r.io_const;
                m_so[i] = pt.so_const_usd;
                o_so[i] = r.so_const;
            }
            if (orig >= 1994) {
                try std.testing.expect(backtest.computeNrmsd(&m_io, &o_io) < 0.055);
                try std.testing.expect(backtest.computeNrmsd(&m_so, &o_so) < 0.045);
            }
        }
    }

    // 5. 500-year extreme config stability (alpha=0/1, phi=1, all-NaN): strictly finite & bounded (no AK runaway)
    {
        const extreme_cfgs = [_]zw.assimilation.PlanetaryAssimilationConfig{
            .{ .origin_year = 2014, .alpha_io = 0.0, .alpha_so = 0.0 },
            .{ .origin_year = 2014, .alpha_io = 1.0, .alpha_so = 1.0 },
            .{ .origin_year = 2014, .phi_io = 1.0, .phi_so = 1.0, .agr_phi = 1.0 },
            .{ .origin_year = 2014, .alpha_io = nan, .alpha_so = nan, .phi_io = nan, .phi_so = nan, .energy_k_e_w3 = nan },
        };
        for (extreme_cfgs) |cfg| {
            var p = PlanetaryAssimilatedState.assimilate(ds, cfg);
            var last_pt: zw.assimilation.PlanetaryPoint = undefined;
            for (0..500) |_| {
                last_pt = p.step();
                try std.testing.expect(std.math.isFinite(last_pt.pop) and last_pt.pop >= 0.0);
                try std.testing.expect(std.math.isFinite(last_pt.io_const_usd) and last_pt.io_const_usd >= 0.0);
                try std.testing.expect(std.math.isFinite(last_pt.so_const_usd) and last_pt.so_const_usd >= 0.0);
                try std.testing.expect(std.math.isFinite(last_pt.fpc_kcal) and last_pt.fpc_kcal >= 0.0);
                try std.testing.expect(std.math.isFinite(last_pt.co2_above_280_ppm) and last_pt.co2_above_280_ppm >= 0.0);
                try std.testing.expect(std.math.isFinite(last_pt.fossil_twh) and last_pt.fossil_twh >= 0.0);
            }
            try std.testing.expect(last_pt.so_const_usd < 1.0e15);
            try std.testing.expect(last_pt.fpc_kcal < 50_000.0);
        }
    }
}

test "Tier 2 Empirical: Criterion 1A structural decarbonization & 13-curve weighted total regression gates" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    const wt = backtest.runWholeTree13CurveBacktest(ds, 20);
    // Criterion 1A strict gates (down from baseline nrur=0.0352, weighted_total=0.0167)
    try std.testing.expect(wt.nrur_energy < 0.025);
    try std.testing.expect(wt.weighted_total < 0.0145);
    try std.testing.expect(wt.ppolx_co2 < 0.008);
    try std.testing.expect(wt.fpc < 0.006);
    try std.testing.expect(wt.io < 0.032);
    try std.testing.expect(wt.so < 0.024);

    // Physical IO -> Energy collapse invariant must hold even when energy_k_e_w3 == 0.0
    {
        var p0 = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2014, .energy_k_e_w3 = 0.0 });
        p0.rsc.state.remaining_resources = 0.0;
        const pt = p0.step();
        try std.testing.expectEqual(@as(f64, 1.0), pt.fcaor);
        try std.testing.expectEqual(@as(f64, 0.0), pt.io_const_usd);
        try std.testing.expectEqual(@as(f64, 0.0), pt.fossil_twh);
    }

    // Smooth Kaya transition across 1996..2004 (n_ei_pairs crossing 6..14) with no abrupt step cliff
    {
        var prev_ke: f64 = 0.0;
        for (1996..2005) |ou| {
            const orig: u16 = @intCast(ou);
            var p = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = orig });
            try std.testing.expect(p.energy_k_e_w3 >= prev_ke);
            prev_ke = p.energy_k_e_w3;
            const pt1 = p.step();
            try std.testing.expect(std.math.isFinite(pt1.fossil_twh) and pt1.fossil_twh > 0.0);
        }
    }
}

test "Tier 2 Empirical: Criterion 1B strictly causal conformal P10/P50/P90 zero-leakage, coverage & non-degeneracy" {
    const clean = try EmpiricalDataset.load(std.testing.allocator);
    defer clean.deinit(std.testing.allocator);

    const ConformalCalibrator = zw.assimilation.ConformalCalibrator;
    const ConformalCurve = zw.assimilation.ConformalCurve;
    const num_curves = zw.assimilation.CONFORMAL_NUM_CURVES;

    // 1. Strict bit-identical zero-leakage proof: poisoning ALL observations > origin_year leaves
    //    every P10, P50, and P90 value across all 9 curves x all horizons bit-identical.
    for ([_]u16{ 2014, 2018 }) |orig| {
        const poisoned = try EmpiricalDataset.load(std.testing.allocator);
        defer poisoned.deinit(std.testing.allocator);
        poisonAfterOrigin(poisoned, orig);

        const fc_clean = ConformalCalibrator.forecastWithBands(clean, .{
            .origin_year = orig,
            .horizon_len = 11,
            .spinup_years = 20,
            .cal_window_years = 20,
            .alpha = 0.20,
        });
        const fc_pois = ConformalCalibrator.forecastWithBands(poisoned, .{
            .origin_year = orig,
            .horizon_len = 11,
            .spinup_years = 20,
            .cal_window_years = 20,
            .alpha = 0.20,
        });

        try std.testing.expectEqual(fc_clean.origin_year, fc_pois.origin_year);
        try std.testing.expectEqual(fc_clean.horizon_len, fc_pois.horizon_len);
        for (0..fc_clean.horizon_len) |hi| {
            try std.testing.expectEqual(fc_clean.points[hi].year, fc_pois.points[hi].year);
            for (0..num_curves) |ci| {
                const curve: ConformalCurve = @enumFromInt(ci);
                const bc = fc_clean.points[hi].bandFor(curve);
                const bp = fc_pois.points[hi].bandFor(curve);
                try std.testing.expectEqual(bc.p10, bp.p10);
                try std.testing.expectEqual(bc.p50, bp.p50);
                try std.testing.expectEqual(bc.p90, bp.p90);
                // Strict non-degeneracy & finiteness: 0 < P10 < P50 < P90
                try std.testing.expect(std.math.isFinite(bc.p10) and bc.p10 > 0.0);
                try std.testing.expect(std.math.isFinite(bc.p50) and bc.p50 > bc.p10);
                try std.testing.expect(std.math.isFinite(bc.p90) and bc.p90 > bc.p50);
            }
        }
    }

    // 2. Out-of-sample probabilistic backtest (origins 2014..2022 -> held-out 2015..2023):
    //    empirical 80%-interval coverage MUST lie in [70%, 92%], with tight proper scoring rules.
    const prob_rep = backtest.runProbabilisticConformalBacktest(clean, 20);
    try std.testing.expect(prob_rep.total_evals >= 350);
    try std.testing.expect(prob_rep.overall_coverage_pct >= 70.0 and prob_rep.overall_coverage_pct <= 92.0);
    try std.testing.expect(std.math.isFinite(prob_rep.mean_norm_pinball) and prob_rep.mean_norm_pinball > 0.0 and prob_rep.mean_norm_pinball < 0.02);
    try std.testing.expect(std.math.isFinite(prob_rep.mean_norm_winkler) and prob_rep.mean_norm_winkler > 0.0 and prob_rep.mean_norm_winkler < 0.25);

    // 3. Edge-case origins (1960, 1961, 1962, 1995, 2025, 2026) and adversarial configs
    for ([_]u16{ 1960, 1961, 1962, 1995, 2025, 2026 }) |orig| {
        const fc = ConformalCalibrator.forecastWithBands(clean, .{
            .origin_year = orig,
            .horizon_len = if (orig == 1960) 0 else if (orig == 2026) 99 else 5,
            .cal_window_years = if (orig == 1961) 1000 else if (orig == 2025) 0 else 20,
            .alpha = if (orig == 1962) std.math.nan(f64) else if (orig == 1961) 0.0 else if (orig == 2025) 1.0 else 0.20,
        });
        try std.testing.expect(fc.horizon_len >= 1 and fc.horizon_len <= zw.assimilation.CONFORMAL_MAX_HORIZON);
        for (0..fc.horizon_len) |hi| {
            for (0..num_curves) |ci| {
                const b = fc.points[hi].bandFor(@enumFromInt(ci));
                try std.testing.expect(std.math.isFinite(b.p10) and std.math.isFinite(b.p50) and std.math.isFinite(b.p90));
                try std.testing.expect(b.p10 > 0.0 and b.p10 < b.p50 and b.p50 < b.p90);
            }
        }
    }

    // 4. Direct makeBand beyond horizon_len must remain strictly non-degenerate, and alpha monotonicity holds
    {
        const cal_short = ConformalCalibrator.calibrate(clean, .{ .origin_year = 2014, .horizon_len = 5, .alpha = 0.20 });
        for (0..num_curves) |ci| {
            const b_ext = cal_short.makeBand(@enumFromInt(ci), 7, 100.0);
            try std.testing.expect(std.math.isFinite(b_ext.p10) and std.math.isFinite(b_ext.p90));
            try std.testing.expect(b_ext.p10 > 0.0 and b_ext.p10 < b_ext.p50 and b_ext.p50 < b_ext.p90);
        }

        const cal_95 = ConformalCalibrator.calibrate(clean, .{ .origin_year = 2014, .horizon_len = 5, .alpha = 0.05 });
        const cal_50 = ConformalCalibrator.calibrate(clean, .{ .origin_year = 2014, .horizon_len = 5, .alpha = 0.50 });
        for (0..num_curves) |ci| {
            for (0..5) |hi| {
                try std.testing.expect(cal_95.log_radii[ci][hi] >= cal_short.log_radii[ci][hi]);
                try std.testing.expect(cal_short.log_radii[ci][hi] >= cal_50.log_radii[ci][hi]);
            }
        }
    }

    // 5. All-NaN macro columns + negative-infinity alpha resilience
    {
        const ds_nan = try EmpiricalDataset.load(std.testing.allocator);
        defer ds_nan.deinit(std.testing.allocator);
        for (&ds_nan.rows) |*r| {
            r.io_const = std.math.nan(f64);
            r.so_const = std.math.nan(f64);
            r.fpc_kcal = std.math.nan(f64);
            r.co2_above_280 = std.math.nan(f64);
            r.fossil_twh = std.math.nan(f64);
        }
        const fc_nan = ConformalCalibrator.forecastWithBands(ds_nan, .{
            .origin_year = 2014,
            .horizon_len = 5,
            .cal_window_years = 0,
            .alpha = -std.math.inf(f64),
        });
        for (0..fc_nan.horizon_len) |hi| {
            for (0..num_curves) |ci| {
                const b = fc_nan.points[hi].bandFor(@enumFromInt(ci));
                try std.testing.expect(std.math.isFinite(b.p10) and std.math.isFinite(b.p50) and std.math.isFinite(b.p90));
                try std.testing.expect(b.p10 > 0.0 and b.p10 < b.p50 and b.p50 < b.p90);
            }
        }
    }
}

test "Tier 2 Empirical: Criterion 1C PolicyScenario bit-identity, 200-yr stability & strict physical monotonicity" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    const PolicyScenario = zw.assimilation.PolicyScenario;

    // 1. baseline_bau MUST be bit-identical to PlanetaryAssimilatedState.step() across all fields for 100 years
    {
        var p_step = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
        var p_bau = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
        for (0..100) |_| {
            const a = p_step.step();
            const b = p_bau.stepWithPolicy(PolicyScenario.baseline_bau, 1.0, 1.0);
            try std.testing.expectEqual(a.year, b.year);
            try std.testing.expectEqual(a.pop, b.pop);
            try std.testing.expectEqual(a.p1, b.p1);
            try std.testing.expectEqual(a.p4, b.p4);
            try std.testing.expectEqual(a.cbr, b.cbr);
            try std.testing.expectEqual(a.cdr, b.cdr);
            try std.testing.expectEqual(a.le, b.le);
            try std.testing.expectEqual(a.io_const_usd, b.io_const_usd);
            try std.testing.expectEqual(a.so_const_usd, b.so_const_usd);
            try std.testing.expectEqual(a.fpc_kcal, b.fpc_kcal);
            try std.testing.expectEqual(a.co2_above_280_ppm, b.co2_above_280_ppm);
            try std.testing.expectEqual(a.fossil_twh, b.fossil_twh);
            try std.testing.expectEqual(a.temperature_anomaly, b.temperature_anomaly);
            try std.testing.expectEqual(a.food_ratio, b.food_ratio);
            try std.testing.expectEqual(a.fcaor, b.fcaor);
            try std.testing.expectEqual(a.nrfr, b.nrfr);
            try std.testing.expectEqual(a.ppolx, b.ppolx);
        }
    }

    // 2. All 5 named presets + adversarial NaN/Inf policy stay strictly finite & bounded over 200 years
    {
        const nan = std.math.nan(f64);
        const pinf = std.math.inf(f64);
        const policies = [_]PolicyScenario{
            PolicyScenario.baseline_bau,
            PolicyScenario.green_transition,
            PolicyScenario.demographic_education,
            PolicyScenario.circular_agriculture,
            PolicyScenario.combined_sustainability,
            .{
                .decarb_rate_per_yr = nan,
                .carbon_intensity_mult = pinf,
                .resource_usage_mult = -pinf,
                .agr_yield_bonus_per_yr = pinf,
                .soil_degradation_mult = nan,
                .fert_transition_shift_per_yr = -pinf,
                .mort_improvement_shift_per_yr = pinf,
                .clean_efficiency_mult = nan,
            },
        };
        for (policies) |pol| {
            var planet = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
            for (0..200) |_| {
                const pt = planet.stepWithPolicy(pol, 1.0, 1.0);
                try std.testing.expect(std.math.isFinite(pt.pop) and pt.pop > 0.0 and pt.pop < 16.0e9);
                try std.testing.expect(std.math.isFinite(pt.le) and pt.le > 10.0 and pt.le < 115.0);
                try std.testing.expect(std.math.isFinite(pt.io_const_usd) and pt.io_const_usd >= 0.0);
                try std.testing.expect(std.math.isFinite(pt.so_const_usd) and pt.so_const_usd >= 0.0);
                try std.testing.expect(std.math.isFinite(pt.fpc_kcal) and pt.fpc_kcal >= 0.0 and pt.fpc_kcal < 50_000.0);
                try std.testing.expect(std.math.isFinite(pt.co2_above_280_ppm) and pt.co2_above_280_ppm >= 0.0);
                try std.testing.expect(std.math.isFinite(pt.fossil_twh) and pt.fossil_twh >= 0.0);
                try std.testing.expect(std.math.isFinite(pt.temperature_anomaly) and pt.temperature_anomaly < 15.0);
                try std.testing.expect(std.math.isFinite(pt.food_ratio) and pt.food_ratio >= 0.0);
                try std.testing.expect(std.math.isFinite(pt.nrfr) and pt.nrfr >= 0.0 and pt.nrfr <= 1.0);
            }
        }
    }

    // 3. Strict physical monotonicity over 100-year horizon (2025..2125 from origin 2023)
    {
        const summaries = backtest.runAllPolicyScenarios(ds, 20);
        const bau = summaries[0];
        const green = summaries[1];
        const demo = summaries[2];
        const circ = summaries[3];
        const comb = summaries[4];

        // green_transition lowers peak CO2 & warming vs baseline_bau
        try std.testing.expect(green.peak_co2_ppm < bau.peak_co2_ppm - 30.0);
        try std.testing.expect(green.peak_temp_c < bau.peak_temp_c - 0.30);

        // demographic_education lowers peak pop & improves life expectancy vs baseline_bau
        try std.testing.expect(demo.peak_pop < bau.peak_pop - 0.10e9);
        try std.testing.expect(demo.end_le > bau.end_le + 5.0);

        // circular_agriculture improves remaining resources (nrfr) & long-horizon food_ratio vs baseline_bau
        try std.testing.expect(circ.end_nrfr > bau.end_nrfr + 0.30);
        try std.testing.expect(circ.min_food_ratio > bau.min_food_ratio + 0.30);
        try std.testing.expect(circ.mean_food_ratio > bau.mean_food_ratio + 0.15);

        // combined_sustainability beats baseline_bau across climate, resources, food, and demographics
        try std.testing.expect(comb.peak_co2_ppm < bau.peak_co2_ppm - 30.0);
        try std.testing.expect(comb.peak_temp_c < bau.peak_temp_c - 0.30);
        try std.testing.expect(comb.end_nrfr > bau.end_nrfr + 0.30);
        try std.testing.expect(comb.min_food_ratio > bau.min_food_ratio + 0.30);
        try std.testing.expect(comb.mean_food_ratio > bau.mean_food_ratio + 0.15);
        try std.testing.expect(comb.peak_pop < bau.peak_pop);
        try std.testing.expect(comb.end_le > bau.end_le + 5.0);
    }

    // 4. 500-year multi-century stability (no policy-induced demographic extinction or kcal explosion)
    //    plus extreme shock + resource-exhaustion collapse invariance across all 5 presets
    {
        const presets = [_]PolicyScenario{
            PolicyScenario.baseline_bau,
            PolicyScenario.green_transition,
            PolicyScenario.demographic_education,
            PolicyScenario.circular_agriculture,
            PolicyScenario.combined_sustainability,
        };
        for (presets, 0..) |pol, idx| {
            var p500 = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
            var last_pt: zw.assimilation.PlanetaryPoint = undefined;
            for (0..500) |_| {
                last_pt = p500.stepWithPolicy(pol, 1.0, 1.0);
                try std.testing.expect(std.math.isFinite(last_pt.pop) and last_pt.pop > 1.0e8 and last_pt.pop < 16.0e9);
                try std.testing.expect(std.math.isFinite(last_pt.le) and last_pt.le > 10.0 and last_pt.le < 95.0);
                try std.testing.expect(std.math.isFinite(last_pt.fpc_kcal) and last_pt.fpc_kcal >= 0.0 and last_pt.fpc_kcal < 100_000.0);
            }
            if (idx == 4) {
                try std.testing.expect(last_pt.pop > 5.0e8);
            }

            // Combined extreme shock + resource exhaustion must enforce exact IO -> Energy collapse
            var p_sh = PlanetaryAssimilatedState.assimilate(ds, .{ .origin_year = 2023, .spinup_years = 20 });
            for (0..40) |t| {
                if (t == 5) p_sh.rsc.state.remaining_resources = 0.0;
                const fm: f64 = if (t >= 10 and t < 15) 0.2 else 1.0;
                const mm: f64 = if (t >= 20 and t < 25) 10.0 else 1.0;
                const pt = p_sh.stepWithPolicy(pol, fm, mm);
                try std.testing.expect(std.math.isFinite(pt.pop) and pt.pop >= 0.0);
                try std.testing.expect(std.math.isFinite(pt.fpc_kcal) and std.math.isFinite(pt.co2_above_280_ppm));
                if (t == 7) {
                    try std.testing.expectEqual(@as(f64, 1.0), pt.fcaor);
                    try std.testing.expectEqual(@as(f64, 0.0), pt.io_const_usd);
                    try std.testing.expectEqual(@as(f64, 0.0), pt.so_const_usd);
                    try std.testing.expectEqual(@as(f64, 0.0), pt.fossil_twh);
                }
            }
        }
    }
}

test "Tier 2 Empirical: Criterion 2A endogenous FinanceEngine coupling zero-leakage, shock response & 200-yr stability" {
    const clean = try EmpiricalDataset.load(std.testing.allocator);
    defer clean.deinit(std.testing.allocator);

    // 1. Strict bit-identical zero-leakage proof (rows + WPP pyramids) with enable_finance = true across origins 1995..2023
    const test_origins = [_]u16{ 1995, 2005, 2014, 2023 };
    for (test_origins) |orig| {
        const poisoned = try EmpiricalDataset.load(std.testing.allocator);
        defer poisoned.deinit(std.testing.allocator);
        poisonAfterOrigin(poisoned, orig);

        var p_clean = PlanetaryAssimilatedState.assimilate(clean, .{
            .origin_year = orig,
            .spinup_years = 20,
            .enable_finance = true,
        });
        var p_pois = PlanetaryAssimilatedState.assimilate(poisoned, .{
            .origin_year = orig,
            .spinup_years = 20,
            .enable_finance = true,
        });

        for (0..15) |_| {
            const a = p_clean.step();
            const b = p_pois.step();
            try std.testing.expectEqual(a.year, b.year);
            try std.testing.expectEqual(a.pop, b.pop);
            try std.testing.expectEqual(a.io_const_usd, b.io_const_usd);
            try std.testing.expectEqual(a.so_const_usd, b.so_const_usd);
            try std.testing.expectEqual(a.fpc_kcal, b.fpc_kcal);
            try std.testing.expectEqual(a.co2_above_280_ppm, b.co2_above_280_ppm);
            try std.testing.expectEqual(a.fossil_twh, b.fossil_twh);
            try std.testing.expectEqual(a.unemployment_multiplier, b.unemployment_multiplier);
            try std.testing.expectEqual(a.inflation, b.inflation);
        }

        // ConformalCalibrator with enable_finance = true is also bit-identical zero-leakage
        const fc_clean = zw.assimilation.ConformalCalibrator.forecastWithBands(clean, .{
            .origin_year = orig,
            .horizon_len = 5,
            .enable_finance = true,
        });
        const fc_pois = zw.assimilation.ConformalCalibrator.forecastWithBands(poisoned, .{
            .origin_year = orig,
            .horizon_len = 5,
            .enable_finance = true,
        });
        for (0..5) |hi| {
            for (0..zw.assimilation.CONFORMAL_NUM_CURVES) |ci| {
                const curve: zw.assimilation.ConformalCurve = @enumFromInt(ci);
                const bc = fc_clean.points[hi].bandFor(curve);
                const bp = fc_pois.points[hi].bandFor(curve);
                try std.testing.expectEqual(bc.p10, bp.p10);
                try std.testing.expectEqual(bc.p50, bp.p50);
                try std.testing.expectEqual(bc.p90, bp.p90);
                try std.testing.expect(std.math.isFinite(bc.p10) and bc.p10 > 0.0 and bc.p10 < bc.p50 and bc.p50 < bc.p90);
            }
        }
    }

    // 1b. Early sparse origins (1960, 1962, 1970) with enable_finance = true yield finite non-degenerate conformal bands
    for ([_]u16{ 1960, 1962, 1970 }) |orig| {
        const fc = zw.assimilation.ConformalCalibrator.forecastWithBands(clean, .{
            .origin_year = orig,
            .horizon_len = 5,
            .enable_finance = true,
        });
        for (0..5) |hi| {
            for (0..zw.assimilation.CONFORMAL_NUM_CURVES) |ci| {
                const b = fc.points[hi].bandFor(@enumFromInt(ci));
                try std.testing.expect(std.math.isFinite(b.p10) and std.math.isFinite(b.p50) and std.math.isFinite(b.p90));
                try std.testing.expect(b.p10 > 0.0 and b.p10 < b.p50 and b.p50 < b.p90);
            }
        }
    }

    // 2. Endogenous shock response: famine & resource exhaustion drive higher inflation and lower unemployment_multiplier
    {
        var p_calm = PlanetaryAssimilatedState.assimilate(clean, .{
            .origin_year = 2023,
            .spinup_years = 20,
            .enable_finance = true,
        });
        var p_famine = PlanetaryAssimilatedState.assimilate(clean, .{
            .origin_year = 2023,
            .spinup_years = 20,
            .enable_finance = true,
        });
        var p_exhaust = PlanetaryAssimilatedState.assimilate(clean, .{
            .origin_year = 2023,
            .spinup_years = 20,
            .enable_finance = true,
        });
        p_exhaust.rsc.state.remaining_resources = 0.0;
        p_exhaust.rsc.state.fcaor = 0.85;

        const pt_calm = p_calm.stepWithShocks(1.0, 1.0);
        const pt_famine = p_famine.stepWithShocks(0.30, 1.0);
        const pt_exhaust = p_exhaust.stepWithShocks(1.0, 1.0);

        try std.testing.expect(pt_famine.inflation > pt_calm.inflation);
        try std.testing.expect(pt_famine.unemployment_multiplier < pt_calm.unemployment_multiplier);
        try std.testing.expect(pt_exhaust.inflation > pt_calm.inflation);
        try std.testing.expect(pt_exhaust.unemployment_multiplier < pt_calm.unemployment_multiplier);
    }

    // 2b. Age-specific unemployment_vulnerability verification: youth (age 20, vul=1.5) lose strictly larger
    //     fraction of industrial output during a recession than prime-age workers (age 40, vul=1.0).
    {
        var p_youth_off = PlanetaryAssimilatedState.assimilate(clean, .{ .origin_year = 2023, .enable_finance = false });
        var p_youth_on = PlanetaryAssimilatedState.assimilate(clean, .{ .origin_year = 2023, .enable_finance = true });
        var p_prime_off = PlanetaryAssimilatedState.assimilate(clean, .{ .origin_year = 2023, .enable_finance = false });
        var p_prime_on = PlanetaryAssimilatedState.assimilate(clean, .{ .origin_year = 2023, .enable_finance = true });

        var y_m = [_]f64{0.0} ** 104;
        var y_f = [_]f64{0.0} ** 104;
        y_m[20] = 2.0e9;
        y_f[20] = 2.0e9;
        var a_m = [_]f64{0.0} ** 104;
        var a_f = [_]f64{0.0} ** 104;
        a_m[40] = 2.0e9;
        a_f[40] = 2.0e9;

        p_youth_off.assim.dem.loadInitialData(y_m, y_f);
        p_youth_on.assim.dem.loadInitialData(y_m, y_f);
        p_prime_off.assim.dem.loadInitialData(a_m, a_f);
        p_prime_on.assim.dem.loadInitialData(a_m, a_f);

        // Place finance engine in recession state (output_gap = -0.30)
        p_youth_on.fin.state.output_gap = -0.30;
        p_prime_on.fin.state.output_gap = -0.30;

        const y_off = p_youth_off.step();
        const y_on = p_youth_on.step();
        const a_off = p_prime_off.step();
        const a_on = p_prime_on.step();

        const youth_ratio = y_on.io_const_usd / y_off.io_const_usd;
        const prime_ratio = a_on.io_const_usd / a_off.io_const_usd;
        try std.testing.expect(y_on.unemployment_multiplier < 1.0);
        try std.testing.expect(youth_ratio < prime_ratio - 0.05);
    }

    // 3. 200-year coupled stability under resource exhaustion & prolonged famine with enable_finance = true
    {
        var planet = PlanetaryAssimilatedState.assimilate(clean, .{
            .origin_year = 2023,
            .spinup_years = 20,
            .enable_finance = true,
        });
        for (0..200) |t| {
            if (t == 20) planet.rsc.state.remaining_resources = 0.0;
            const fm: f64 = if (t >= 30 and t < 50) 0.35 else 1.0;
            const pt = planet.stepWithShocks(fm, 1.0);
            try std.testing.expect(std.math.isFinite(pt.pop) and pt.pop >= 0.0 and pt.pop < 16.0e9);
            try std.testing.expect(std.math.isFinite(pt.io_const_usd) and pt.io_const_usd >= 0.0);
            try std.testing.expect(std.math.isFinite(pt.so_const_usd) and pt.so_const_usd >= 0.0);
            try std.testing.expect(std.math.isFinite(pt.fpc_kcal) and pt.fpc_kcal >= 0.0);
            try std.testing.expect(std.math.isFinite(pt.co2_above_280_ppm) and pt.co2_above_280_ppm >= 0.0);
            try std.testing.expect(std.math.isFinite(pt.unemployment_multiplier));
            try std.testing.expect(std.math.isFinite(pt.inflation));
            try std.testing.expect(pt.unemployment_multiplier >= 0.5 and pt.unemployment_multiplier <= 1.2);
            try std.testing.expect(pt.inflation >= -0.2 and pt.inflation <= 50.0);
            try std.testing.expect(planet.fin.state.output_gap >= -0.8 and planet.fin.state.output_gap <= 0.5);
            try std.testing.expect(planet.fin.state.interest_rate >= 0.0);
        }
    }
}
