const std = @import("std");
const zw = @import("zigworld");
const h = @import("e2e_harness.zig");

test "PR2 Physics: closed-system land conservation (AL + PAL + UIL = const) while stocks evolve" {
    var agr = zw.agriculture.AgricultureEngine.init();
    const initial_al = agr.state.arable_land;
    const initial_pal = agr.state.potentially_arable;
    const initial_uil = agr.state.urban_land;
    const initial_total = initial_al + initial_pal + initial_uil;

    for (0..100) |_| {
        _ = agr.step(8.0e9, 3.5e12, 437.5, 2.0, 8.0e9 * 210.0, 1.0);
        const total = agr.state.arable_land + agr.state.potentially_arable + agr.state.urban_land;
        try std.testing.expectApproxEqAbs(initial_total, total, 1.0);
        try std.testing.expect(agr.state.arable_land >= 0.0);
        try std.testing.expect(agr.state.potentially_arable >= 0.0);
        try std.testing.expect(agr.state.urban_land >= 0.0);
    }

    // Verify land stocks are no longer permanently frozen
    try std.testing.expect(@abs(agr.state.urban_land - initial_uil) > 1.0e6);
    try std.testing.expect(@abs(agr.state.arable_land - initial_al) > 1.0e5);
}

test "PR2 Physics: Collision-Zone rsc_curves differentiates infant vs adult resource extraction" {
    const rsc_curves = zw.resources.generateDefaultCurves();
    var m_infants = [_]f64{0.0} ** 104;
    var f_infants = [_]f64{0.0} ** 104;
    m_infants[1] = 4.0e9;
    f_infants[1] = 4.0e9;

    var m_adults = [_]f64{0.0} ** 104;
    var f_adults = [_]f64{0.0} ** 104;
    m_adults[35] = 4.0e9;
    f_adults[35] = 4.0e9;

    const eff_infants = zw.resources.ResourceEngine.calculateEffectivePopulation(&m_infants, &f_infants, &rsc_curves);
    const eff_adults = zw.resources.ResourceEngine.calculateEffectivePopulation(&m_adults, &f_adults, &rsc_curves);

    // Same 8B total population, yet adult cohort consumes >5x more resources than infants
    try std.testing.expect(eff_adults > 5.0 * eff_infants);

    var rsc_inf = zw.resources.ResourceEngine.init();
    var rsc_ad = zw.resources.ResourceEngine.init();
    const out_inf = rsc_inf.step(eff_infants, 500.0, 1.0);
    const out_ad = rsc_ad.step(eff_adults, 500.0, 1.0);
    try std.testing.expect(out_ad.resource_usage_rate > 5.0 * out_inf.resource_usage_rate);
}

test "PR2 Physics: Economy capital stocks evolve with FIOAA diversion and preserve POD contract" {
    try std.testing.expectEqual(@as(usize, 2), @typeInfo(zw.economy.EconomyState).Struct.fields.len);

    var ctx = h.SimulationContext.init();
    const initial_ic = ctx.econ.state.industrial_capital;
    const initial_sc = ctx.econ.state.service_capital;
    const vitals = zw.population.generateDefaultVitalRates();

    for (0..30) |_| {
        const out = h.step5Sectors(&ctx, &vitals.asfr, &vitals.base_mort_m, &vitals.base_mort_f, 1.0);
        try h.assertOutputSafety(&out);
        try h.assertDemographicSafety(&ctx.dem);
    }

    try std.testing.expect(@abs(ctx.econ.state.industrial_capital - initial_ic) > 1.0);
    try std.testing.expect(@abs(ctx.econ.state.service_capital - initial_sc) > 1.0);
}

test "PR2 Physics: ClimateEngine carbon sink reverses accumulation under zero emissions" {
    var clim = zw.climate.ClimateEngine.init(1100.0, 1.38);
    for (0..60) |_| {
        _ = clim.step(0.0, 1.0);
    }
    try std.testing.expect(clim.state.atmospheric_carbon_gtc < 850.0);
    try std.testing.expect(clim.state.atmospheric_carbon_gtc >= zw.climate.ClimateEngine.PREINDUSTRIAL_GTC);
}

test "PR2 Physics: UN-style vital rates produce sustainable demographic evolution over 103 years" {
    var ctx = h.SimulationContext.init();
    ctx.dem.loadInitialData(zw.calibration.calib.init_m, zw.calibration.calib.init_f);
    ctx.econ.state.industrial_capital = zw.calibration.calib.industrial_capital;
    ctx.econ.state.service_capital = zw.calibration.calib.service_capital;
    const vitals = zw.population.generateDefaultVitalRates();

    var peak_pop: f64 = 0.0;
    for (0..103) |_| {
        const out = h.step5Sectors(&ctx, &vitals.asfr, &vitals.base_mort_m, &vitals.base_mort_f, 1.0);
        try h.assertOutputSafety(&out);
        try h.assertDemographicSafety(&ctx.dem);
        if (out.total_pop > peak_pop) peak_pop = out.total_pop;
    }

    // With realistic TFR=2.25 and e0~73y, global population peaks realistically (>8.5B) and stays finite
    try std.testing.expect(peak_pop > 8.5e9);
    try std.testing.expect(ctx.dem.state.total_pop > 2.0e9);
}

test "PR2 Physics: fused Agriculture mortalityParams matches calculateMortalityMultiplier bit-for-bit" {
    const curves = zw.agriculture.generateDefaultCurves();
    const ratios = [_]f64{
        0.0,               0.01,               0.02, 0.25, 0.50, 0.99,
        1.0,               1.50,               3.0,  5.0,  10.0, std.math.nan(f64),
        std.math.inf(f64), -std.math.inf(f64), -2.0,
    };

    for (ratios) |fr| {
        const ref = zw.agriculture.AgricultureEngine.calculateMortalityMultiplier(fr, &curves.starvation_vulnerability);
        const params = zw.agriculture.AgricultureEngine.mortalityParams(fr);
        for (0..104) |a| {
            const fused = if (params.is_famine)
                @max(1.0, 1.0 + @max(0.0, curves.starvation_vulnerability[a]) * params.value)
            else
                params.value;
            try std.testing.expectEqual(ref[a], fused);
        }
    }
}

test "PR2 Physics: all 7-sector POD layouts preserve zero-heap L1 cache contract" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(zw.economy.EconomyState));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(zw.resources.ResourceState));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(zw.pollution.PollutionState));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(zw.agriculture.AgricultureState));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(zw.finance.FinanceState));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(zw.climate.ClimateState));

    const core5_bytes = @sizeOf(zw.population.PopulationState) +
        @sizeOf(zw.economy.EconomyState) +
        @sizeOf(zw.resources.ResourceState) +
        @sizeOf(zw.pollution.PollutionState) +
        @sizeOf(zw.agriculture.AgricultureState);
    try std.testing.expect(core5_bytes <= 1856);
}
