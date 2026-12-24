const std = @import("std");
const zw = @import("zigworld");
const h = @import("e2e_harness.zig");

test "PR1 Regression: e2e_harness links live src/pollution.zig and src/agriculture.zig (no mock oracles)" {
    try std.testing.expect(h.PollutionEngine == zw.pollution.PollutionEngine);
    try std.testing.expect(h.AgricultureEngine == zw.agriculture.AgricultureEngine);
    try std.testing.expect(h.ResourceEngine == zw.resources.ResourceEngine);
}

test "PR1 Regression: unified 5-sector loop has consistent World3 Real USD scaling (no starvation, no pollution bomb)" {
    var ctx = h.SimulationContext.init();
    ctx.dem.loadInitialData(zw.calibration.calib.init_m, zw.calibration.calib.init_f);
    ctx.econ.state.industrial_capital = zw.calibration.calib.industrial_capital;
    ctx.econ.state.service_capital = zw.calibration.calib.service_capital;

    var asfr = [_]f64{0.0} ** 104;
    for (15..50) |i| asfr[i] = 0.05;
    const mort = [_]f64{0.01} ** 104;

    var max_ppolx: f64 = 0.0;
    var max_aiph: f64 = 0.0;
    var last_out: h.StepOutput = undefined;

    for (0..103) |_| {
        last_out = h.step5Sectors(&ctx, &asfr, &mort, &mort, 1.0);
        try h.assertOutputSafety(&last_out);
        try h.assertDemographicSafety(&ctx.dem);
        if (last_out.ppolx > max_ppolx) max_ppolx = last_out.ppolx;
        const aiph = (ctx.agr.state.agricultural_inputs * (1.0 - zw.agriculture.AgricultureEngine.FALM)) / ctx.agr.state.arable_land;
        if (aiph > max_aiph) max_aiph = aiph;
    }

    // 1. Resources actually deplete meaningfully (unlike legacy broken NRFR = 0.9999999999)
    try std.testing.expect(last_out.nrfr < 0.50);
    // 2. Agriculture actually invests real industrial inputs (unlike legacy broken AIPH = $0.10/ha)
    try std.testing.expect(max_aiph > 100.0 and max_aiph < 2000.0);
    // 3. No cross-sector half-deflation pollution bomb (unlike PPOLX = 511 in half-deflated mode)
    try std.testing.expect(max_ppolx < 50.0);
    // 4. Population remains realistic (>1B) rather than 99.5% extinction
    try std.testing.expect(last_out.total_pop > 1.0e9);
}

test "PR1 Regression: cross-platform SIMD AgentSystem works without Metal/libc" {
    const SmallAgents = zw.agents.AgentSystemSized(512);
    var sys = try SmallAgents.initHeap();
    defer sys.deinit();

    const res = sys.step(1.0, 0.000014, 1.5);
    try std.testing.expect(res.total_energy > 0.0);
    try std.testing.expect(res.total_savings > 0.0);
    try std.testing.expect(!std.math.isNan(res.total_energy));
}
