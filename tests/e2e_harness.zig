const std = @import("std");
const zw = @import("zigworld");

// =========================================================================
// Live Sector Implementations (Zero Mock Oracles)
// =========================================================================

pub const units = zw.units;
pub const population = zw.population;
pub const economy = zw.economy;
pub const ResourceTypes = zw.resources;
pub const PollutionTypes = zw.pollution;
pub const AgricultureTypes = zw.agriculture;

pub const Demographics = population.Demographics;
pub const PopulationState = population.PopulationState;
pub const EconomyEngine = economy.EconomyEngine;
pub const EconomyState = economy.EconomyState;
pub const EconomyCurves = economy.EconomyCurves;
pub const generateDefaultEconomyCurves = economy.generateDefaultCurves;

pub const ResourceState = ResourceTypes.ResourceState;
pub const ResourceCurves = ResourceTypes.ResourceCurves;
pub const ResourceOutput = ResourceTypes.ResourceOutput;
pub const ResourceEngine = ResourceTypes.ResourceEngine;
pub const generateDefaultResourceCurves = ResourceTypes.generateDefaultCurves;

pub const PollutionState = PollutionTypes.PollutionState;
pub const PollutionCurves = PollutionTypes.PollutionCurves;
pub const PollutionOutput = PollutionTypes.PollutionOutput;
pub const PollutionEngine = PollutionTypes.PollutionEngine;
pub const generateDefaultPollutionCurves = PollutionTypes.generateDefaultCurves;

pub const AgricultureState = AgricultureTypes.AgricultureState;
pub const AgricultureCurves = AgricultureTypes.AgricultureCurves;
pub const AgricultureOutput = AgricultureTypes.AgricultureOutput;
pub const AgricultureEngine = AgricultureTypes.AgricultureEngine;
pub const generateDefaultAgricultureCurves = AgricultureTypes.generateDefaultCurves;

// =========================================================================
// Unified Synchronous 5-Sector Simulation Harness
// =========================================================================

pub const SimulationContext = struct {
    dem: Demographics,
    econ: EconomyEngine,
    rsc: ResourceEngine,
    pol: PollutionEngine,
    agr: AgricultureEngine,

    econ_curves: EconomyCurves,
    rsc_curves: ResourceCurves,
    pol_curves: PollutionCurves,
    agr_curves: AgricultureCurves,

    pub fn init() SimulationContext {
        var dem = Demographics.init();
        var init_m = [_]f64{0.0} ** 104;
        var init_f = [_]f64{0.0} ** 104;
        for (0..104) |i| {
            init_m[i] = 38_461_538.46;
            init_f[i] = 38_461_538.46;
        }
        dem.loadInitialData(init_m, init_f);

        return .{
            .dem = dem,
            .econ = .{
                .state = .{
                    .industrial_capital = 105.0,
                    .service_capital = 128.0,
                },
            },
            .rsc = ResourceEngine.init(),
            .pol = PollutionEngine.init(),
            .agr = AgricultureEngine.init(),
            .econ_curves = generateDefaultEconomyCurves(),
            .rsc_curves = generateDefaultResourceCurves(),
            .pol_curves = generateDefaultPollutionCurves(),
            .agr_curves = generateDefaultAgricultureCurves(),
        };
    }
};

pub const StepOutput = struct {
    total_pop: f64,
    industrial_output: f64,
    services_output: f64,
    energy_twh: f64,
    remaining_resources: f64,
    nrfr: f64,
    fcaor: f64,
    ppol: f64,
    ppolx: f64,
    lmp: f64,
    food_produced: f64,
    food_ratio: f64,
    fioaa: f64,
};

pub fn step5Sectors(
    ctx: *SimulationContext,
    asfr: *const [104]f64,
    base_mort_m: *const [104]f64,
    base_mort_f: *const [104]f64,
    dt: f64,
) StepOutput {
    // 1. Gather Demographic Totals + Fused Births & IEEE-754 finite check (Single-pass 2x-unrolled 4-wide SIMD scan)
    const total_pop = ctx.dem.state.total_pop;
    const V4 = @Vector(4, f64);
    const V4u = @Vector(4, u64);
    const v_zero: V4 = @splat(0.0);
    const v_one: V4 = @splat(1.0);
    const v_magic: V4u = @splat(0x0010_0000_0000_0000);

    var v_labor0: V4 = v_zero;
    var v_labor1: V4 = v_zero;
    var v_food0: V4 = v_zero;
    var v_food1: V4 = v_zero;
    var v_energy0: V4 = v_zero;
    var v_energy1: V4 = v_zero;
    var v_rsc0: V4 = v_zero;
    var v_rsc1: V4 = v_zero;
    var v_births0: V4 = v_zero;
    var v_births1: V4 = v_zero;
    var v_prev0: V4 = v_zero;
    var v_prev1: V4 = v_zero;
    var v_bad0: V4u = @splat(0);
    var v_bad1: V4u = @splat(0);

    var age: usize = 0;
    while (age < 104) : (age += 8) {
        const m0: V4 = ctx.dem.state.males[age..][0..4].*;
        const f0: V4 = ctx.dem.state.females[age..][0..4].*;
        const m1: V4 = ctx.dem.state.males[age + 4 ..][0..4].*;
        const f1: V4 = ctx.dem.state.females[age + 4 ..][0..4].*;
        const a0: V4 = asfr[age..][0..4].*;
        const a1: V4 = asfr[age + 4 ..][0..4].*;
        const pop0 = m0 + f0;
        const pop1 = m1 + f1;

        const m0u: V4u = @bitCast(m0);
        const m1u: V4u = @bitCast(m1);
        const f0u: V4u = @bitCast(f0);
        const f1u: V4u = @bitCast(f1);
        const a0u: V4u = @bitCast(a0);
        const a1u: V4u = @bitCast(a1);
        v_bad0 |= (m0u | f0u | a0u) | ((m0u +% v_magic) | (f0u +% v_magic) | (a0u +% v_magic));
        v_bad1 |= (m1u | f1u | a1u) | ((m1u +% v_magic) | (f1u +% v_magic) | (a1u +% v_magic));

        const lp0: V4 = ctx.econ_curves.labor_participation[age..][0..4].*;
        const lp1: V4 = ctx.econ_curves.labor_participation[age + 4 ..][0..4].*;
        const fd0: V4 = ctx.agr_curves.food_demand_profile[age..][0..4].*;
        const fd1: V4 = ctx.agr_curves.food_demand_profile[age + 4 ..][0..4].*;
        const ed0: V4 = ctx.econ_curves.energy_demand_profile[age..][0..4].*;
        const ed1: V4 = ctx.econ_curves.energy_demand_profile[age + 4 ..][0..4].*;
        const rp0: V4 = ctx.rsc_curves.resource_usage_profile[age..][0..4].*;
        const rp1: V4 = ctx.rsc_curves.resource_usage_profile[age + 4 ..][0..4].*;
        v_labor0 += pop0 * lp0;
        v_labor1 += pop1 * lp1;
        v_food0 += pop0 * fd0;
        v_food1 += pop1 * fd1;
        v_energy0 += pop0 * ed0;
        v_energy1 += pop1 * ed1;
        v_rsc0 += pop0 * rp0;
        v_rsc1 += pop1 * rp1;
        v_births0 += f0 * a0;
        v_births1 += f1 * a1;
        v_prev0 += pop0;
        v_prev1 += pop1;
    }
    const total_labor = @reduce(.Add, v_labor0 + v_labor1);
    const total_food_demand = @reduce(.Add, v_food0 + v_food1);
    const total_energy = @reduce(.Add, v_energy0 + v_energy1);
    const total_rsc_pop = @reduce(.Add, v_rsc0 + v_rsc1);
    const total_births = @reduce(.Add, v_births0 + v_births1);
    const prev_pop = @reduce(.Add, v_prev0 + v_prev1);
    const dem_inputs_clean = ((@reduce(.Or, v_bad0 | v_bad1) & 0x8000_0000_0000_0000) == 0) and std.math.isFinite(total_births) and std.math.isFinite(prev_pop);

    // 2. Economy Step (gated by Resource Extraction Drag FCAOR; outputs in 2025 USD Trillions)
    const effective_ic = ctx.econ.state.industrial_capital * (1.0 - ctx.rsc.state.fcaor);
    const industrial_output = (@max(0.0, effective_ic) * 0.13184) * (total_labor / 1_000_000_000.0);
    const services_output = (ctx.econ.state.service_capital * 0.22111) * (total_labor / 1_000_000_000.0);

    // Atomic typed monetary-to-biophysical unit conversion (World3 Real USD)
    const bio = units.toBiophysicalInputs(
        units.UsdTrillions.init(industrial_output),
        total_pop,
        units.MonetaryScale.MODERN_2025,
    );

    // 3. Resources Step (Collision-Zone age-weighted population + World3 Real IOPC)
    const rsc_out = ctx.rsc.step(total_rsc_pop, bio.iopc_w3_usd.value, dt);

    // 4. Agriculture Step (World3 Real IO & IOPC + conserved AL/PAL/UIL dynamics)
    const agr_out = ctx.agr.step(
        total_pop,
        bio.io_w3_usd.value,
        bio.iopc_w3_usd.value,
        ctx.pol.state.ppolx,
        total_food_demand,
        dt,
    );

    // 4.5. Capital Evolution (FIOAA agricultural diversion + ALIC/ALSC depreciation)
    ctx.econ.updateCapital(industrial_output, agr_out.fioaa, dt);

    // 5. Pollution Step
    const pol_out = ctx.pol.step(total_pop, rsc_out.pcrum, agr_out.aiph, agr_out.arable_land, dt);

    // 6. Demographics Interface: Fused branch-free SIMD Composite Mortality -> Root-Survival
    const food_params = AgricultureEngine.mortalityParams(agr_out.food_ratio);
    const poll_dmg = @max(0.0, 1.0 - pol_out.lmp);
    const v_food_val: V4 = @splat(food_params.value);
    const v_poll_dmg: V4 = @splat(poll_dmg);
    const V4f = @Vector(4, f32);
    const V8f = @Vector(8, f32);

    var rm: [104]f32 align(64) = undefined;
    var rf: [104]f32 align(64) = undefined;

    var m_age: usize = 0;
    if (food_params.is_famine) {
        while (m_age < 104) : (m_age += 8) {
            const av0 = @select(f64, @as(V4, ctx.agr_curves.starvation_vulnerability[m_age..][0..4].*) > v_zero, @as(V4, ctx.agr_curves.starvation_vulnerability[m_age..][0..4].*), v_zero);
            const av1 = @select(f64, @as(V4, ctx.agr_curves.starvation_vulnerability[m_age + 4 ..][0..4].*) > v_zero, @as(V4, ctx.agr_curves.starvation_vulnerability[m_age + 4 ..][0..4].*), v_zero);
            const pv0 = @select(f64, @as(V4, ctx.pol_curves.vulnerability_profile[m_age..][0..4].*) > v_zero, @as(V4, ctx.pol_curves.vulnerability_profile[m_age..][0..4].*), v_zero);
            const pv1 = @select(f64, @as(V4, ctx.pol_curves.vulnerability_profile[m_age + 4 ..][0..4].*) > v_zero, @as(V4, ctx.pol_curves.vulnerability_profile[m_age + 4 ..][0..4].*), v_zero);
            const cm0 = (v_one + av0 * v_food_val) * (v_one + pv0 * v_poll_dmg);
            const cm1 = (v_one + av1 * v_food_val) * (v_one + pv1 * v_poll_dmg);
            const bm0: V4 = base_mort_m[m_age..][0..4].*;
            const bm1: V4 = base_mort_m[m_age + 4 ..][0..4].*;
            const bf0: V4 = base_mort_f[m_age..][0..4].*;
            const bf1: V4 = base_mort_f[m_age + 4 ..][0..4].*;
            const qm0 = bm0 * cm0;
            const qm1 = bm1 * cm1;
            const qf0 = bf0 * cm0;
            const qf1 = bf1 * cm1;
            const sm0_d = v_one - @select(f64, qm0 > v_zero, @select(f64, qm0 < v_one, qm0, v_one), v_zero);
            const sm1_d = v_one - @select(f64, qm1 > v_zero, @select(f64, qm1 < v_one, qm1, v_one), v_zero);
            const sf0_d = v_one - @select(f64, qf0 > v_zero, @select(f64, qf0 < v_one, qf0, v_one), v_zero);
            const sf1_d = v_one - @select(f64, qf1 > v_zero, @select(f64, qf1 < v_one, qf1, v_one), v_zero);
            const sm8: V8f = std.simd.join(@as(V4f, @floatCast(sm0_d)), @as(V4f, @floatCast(sm1_d)));
            const sf8: V8f = std.simd.join(@as(V4f, @floatCast(sf0_d)), @as(V4f, @floatCast(sf1_d)));
            rm[m_age..][0..8].* = @sqrt(sm8);
            rf[m_age..][0..8].* = @sqrt(sf8);
        }
    } else {
        while (m_age < 104) : (m_age += 8) {
            const pv0 = @select(f64, @as(V4, ctx.pol_curves.vulnerability_profile[m_age..][0..4].*) > v_zero, @as(V4, ctx.pol_curves.vulnerability_profile[m_age..][0..4].*), v_zero);
            const pv1 = @select(f64, @as(V4, ctx.pol_curves.vulnerability_profile[m_age + 4 ..][0..4].*) > v_zero, @as(V4, ctx.pol_curves.vulnerability_profile[m_age + 4 ..][0..4].*), v_zero);
            const cm0 = v_food_val * (v_one + pv0 * v_poll_dmg);
            const cm1 = v_food_val * (v_one + pv1 * v_poll_dmg);
            const bm0: V4 = base_mort_m[m_age..][0..4].*;
            const bm1: V4 = base_mort_m[m_age + 4 ..][0..4].*;
            const bf0: V4 = base_mort_f[m_age..][0..4].*;
            const bf1: V4 = base_mort_f[m_age + 4 ..][0..4].*;
            const qm0 = bm0 * cm0;
            const qm1 = bm1 * cm1;
            const qf0 = bf0 * cm0;
            const qf1 = bf1 * cm1;
            const sm0_d = v_one - @select(f64, qm0 > v_zero, @select(f64, qm0 < v_one, qm0, v_one), v_zero);
            const sm1_d = v_one - @select(f64, qm1 > v_zero, @select(f64, qm1 < v_one, qm1, v_one), v_zero);
            const sf0_d = v_one - @select(f64, qf0 > v_zero, @select(f64, qf0 < v_one, qf0, v_one), v_zero);
            const sf1_d = v_one - @select(f64, qf1 > v_zero, @select(f64, qf1 < v_one, qf1, v_one), v_zero);
            const sm8: V8f = std.simd.join(@as(V4f, @floatCast(sm0_d)), @as(V4f, @floatCast(sm1_d)));
            const sf8: V8f = std.simd.join(@as(V4f, @floatCast(sf0_d)), @as(V4f, @floatCast(sf1_d)));
            rm[m_age..][0..8].* = @sqrt(sm8);
            rf[m_age..][0..8].* = @sqrt(sf8);
        }
    }

    const fm0 = if (food_params.is_famine) 1.0 + @max(0.0, ctx.agr_curves.starvation_vulnerability[0]) * food_params.value else food_params.value;
    const fm103 = if (food_params.is_famine) 1.0 + @max(0.0, ctx.agr_curves.starvation_vulnerability[103]) * food_params.value else food_params.value;
    const cm_0 = fm0 * (1.0 + @max(0.0, ctx.pol_curves.vulnerability_profile[0]) * poll_dmg);
    const cm_103 = fm103 * (1.0 + @max(0.0, ctx.pol_curves.vulnerability_profile[103]) * poll_dmg);
    const qm_0 = base_mort_m[0] * cm_0;
    const qf_0 = base_mort_f[0] * cm_0;
    const qm_103 = base_mort_m[103] * cm_103;
    const qf_103 = base_mort_f[103] * cm_103;
    const sm0_surv = 1.0 - (if (qm_0 > 0.0) @min(1.0, qm_0) else 0.0);
    const sf0_surv = 1.0 - (if (qf_0 > 0.0) @min(1.0, qf_0) else 0.0);
    const sm103_surv = 1.0 - (if (qm_103 > 0.0) @min(1.0, qm_103) else 0.0);
    const sf103_surv = 1.0 - (if (qf_103 > 0.0) @min(1.0, qf_103) else 0.0);

    // 7. Demographics Step (Zero-copy pointer dispatch reusing fused Step 1 births when clean)
    if (dem_inputs_clean) {
        ctx.dem.stepCleanWithRootSurvivalPtr(total_births, prev_pop, &rm, &rf, sm0_surv, sf0_surv, sm103_surv, sf103_surv, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);
    } else {
        ctx.dem.stepWithRootSurvivalPtr(asfr, &rm, &rf, sm0_surv, sf0_surv, sm103_surv, sf103_surv, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);
    }

    return .{
        .total_pop = ctx.dem.state.total_pop,
        .industrial_output = industrial_output,
        .services_output = services_output,
        .energy_twh = total_energy,
        .remaining_resources = rsc_out.remaining_resources,
        .nrfr = rsc_out.nrfr,
        .fcaor = rsc_out.fcaor,
        .ppol = pol_out.ppol,
        .ppolx = pol_out.ppolx,
        .lmp = pol_out.lmp,
        .food_produced = agr_out.food_produced,
        .food_ratio = agr_out.food_ratio,
        .fioaa = agr_out.fioaa,
    };
}

// =========================================================================
// Numerical & Demographic Safety Validators
// =========================================================================

pub fn assertDemographicSafety(dem: *const Demographics) !void {
    if (std.math.isNan(dem.state.total_pop)) return error.NanPopulation;
    if (std.math.isInf(dem.state.total_pop)) return error.InfPopulation;
    if (dem.state.total_pop < 0.0) return error.NegativePopulation;

    for (dem.state.males) |m| {
        if (std.math.isNan(m)) return error.NanMaleCohort;
        if (std.math.isInf(m)) return error.InfMaleCohort;
        if (m < 0.0) return error.NegativeMaleCohort;
    }
    for (dem.state.females) |f| {
        if (std.math.isNan(f)) return error.NanFemaleCohort;
        if (std.math.isInf(f)) return error.InfFemaleCohort;
        if (f < 0.0) return error.NegativeFemaleCohort;
    }
    if (std.math.isNan(dem.state.births) or dem.state.births < 0.0) return error.InvalidBirths;
    if (std.math.isNan(dem.state.deaths) or dem.state.deaths < 0.0) return error.InvalidDeaths;
}

pub fn assertOutputSafety(out: *const StepOutput) !void {
    if (std.math.isNan(out.total_pop) or std.math.isInf(out.total_pop)) return error.InvalidPop;
    if (std.math.isNan(out.industrial_output) or std.math.isInf(out.industrial_output)) return error.InvalidIO;
    if (std.math.isNan(out.services_output) or std.math.isInf(out.services_output)) return error.InvalidSO;
    if (std.math.isNan(out.energy_twh) or std.math.isInf(out.energy_twh)) return error.InvalidEnergy;
    if (std.math.isNan(out.remaining_resources) or out.remaining_resources < 0.0) return error.InvalidResources;
    if (std.math.isNan(out.fcaor) or out.fcaor < 0.0 or out.fcaor > 1.0) return error.InvalidFCAOR;
    if (std.math.isNan(out.ppol) or out.ppol < 0.0) return error.InvalidPPOL;
    if (std.math.isNan(out.food_produced) or out.food_produced < 0.0) return error.InvalidFood;
}

test "harness self check" {
    const ctx = SimulationContext.init();
    try std.testing.expect(ctx.dem.state.total_pop > 7.0e9);
    try std.testing.expect(ctx.rsc.state.remaining_resources == 1.0e12);
    try std.testing.expect(ctx.pol.state.ppol == 2.5e7);
    try std.testing.expect(ctx.agr.state.arable_land == 0.9e9);
}
