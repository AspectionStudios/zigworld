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
    // 1. Gather Demographic Totals (Single-pass Collision-Zone vector scan)
    const total_pop = ctx.dem.state.total_pop;
    var total_labor: f64 = 0.0;
    var total_food_demand: f64 = 0.0;
    var total_energy: f64 = 0.0;
    var total_rsc_pop: f64 = 0.0;
    for (0..104) |age| {
        const cohort_pop = ctx.dem.state.males[age] + ctx.dem.state.females[age];
        total_labor += cohort_pop * ctx.econ_curves.labor_participation[age];
        total_food_demand += cohort_pop * ctx.agr_curves.food_demand_profile[age];
        total_energy += cohort_pop * ctx.econ_curves.energy_demand_profile[age];
        total_rsc_pop += cohort_pop * ctx.rsc_curves.resource_usage_profile[age];
    }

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

    // 6. Demographics Interface: Vectorized Composite Mortality Update
    const food_mort = AgricultureEngine.calculateMortalityMultiplier(agr_out.food_ratio, &ctx.agr_curves.starvation_vulnerability);
    const poll_mort = PollutionEngine.calculateMortalityMultiplier(pol_out.ppolx, &ctx.pol_curves.vulnerability_profile);

    var eff_mort_m: [104]f64 = undefined;
    var eff_mort_f: [104]f64 = undefined;
    for (0..104) |age| {
        const combined_mult = food_mort[age] * poll_mort[age];
        eff_mort_m[age] = @min(1.0, @max(0.0, base_mort_m[age] * combined_mult));
        eff_mort_f[age] = @min(1.0, @max(0.0, base_mort_f[age] * combined_mult));
    }

    // 7. Demographics Step
    ctx.dem.step(asfr.*, eff_mort_m, eff_mort_f);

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
