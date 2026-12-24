const std = @import("std");

/// The state of the population sector.
pub const PopulationState = struct {
    /// Male population array, indices 0 through 103. Index 103 represents 103+ years old.
    males: [104]f64,
    /// Female population array, indices 0 through 103. Index 103 represents 103+ years old.
    females: [104]f64,

    total_pop: f64,
    births: f64,
    deaths: f64,
};

pub const Demographics = struct {
    state: PopulationState,

    pub fn init() Demographics {
        return Demographics{
            .state = .{
                .males = [_]f64{0} ** 104,
                .females = [_]f64{0} ** 104,
                .total_pop = 0,
                .births = 0,
                .deaths = 0,
            },
        };
    }

    /// Set an initial population uniformly for testing, or from real data.
    pub fn loadInitialData(self: *Demographics, m_pop: [104]f64, f_pop: [104]f64) void {
        self.state.males = m_pop;
        self.state.females = f_pop;
        var total: f64 = 0;
        for (self.state.males) |p| total += p;
        for (self.state.females) |p| total += p;
        self.state.total_pop = total;
    }

    /// Step the population forward by 1 year (dt = 1.0).
    /// With single-year cohorts, a dt of 1.0 is structurally elegant.
    /// asfr: Age-Specific Fertility Rate (births per female per year)
    /// mortality_m: Mortality rate for males at that age
    /// mortality_f: Mortality rate for females at that age
    pub fn step(self: *Demographics, asfr: [104]f64, mortality_m: [104]f64, mortality_f: [104]f64) void {
        var next_males = [_]f64{0} ** 104;
        var next_females = [_]f64{0} ** 104;

        var total_births: f64 = 0;
        var total_deaths: f64 = 0;
        var total_pop: f64 = 0;

        // 1. Calculate Births (Age-Specific Fertility Rate applied to females)
        // Typically only females aged 15-49 have an ASFR > 0.
        for (self.state.females, 0..) |f_pop, age| {
            total_births += f_pop * asfr[age];
        }

        // Assuming the biological standard 1.05 male-to-female sex ratio at birth.
        const male_births = total_births * (1.05 / 2.05);
        const female_births = total_births * (1.00 / 2.05);

        // 2. Age the population and apply mortality
        
        // Age 0: New births minus infant mortality
        const m0_deaths = male_births * mortality_m[0];
        const f0_deaths = female_births * mortality_f[0];
        total_deaths += m0_deaths + f0_deaths;
        
        next_males[0] = male_births - m0_deaths;
        next_females[0] = female_births - f0_deaths;

        // Ages 1 to 99
        for (0..103) |age| {
            const m_pop = self.state.males[age];
            const f_pop = self.state.females[age];
            
            const m_deaths = m_pop * mortality_m[age + 1];
            const f_deaths = f_pop * mortality_f[age + 1];
            total_deaths += m_deaths + f_deaths;

            // They age up by 1 year (age -> age + 1)
            next_males[age + 1] = m_pop - m_deaths;
            next_females[age + 1] = f_pop - f_deaths;
        }

        // Age 103+ (Accumulator for the final cohort)
        // Those who were already 103+ survive to be 103+ again, minus their mortality.
        const m103_pop = self.state.males[103];
        const f103_pop = self.state.females[103];
        
        const m103_deaths = m103_pop * mortality_m[103];
        const f103_deaths = f103_pop * mortality_f[103];
        total_deaths += m103_deaths + f103_deaths;

        next_males[103] += m103_pop - m103_deaths;
        next_females[103] += f103_pop - f103_deaths;

        // 3. Commit state
        self.state.males = next_males;
        self.state.females = next_females;
        self.state.births = total_births;
        self.state.deaths = total_deaths;

        // Sum up total population
        for (self.state.males) |p| total_pop += p;
        for (self.state.females) |p| total_pop += p;
        self.state.total_pop = total_pop;
    }
};

/// Hardware-aligned single-year vital rate curves (ages 0..103+).
pub const VitalRates = struct {
    asfr: [104]f64 align(64),        // Age-specific fertility rate (births / female / yr)
    base_mort_m: [104]f64 align(64), // Baseline male mortality probability by age
    base_mort_f: [104]f64 align(64), // Baseline female mortality probability by age
};

/// Generate realistic global 2025 single-year UN WPP-style vital rates:
/// - Maternal ASFR peaking near age 27 (TFR ~ 2.25 births/woman, active ages 15..49)
/// - Siler / Gompertz-Makeham age-specific mortality (infant bump, youth trough,
///   exponential late-life aging; global life expectancy e0 ~ 73 years)
pub fn generateDefaultVitalRates() VitalRates {
    var rates = VitalRates{
        .asfr = [_]f64{0.0} ** 104,
        .base_mort_m = [_]f64{0.0} ** 104,
        .base_mort_f = [_]f64{0.0} ** 104,
    };

    // 1. Skewed maternal fertility bell (ages 15..49), normalized to global 2025 TFR = 2.25
    var asfr_sum: f64 = 0.0;
    for (15..50) |age| {
        const a: f64 = @floatFromInt(age);
        const x = a - 14.0; // shifted age > 0
        // Gamma-like shape peaking around age 27 (x=13)
        const raw = std.math.pow(f64, x, 3.2) * std.math.exp(-x / 4.0);
        rates.asfr[age] = raw;
        asfr_sum += raw;
    }
    const target_tfr: f64 = 2.25;
    for (15..50) |age| {
        rates.asfr[age] = (rates.asfr[age] / asfr_sum) * target_tfr;
    }

    // 2. Siler / Gompertz-Makeham mortality curve (ages 0..103)
    for (0..104) |age| {
        const a: f64 = @floatFromInt(age);
        // Infant/early childhood component + baseline adult hazard + Gompertz senescence
        const infant_m = 0.026 * std.math.exp(-1.1 * a);
        const makeham_m = 0.00055;
        const gompertz_m = 0.000042 * std.math.exp(0.089 * a);
        const q_m = @min(0.45, @max(0.0003, infant_m + makeham_m + gompertz_m));

        const infant_f = 0.022 * std.math.exp(-1.1 * a);
        const makeham_f = 0.00035;
        const gompertz_f = 0.000028 * std.math.exp(0.090 * a);
        const q_f = @min(0.42, @max(0.0002, infant_f + makeham_f + gompertz_f));

        rates.base_mort_m[age] = q_m;
        rates.base_mort_f[age] = q_f;
    }

    return rates;
}

/// Compute period life expectancy at birth (e0) from a single-year mortality vector.
pub fn computeLifeExpectancy(mort: *const [104]f64) f64 {
    var lx: f64 = 1.0;
    var total_person_years: f64 = 0.0;
    for (0..104) |age| {
        const q = @min(1.0, @max(0.0, mort[age]));
        const next_lx = lx * (1.0 - q);
        total_person_years += 0.5 * (lx + next_lx);
        lx = next_lx;
    }
    return total_person_years;
}

test "conservation check" {
    var dem = Demographics.init();
    
    // Seed with 1 million men and 1 million women aged 20
    var init_m = [_]f64{0} ** 104;
    var init_f = [_]f64{0} ** 104;
    init_m[20] = 1_000_000;
    init_f[20] = 1_000_000;
    dem.loadInitialData(init_m, init_f);

    const initial_pop = dem.state.total_pop;

    var asfr = [_]f64{0} ** 104;
    asfr[20] = 0.1; // 10% birth rate for 20 yr old females
    
    const mort_m = [_]f64{0.01} ** 104; // 1% mortality
    const mort_f = [_]f64{0.01} ** 104; // 1% mortality

    dem.step(asfr, mort_m, mort_f);

    const expected_pop = initial_pop + dem.state.births - dem.state.deaths;
    
    // Use floating point epsilon comparison
    try std.testing.expectApproxEqAbs(expected_pop, dem.state.total_pop, 0.0001);
}

test "default UN-style vital rates produce realistic TFR and life expectancy" {
    const rates = generateDefaultVitalRates();

    var tfr: f64 = 0.0;
    for (rates.asfr) |f| tfr += f;
    try std.testing.expectApproxEqAbs(@as(f64, 2.25), tfr, 1e-6);

    // Non-reproductive ages have zero fertility
    try std.testing.expectEqual(@as(f64, 0.0), rates.asfr[10]);
    try std.testing.expectEqual(@as(f64, 0.0), rates.asfr[55]);

    // U-shaped human mortality: infant > youth, elderly >> prime adult
    try std.testing.expect(rates.base_mort_m[0] > rates.base_mort_m[15]);
    try std.testing.expect(rates.base_mort_m[85] > 20.0 * rates.base_mort_m[25]);
    try std.testing.expect(rates.base_mort_f[65] < rates.base_mort_m[65]);

    const e0_m = computeLifeExpectancy(&rates.base_mort_m);
    const e0_f = computeLifeExpectancy(&rates.base_mort_f);
    try std.testing.expect(e0_m > 68.0 and e0_m < 78.0);
    try std.testing.expect(e0_f > e0_m and e0_f < 83.0);
}
