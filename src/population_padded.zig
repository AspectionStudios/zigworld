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

    pub const DEFAULT_SEX_RATIO_AT_BIRTH: f64 = 1.05;
    /// Standard demographic infant mortality separation factor (a0 ~ 0.15: ~85% of age-0
    /// mortality occurs within the calendar year of birth, ~15% in the following calendar year).
    pub const INFANT_SEPARATION_FACTOR: f64 = 0.15;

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

    /// Step the population forward by 1 year (dt = 1.0) using the standard biological
    /// 1.05:1.00 male-to-female sex ratio at birth.
    /// Delegates to `stepWithSexRatio` with Lexis-consistent half-year exposure timing.
    pub inline fn step(self: *Demographics, asfr: [104]f64, mortality_m: [104]f64, mortality_f: [104]f64) void {
        self.stepWithSexRatioPtr(&asfr, &mortality_m, &mortality_f, DEFAULT_SEX_RATIO_AT_BIRTH);
    }

    inline fn sanitizePop(v: f64) f64 {
        return if (v > 0.0 and v < std.math.inf(f64)) v else 0.0;
    }

    inline fn clampSurv(q: f64) f64 {
        // Returns 1.0 - clamp(q, 0.0, 1.0), mapping NaN -> 1.0 cleanly.
        const cq = if (q > 0.0) @min(1.0, q) else 0.0;
        return 1.0 - cq;
    }

    /// Step the population forward by 1 year (dt = 1.0) with configurable Sex Ratio at Birth
    /// and continuous, Lexis-consistent geometric survival exposure:
    /// - Births occur uniformly during the calendar year -> birth-year survival is `(1 - q[0])^(1 - a0)`
    ///   and age `0 -> 1` survival is `(1 - q[0])^a0 * sqrt(1 - q[1])`, so the cumulative birth-to-age-1
    ///   survival probability equals `1 - q[0]` exactly when `q[1] = 0` and hits `0.0` smoothly at `q[0] = 1`.
    /// - Cohorts aging from `age -> age + 1` (`1..102`) experience smooth geometric mid-interval survival
    ///   `sqrt(1 - q[age]) * sqrt(1 - q[age + 1]) == sqrt((1 - q[age]) * (1 - q[age + 1]))`, eliminating
    ///   both the 0.5-year age shift relative to life tables and any branch discontinuity at `q = 1.0`,
    ///   computed via 4-wide SIMD `sqrtps` root-survival precomputation and zero-copy in-place backward aging.
    /// - All population, fertility, and mortality inputs are sanitized against NaN/Inf/out-of-range values
    ///   to guarantee finiteness, non-negativity, and exact conservation (`total_pop == initial + births - deaths`).
    pub inline fn stepWithSexRatio(
        self: *Demographics,
        asfr: [104]f64,
        mortality_m: [104]f64,
        mortality_f: [104]f64,
        sex_ratio_at_birth: f64,
    ) void {
        self.stepWithSexRatioPtr(&asfr, &mortality_m, &mortality_f, sex_ratio_at_birth);
    }

    /// Zero-copy pointer implementation of `stepWithSexRatio` using 4-wide SIMD births,
    /// 4-wide `f32` `sqrtps` root-survival factors (exact at `0.0` & `1.0`, `<1e-7` interior),
    /// and in-place backward aging with fused death/population accounting.
    pub fn stepWithSexRatioPtr(
        self: *Demographics,
        asfr: *const [104]f64,
        mortality_m: *const [104]f64,
        mortality_f: *const [104]f64,
        sex_ratio_at_birth: f64,
    ) void {
        const safe_srb = if (std.math.isNan(sex_ratio_at_birth) or std.math.isInf(sex_ratio_at_birth) or sex_ratio_at_birth <= 0.0)
            DEFAULT_SEX_RATIO_AT_BIRTH
        else
            @min(1.0e6, sex_ratio_at_birth);

        const V4 = @Vector(4, f64);
        const V4f = @Vector(4, f32);
        const v_zero: V4 = @splat(0.0);
        const v_one: V4 = @splat(1.0);
        const v_inf: V4 = @splat(std.math.inf(f64));
        const v_false: @Vector(4, bool) = @splat(false);

        // 1. Calculate Births (4-wide branchless SIMD sanitization so 0 * +Inf or overflow never yields NaN)
        var vb_sum: V4 = v_zero;
        var i: usize = 0;
        while (i < 104) : (i += 4) {
            const f_raw: V4 = self.state.females[i..][0..4].*;
            const a_raw: V4 = asfr[i..][0..4].*;
            const fp = @select(f64, @select(bool, f_raw > v_zero, f_raw < v_inf, v_false), f_raw, v_zero);
            const ap = @select(f64, @select(bool, a_raw > v_zero, a_raw < v_inf, v_false), a_raw, v_zero);
            const b = fp * ap;
            vb_sum += @select(f64, b < v_inf, b, v_zero);
        }
        var total_births = @reduce(.Add, vb_sum);
        if (!std.math.isFinite(total_births)) {
            total_births = 0.0;
        }

        const male_births = total_births * (safe_srb / (1.0 + safe_srb));
        const female_births = total_births * (1.0 / (1.0 + safe_srb));

        // 2. Precompute root-survival factors r[a] = sqrt(1 - clamp(q[a])) via 4-wide SIMD sqrtps.
        //    Computing (1.0 - clamp(q)) in f64 before casting to f32 preserves full precision near q -> 1.0,
        //    while exact 0.0 and 1.0 endpoints remain bit-exact and f64 cohort conservation stays exact.
        var rm: [104]f32 align(64) = undefined;
        var rf: [104]f32 align(64) = undefined;
        i = 0;
        while (i < 104) : (i += 4) {
            const qm: V4 = mortality_m[i..][0..4].*;
            const qf: V4 = mortality_f[i..][0..4].*;
            const sm_d = v_one - @select(f64, qm > v_zero, @min(v_one, qm), v_zero);
            const sf_d = v_one - @select(f64, qf > v_zero, @min(v_one, qf), v_zero);
            const sm_f: V4f = @floatCast(sm_d);
            const sf_f: V4f = @floatCast(sf_d);
            rm[i..][0..4].* = @sqrt(sm_f);
            rf[i..][0..4].* = @sqrt(sf_f);
        }

        // Exact f64 infant separation survival at age 0:
        //   - Birth year: s_birth = (1 - q0)^(1 - a0)
        //   - Age 0 -> 1: s_01    = (1 - q0)^a0 * sqrt(1 - q1)
        const sm0 = clampSurv(mortality_m[0]);
        const sf0 = clampSurv(mortality_f[0]);
        const sm0_a0 = if (sm0 <= 0.0) 0.0 else if (sm0 >= 1.0) 1.0 else @exp(INFANT_SEPARATION_FACTOR * @log(sm0));
        const sf0_a0 = if (sf0 <= 0.0) 0.0 else if (sf0 >= 1.0) 1.0 else @exp(INFANT_SEPARATION_FACTOR * @log(sf0));
        const sm_birth = if (sm0_a0 > 0.0) sm0 / sm0_a0 else 0.0;
        const sf_birth = if (sf0_a0 > 0.0) sf0 / sf0_a0 else 0.0;

        // 3. Age the population IN-PLACE backwards (eliminates 3,328 bytes of temporary array zero/copy)
        //    with fused death and total_pop accumulation.
        var total_deaths: f64 = 0.0;
        var total_pop: f64 = 0.0;

        // Age 103+ accumulator + Age 102 -> 103
        const m103_pop = sanitizePop(self.state.males[103]);
        const f103_pop = sanitizePop(self.state.females[103]);
        const sm103 = m103_pop * clampSurv(mortality_m[103]);
        const sf103 = f103_pop * clampSurv(mortality_f[103]);
        total_deaths += (m103_pop - sm103) + (f103_pop - sf103);

        const m102_pop = sanitizePop(self.state.males[102]);
        const f102_pop = sanitizePop(self.state.females[102]);
        const surv_m102 = m102_pop * (@as(f64, rm[102]) * @as(f64, rm[103]));
        const surv_f102 = f102_pop * (@as(f64, rf[102]) * @as(f64, rf[103]));
        total_deaths += (m102_pop - surv_m102) + (f102_pop - surv_f102);

        self.state.males[103] = sm103 + surv_m102;
        self.state.females[103] = sf103 + surv_f102;
        total_pop += self.state.males[103] + self.state.females[103];

        // Age 101 -> 102 (leaves exact 100 ages 1..100 = 25 x 4-wide SIMD chunks)
        const m101_pop = sanitizePop(self.state.males[101]);
        const f101_pop = sanitizePop(self.state.females[101]);
        const surv_m101 = m101_pop * (@as(f64, rm[101]) * @as(f64, rm[102]));
        const surv_f101 = f101_pop * (@as(f64, rf[101]) * @as(f64, rf[102]));
        total_deaths += (m101_pop - surv_m101) + (f101_pop - surv_f101);
        self.state.males[102] = surv_m101;
        self.state.females[102] = surv_f101;
        total_pop += surv_m101 + surv_f101;

        // Ages 100 down to 1 -> 101 down to 2 (25 chunks of 4, strictly non-overlapping read-before-write)
        var vd_sum: V4 = v_zero;
        var vp_sum: V4 = v_zero;
        var base: usize = 97;
        while (true) {
            const mr: V4 = self.state.males[base..][0..4].*;
            const fr: V4 = self.state.females[base..][0..4].*;
            const mp = @select(f64, @select(bool, mr > v_zero, mr < v_inf, v_false), mr, v_zero);
            const fp = @select(f64, @select(bool, fr > v_zero, fr < v_inf, v_false), fr, v_zero);

            const rm_a: V4f = rm[base..][0..4].*;
            const rm_n: V4f = rm[base + 1 ..][0..4].*;
            const rf_a: V4f = rf[base..][0..4].*;
            const rf_n: V4f = rf[base + 1 ..][0..4].*;

            const sm = mp * @as(V4, rm_a * rm_n);
            const sf = fp * @as(V4, rf_a * rf_n);
            vd_sum += (mp - sm) + (fp - sf);
            vp_sum += sm + sf;

            self.state.males[base + 1 ..][0..4].* = sm;
            self.state.females[base + 1 ..][0..4].* = sf;

            if (base == 1) break;
            base -= 4;
        }
        total_deaths += @reduce(.Add, vd_sum);
        total_pop += @reduce(.Add, vp_sum);

        // Age 0 -> 1 transition
        const m0_pop = sanitizePop(self.state.males[0]);
        const f0_pop = sanitizePop(self.state.females[0]);
        const sm01 = m0_pop * (sm0_a0 * @as(f64, rm[1]));
        const sf01 = f0_pop * (sf0_a0 * @as(f64, rf[1]));
        total_deaths += (m0_pop - sm01) + (f0_pop - sf01);
        self.state.males[1] = sm01;
        self.state.females[1] = sf01;
        total_pop += sm01 + sf01;

        // Age 0: New births surviving within-birth-year infant mortality
        const nm0 = male_births * sm_birth;
        const nf0 = female_births * sf_birth;
        total_deaths += (male_births - nm0) + (female_births - nf0);
        self.state.males[0] = nm0;
        self.state.females[0] = nf0;
        total_pop += nm0 + nf0;

        self.state.births = total_births;
        self.state.deaths = total_deaths;
        self.state.total_pop = total_pop;
    }
};

/// Hardware-aligned single-year vital rate curves (ages 0..103+).
pub const VitalRates = struct {
    asfr: [104]f64 align(64), // Age-specific fertility rate (births / female / yr)
    base_mort_m: [104]f64 align(64), // Baseline male mortality probability by age
    base_mort_f: [104]f64 align(64), // Baseline female mortality probability by age
};

/// Generate realistic global 2025 single-year UN WPP-style vital rates:
/// - Maternal ASFR peaking near age 27 (TFR ~ 2.25 births/woman, active ages 15..49)
/// - Siler / Gompertz-Makeham age-specific mortality (infant bump, youth trough,
///   exponential late-life aging; global life expectancy e0 ~ 75–80 years)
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

/// Compute period life expectancy at birth (e0) from a single-year mortality vector,
/// using the exact Lexis infant separation factor `a0 = 0.15` at age 0 and `0.5` thereafter.
pub fn computeLifeExpectancy(mort: *const [104]f64) f64 {
    var lx: f64 = 1.0;
    var total_person_years: f64 = 0.0;
    for (0..104) |age| {
        const q = @min(1.0, @max(0.0, mort[age]));
        const next_lx = lx * (1.0 - q);
        const ax: f64 = if (age == 0) Demographics.INFANT_SEPARATION_FACTOR else 0.5;
        total_person_years += next_lx + ax * (lx - next_lx);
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
