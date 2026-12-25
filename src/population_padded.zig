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
    /// 8-wide `f32` `sqrtps` root-survival factors (exact at `0.0` & `1.0`, `<1e-7` interior),
    /// and in-place backward aging with fused death/population accounting.
    pub fn stepWithSexRatioPtr(
        self: *Demographics,
        asfr: *const [104]f64,
        mortality_m: *const [104]f64,
        mortality_f: *const [104]f64,
        sex_ratio_at_birth: f64,
    ) void {
        const V4 = @Vector(4, f64);
        const V4f = @Vector(4, f32);
        const V8f = @Vector(8, f32);
        const v_zero: V4 = @splat(0.0);
        const v_one: V4 = @splat(1.0);

        // Precompute root-survival factors r[a] = sqrt(1 - clamp(q[a])) via 8-wide SIMD sqrtps.
        // Computing (1.0 - clamp(q)) in f64 before casting to f32 preserves full precision near q -> 1.0,
        // while exact 0.0 and 1.0 endpoints remain bit-exact and f64 cohort conservation stays exact.
        var rm: [104]f32 align(64) = undefined;
        var rf: [104]f32 align(64) = undefined;
        var i: usize = 0;
        while (i < 104) : (i += 8) {
            const qm0: V4 = mortality_m[i..][0..4].*;
            const qm1: V4 = mortality_m[i + 4 ..][0..4].*;
            const qf0: V4 = mortality_f[i..][0..4].*;
            const qf1: V4 = mortality_f[i + 4 ..][0..4].*;
            const sm0_f: V4f = @floatCast(v_one - @select(f64, qm0 > v_zero, @min(v_one, qm0), v_zero));
            const sm1_f: V4f = @floatCast(v_one - @select(f64, qm1 > v_zero, @min(v_one, qm1), v_zero));
            const sf0_f: V4f = @floatCast(v_one - @select(f64, qf0 > v_zero, @min(v_one, qf0), v_zero));
            const sf1_f: V4f = @floatCast(v_one - @select(f64, qf1 > v_zero, @min(v_one, qf1), v_zero));
            const sm8: V8f = std.simd.join(sm0_f, sm1_f);
            const sf8: V8f = std.simd.join(sf0_f, sf1_f);
            rm[i..][0..8].* = @sqrt(sm8);
            rf[i..][0..8].* = @sqrt(sf8);
        }

        const sm0 = clampSurv(mortality_m[0]);
        const sf0 = clampSurv(mortality_f[0]);
        const sm103 = clampSurv(mortality_m[103]);
        const sf103 = clampSurv(mortality_f[103]);
        self.stepWithRootSurvivalPtr(asfr, &rm, &rf, sm0, sf0, sm103, sf103, sex_ratio_at_birth);
    }

    /// Zero-copy pointer demographic step accepting precomputed root-survival vectors
    /// `rm[a] = sqrt(1 - clamp(q_m[a]))`, `rf[a] = sqrt(1 - clamp(q_f[a]))` and exact `f64`
    /// endpoint survivals `sm0, sf0, sm103, sf103` (`1 - clamp(q)`).
    /// Allows fused Collision-Zone callers (`main_padded.zig`, `e2e_harness.zig`, `monte_carlo.zig`)
    /// to eliminate intermediate `[104]f64` effective-mortality stack buffers completely while
    /// producing bit-identical results and preserving full IEEE-754 adversarial safety.
    pub fn stepWithRootSurvivalPtr(
        self: *Demographics,
        asfr: *const [104]f64,
        rm: *const [104]f32,
        rf: *const [104]f32,
        sm0_in: f64,
        sf0_in: f64,
        sm103_in: f64,
        sf103_in: f64,
        sex_ratio_at_birth: f64,
    ) void {
        const safe_srb = if (std.math.isNan(sex_ratio_at_birth) or std.math.isInf(sex_ratio_at_birth) or sex_ratio_at_birth <= 0.0)
            DEFAULT_SEX_RATIO_AT_BIRTH
        else
            @min(1.0e6, sex_ratio_at_birth);

        const sm0 = if (sm0_in > 0.0) @min(1.0, sm0_in) else 0.0;
        const sf0 = if (sf0_in > 0.0) @min(1.0, sf0_in) else 0.0;
        const sm103 = if (sm103_in > 0.0) @min(1.0, sm103_in) else 0.0;
        const sf103 = if (sf103_in > 0.0) @min(1.0, sf103_in) else 0.0;

        const V4 = @Vector(4, f64);
        const V4u = @Vector(4, u64);
        const V8f = @Vector(8, f32);
        const v_zero: V4 = @splat(0.0);
        const v_magic: V4u = @splat(0x0010_0000_0000_0000);
        const vf_zero: V8f = @splat(0.0);
        const vf_one: V8f = @splat(1.0);
        const v_true8: @Vector(8, bool) = @splat(true);

        // 1. Single-pass 2x-unrolled 4-wide SIMD births + prev_pop + IEEE-754 finite non-negative
        //    verification across all 104 elements of males, females, asfr, and [0, 1] check on rm/rf.
        var vb0: V4 = v_zero;
        var vb1: V4 = v_zero;
        var vprev0: V4 = v_zero;
        var vprev1: V4 = v_zero;
        var v_bad0: V4u = @splat(0);
        var v_bad1: V4u = @splat(0);
        var v_r_bad: @Vector(8, bool) = @splat(false);
        var i: usize = 0;
        while (i < 104) : (i += 8) {
            const m0: V4 = self.state.males[i..][0..4].*;
            const m1: V4 = self.state.males[i + 4 ..][0..4].*;
            const f0: V4 = self.state.females[i..][0..4].*;
            const f1: V4 = self.state.females[i + 4 ..][0..4].*;
            const a0: V4 = asfr[i..][0..4].*;
            const a1: V4 = asfr[i + 4 ..][0..4].*;
            const rm8: V8f = rm[i..][0..8].*;
            const rf8: V8f = rf[i..][0..8].*;

            const m0u: V4u = @bitCast(m0);
            const m1u: V4u = @bitCast(m1);
            const f0u: V4u = @bitCast(f0);
            const f1u: V4u = @bitCast(f1);
            const a0u: V4u = @bitCast(a0);
            const a1u: V4u = @bitCast(a1);

            v_bad0 |= (m0u | f0u | a0u) | ((m0u +% v_magic) | (f0u +% v_magic) | (a0u +% v_magic));
            v_bad1 |= (m1u | f1u | a1u) | ((m1u +% v_magic) | (f1u +% v_magic) | (a1u +% v_magic));
            const rm_bad = @select(bool, rm8 >= vf_zero, rm8 > vf_one, v_true8);
            const rf_bad = @select(bool, rf8 >= vf_zero, rf8 > vf_one, v_true8);
            v_r_bad = @select(bool, v_r_bad, v_true8, @select(bool, rm_bad, v_true8, rf_bad));

            vprev0 += m0 + f0;
            vprev1 += m1 + f1;
            vb0 += f0 * a0;
            vb1 += f1 * a1;
        }
        const prev_pop = @reduce(.Add, vprev0 + vprev1);
        const total_births = @reduce(.Add, vb0 + vb1);
        const has_invalid = ((@reduce(.Or, v_bad0 | v_bad1) & 0x8000_0000_0000_0000) != 0) or
            @reduce(.Or, v_r_bad) or
            !std.math.isFinite(total_births) or
            !std.math.isFinite(prev_pop);
        if (has_invalid) {
            self.stepWithRootSurvivalSlow(asfr, rm, rf, sm0, sf0, sm103, sf103, safe_srb);
            return;
        }

        self.stepCleanWithRootSurvivalPtr(total_births, prev_pop, rm, rf, sm0, sf0, sm103, sf103, safe_srb);
    }

    /// Fast in-place backward aging kernel for callers that have already computed and verified
    /// finite non-negative `males`, `females`, `total_births`, `prev_pop`, and `[0, 1]` root-survival
    /// arrays `rm`/`rf` during their single-pass Collision-Zone demographic aggregation.
    /// Eliminates a full redundant scan over `males`, `females`, and `asfr` while preserving
    /// exact conservation (`total_pop == prev_pop + births - deaths`).
    pub fn stepCleanWithRootSurvivalPtr(
        self: *Demographics,
        total_births_in: f64,
        prev_pop_in: f64,
        rm: *const [104]f32,
        rf: *const [104]f32,
        sm0_in: f64,
        sf0_in: f64,
        sm103_in: f64,
        sf103_in: f64,
        srb_in: f64,
    ) void {
        const total_births = sanitizePop(total_births_in);
        const prev_pop = sanitizePop(prev_pop_in);
        const safe_srb = if (std.math.isNan(srb_in) or std.math.isInf(srb_in) or srb_in <= 0.0)
            DEFAULT_SEX_RATIO_AT_BIRTH
        else
            @min(1.0e6, srb_in);
        const sm0 = if (sm0_in > 0.0) @min(1.0, sm0_in) else 0.0;
        const sf0 = if (sf0_in > 0.0) @min(1.0, sf0_in) else 0.0;
        const sm103 = if (sm103_in > 0.0) @min(1.0, sm103_in) else 0.0;
        const sf103 = if (sf103_in > 0.0) @min(1.0, sf103_in) else 0.0;

        const V4 = @Vector(4, f64);
        const V4f = @Vector(4, f32);
        const v_zero: V4 = @splat(0.0);

        const male_births = total_births * (safe_srb / (1.0 + safe_srb));
        const female_births = total_births * (1.0 / (1.0 + safe_srb));

        // Exact f64 infant separation survival at age 0:
        //   - Birth year: s_birth = (1 - q0)^(1 - a0)
        //   - Age 0 -> 1: s_01    = (1 - q0)^a0 * sqrt(1 - q1)
        const sm0_a0 = if (sm0 <= 0.0) 0.0 else if (sm0 >= 1.0) 1.0 else @exp(INFANT_SEPARATION_FACTOR * @log(sm0));
        const sf0_a0 = if (sf0 <= 0.0) 0.0 else if (sf0 >= 1.0) 1.0 else @exp(INFANT_SEPARATION_FACTOR * @log(sf0));
        const sm_birth = if (sm0_a0 > 0.0) sm0 / sm0_a0 else 0.0;
        const sf_birth = if (sf0_a0 > 0.0) sf0 / sf0_a0 else 0.0;

        // Age the population IN-PLACE backwards (all cohorts verified finite & >= 0).
        var total_pop: f64 = 0.0;

        // Age 103+ accumulator + Age 102 -> 103
        const surv_m103 = self.state.males[103] * sm103;
        const surv_f103 = self.state.females[103] * sf103;
        const surv_m102 = self.state.males[102] * (@as(f64, rm[102]) * @as(f64, rm[103]));
        const surv_f102 = self.state.females[102] * (@as(f64, rf[102]) * @as(f64, rf[103]));

        self.state.males[103] = surv_m103 + surv_m102;
        self.state.females[103] = surv_f103 + surv_f102;
        total_pop += self.state.males[103] + self.state.females[103];

        // Age 101 -> 102 (leaves exact 100 ages 1..100 = 12 pairs of 8 + 1 chunk of 4)
        const surv_m101 = self.state.males[101] * (@as(f64, rm[101]) * @as(f64, rm[102]));
        const surv_f101 = self.state.females[101] * (@as(f64, rf[101]) * @as(f64, rf[102]));
        self.state.males[102] = surv_m101;
        self.state.females[102] = surv_f101;
        total_pop += surv_m101 + surv_f101;

        // Ages 100 down to 5 -> 101 down to 6 (12 x 8-wide unrolled backward chunks, load-before-store)
        var vp0: V4 = v_zero;
        var vp1: V4 = v_zero;
        var base: usize = 93;
        while (true) {
            const mp0: V4 = self.state.males[base + 4 ..][0..4].*;
            const mp1: V4 = self.state.males[base..][0..4].*;
            const fp0: V4 = self.state.females[base + 4 ..][0..4].*;
            const fp1: V4 = self.state.females[base..][0..4].*;

            const rm_a0: V4f = rm[base + 4 ..][0..4].*;
            const rm_n0: V4f = rm[base + 5 ..][0..4].*;
            const rm_a1: V4f = rm[base..][0..4].*;
            const rm_n1: V4f = rm[base + 1 ..][0..4].*;

            const rf_a0: V4f = rf[base + 4 ..][0..4].*;
            const rf_n0: V4f = rf[base + 5 ..][0..4].*;
            const rf_a1: V4f = rf[base..][0..4].*;
            const rf_n1: V4f = rf[base + 1 ..][0..4].*;

            const sm0_v = mp0 * (@as(V4, rm_a0) * @as(V4, rm_n0));
            const sm1_v = mp1 * (@as(V4, rm_a1) * @as(V4, rm_n1));
            const sf0_v = fp0 * (@as(V4, rf_a0) * @as(V4, rf_n0));
            const sf1_v = fp1 * (@as(V4, rf_a1) * @as(V4, rf_n1));

            vp0 += sm0_v + sf0_v;
            vp1 += sm1_v + sf1_v;

            self.state.males[base + 5 ..][0..4].* = sm0_v;
            self.state.males[base + 1 ..][0..4].* = sm1_v;
            self.state.females[base + 5 ..][0..4].* = sf0_v;
            self.state.females[base + 1 ..][0..4].* = sf1_v;

            if (base == 5) break;
            base -= 8;
        }

        // Remaining 4 ages: 1..4 -> 2..5
        {
            const mp: V4 = self.state.males[1..][0..4].*;
            const fp: V4 = self.state.females[1..][0..4].*;
            const rm_a: V4f = rm[1..][0..4].*;
            const rm_n: V4f = rm[2..][0..4].*;
            const rf_a: V4f = rf[1..][0..4].*;
            const rf_n: V4f = rf[2..][0..4].*;
            const sm = mp * (@as(V4, rm_a) * @as(V4, rm_n));
            const sf = fp * (@as(V4, rf_a) * @as(V4, rf_n));
            vp0 += sm + sf;
            self.state.males[2..][0..4].* = sm;
            self.state.females[2..][0..4].* = sf;
        }
        total_pop += @reduce(.Add, vp0 + vp1);

        // Age 0 -> 1 transition
        const sm01 = self.state.males[0] * (sm0_a0 * @as(f64, rm[1]));
        const sf01 = self.state.females[0] * (sf0_a0 * @as(f64, rf[1]));
        self.state.males[1] = sm01;
        self.state.females[1] = sf01;
        total_pop += sm01 + sf01;

        // Age 0: New births surviving within-birth-year infant mortality
        const nm0 = male_births * sm_birth;
        const nf0 = female_births * sf_birth;
        self.state.males[0] = nm0;
        self.state.females[0] = nf0;
        total_pop += nm0 + nf0;

        self.state.births = total_births;
        self.state.deaths = @max(0.0, (prev_pop + total_births) - total_pop);
        self.state.total_pop = total_pop;
    }

    inline fn clampRootSurvScalar(r: f32) f64 {
        if (std.math.isNan(r)) return 1.0;
        if (r <= 0.0) return 0.0;
        if (r >= 1.0) return 1.0;
        return @as(f64, r);
    }

    inline fn clampRootSurvVec(r: @Vector(4, f32)) @Vector(4, f64) {
        const V4f = @Vector(4, f32);
        const vf_zero: V4f = @splat(0.0);
        const vf_one: V4f = @splat(1.0);
        const is_non_nan = r == r;
        const non_neg = @select(f32, r > vf_zero, r, vf_zero);
        const clamped = @select(f32, non_neg < vf_one, non_neg, vf_one);
        return @as(@Vector(4, f64), @select(f32, is_non_nan, clamped, vf_one));
    }

    /// Cold fallback for adversarial inputs containing NaN, +/-Inf, negative cohorts, out-of-range
    /// root-survival factors, or birth overflow.
    noinline fn stepWithRootSurvivalSlow(
        self: *Demographics,
        asfr: *const [104]f64,
        rm: *const [104]f32,
        rf: *const [104]f32,
        sm0: f64,
        sf0: f64,
        sm103: f64,
        sf103: f64,
        safe_srb: f64,
    ) void {
        const V4 = @Vector(4, f64);
        const V4f = @Vector(4, f32);
        const v_zero: V4 = @splat(0.0);
        const v_inf: V4 = @splat(std.math.inf(f64));
        const v_false: @Vector(4, bool) = @splat(false);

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

        const sm0_a0 = if (sm0 <= 0.0) 0.0 else if (sm0 >= 1.0) 1.0 else @exp(INFANT_SEPARATION_FACTOR * @log(sm0));
        const sf0_a0 = if (sf0 <= 0.0) 0.0 else if (sf0 >= 1.0) 1.0 else @exp(INFANT_SEPARATION_FACTOR * @log(sf0));
        const sm_birth = if (sm0_a0 > 0.0) sm0 / sm0_a0 else 0.0;
        const sf_birth = if (sf0_a0 > 0.0) sf0 / sf0_a0 else 0.0;

        var total_deaths: f64 = 0.0;
        var total_pop: f64 = 0.0;

        const m103_pop = sanitizePop(self.state.males[103]);
        const f103_pop = sanitizePop(self.state.females[103]);
        const surv_m103 = m103_pop * sm103;
        const surv_f103 = f103_pop * sf103;
        total_deaths += (m103_pop - surv_m103) + (f103_pop - surv_f103);

        const m102_pop = sanitizePop(self.state.males[102]);
        const f102_pop = sanitizePop(self.state.females[102]);
        const surv_m102 = m102_pop * (clampRootSurvScalar(rm[102]) * clampRootSurvScalar(rm[103]));
        const surv_f102 = f102_pop * (clampRootSurvScalar(rf[102]) * clampRootSurvScalar(rf[103]));
        total_deaths += (m102_pop - surv_m102) + (f102_pop - surv_f102);

        self.state.males[103] = surv_m103 + surv_m102;
        self.state.females[103] = surv_f103 + surv_f102;
        total_pop += self.state.males[103] + self.state.females[103];

        const m101_pop = sanitizePop(self.state.males[101]);
        const f101_pop = sanitizePop(self.state.females[101]);
        const surv_m101 = m101_pop * (clampRootSurvScalar(rm[101]) * clampRootSurvScalar(rm[102]));
        const surv_f101 = f101_pop * (clampRootSurvScalar(rf[101]) * clampRootSurvScalar(rf[102]));
        total_deaths += (m101_pop - surv_m101) + (f101_pop - surv_f101);
        self.state.males[102] = surv_m101;
        self.state.females[102] = surv_f101;
        total_pop += surv_m101 + surv_f101;

        var vd_sum: V4 = v_zero;
        var vp_sum: V4 = v_zero;
        var base: usize = 97;
        while (true) {
            const mr: V4 = self.state.males[base..][0..4].*;
            const fr: V4 = self.state.females[base..][0..4].*;
            const mp = @select(f64, @select(bool, mr > v_zero, mr < v_inf, v_false), mr, v_zero);
            const fp = @select(f64, @select(bool, fr > v_zero, fr < v_inf, v_false), fr, v_zero);

            const rm_a = clampRootSurvVec(@as(V4f, rm[base..][0..4].*));
            const rm_n = clampRootSurvVec(@as(V4f, rm[base + 1 ..][0..4].*));
            const rf_a = clampRootSurvVec(@as(V4f, rf[base..][0..4].*));
            const rf_n = clampRootSurvVec(@as(V4f, rf[base + 1 ..][0..4].*));

            const sm = mp * (rm_a * rm_n);
            const sf = fp * (rf_a * rf_n);
            vd_sum += (mp - sm) + (fp - sf);
            vp_sum += sm + sf;

            self.state.males[base + 1 ..][0..4].* = sm;
            self.state.females[base + 1 ..][0..4].* = sf;

            if (base == 1) break;
            base -= 4;
        }
        total_deaths += @reduce(.Add, vd_sum);
        total_pop += @reduce(.Add, vp_sum);

        const m0_pop = sanitizePop(self.state.males[0]);
        const f0_pop = sanitizePop(self.state.females[0]);
        const sm01 = m0_pop * (sm0_a0 * clampRootSurvScalar(rm[1]));
        const sf01 = f0_pop * (sf0_a0 * clampRootSurvScalar(rf[1]));
        total_deaths += (m0_pop - sm01) + (f0_pop - sf01);
        self.state.males[1] = sm01;
        self.state.females[1] = sf01;
        total_pop += sm01 + sf01;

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

test "Demographics: fast-path SIMD bit-matches slow fallback and stepWithRootSurvivalPtr" {
    const rates = generateDefaultVitalRates();
    var m_clean = [_]f64{25_000_000.0} ** 104;
    const f_clean = [_]f64{25_000_000.0} ** 104;
    m_clean[0] = 0.0;

    var dem_fast = Demographics.init();
    dem_fast.loadInitialData(m_clean, f_clean);

    // Negative zero at age 0 triggers the cold slow path without changing mathematical cohort values
    var m_slow = m_clean;
    m_slow[0] = -0.0;
    var dem_slow = Demographics.init();
    dem_slow.loadInitialData(m_slow, f_clean);

    dem_fast.stepWithSexRatioPtr(&rates.asfr, &rates.base_mort_m, &rates.base_mort_f, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);
    dem_slow.stepWithSexRatioPtr(&rates.asfr, &rates.base_mort_m, &rates.base_mort_f, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);

    try std.testing.expectApproxEqRel(dem_fast.state.total_pop, dem_slow.state.total_pop, 1.0e-12);
    try std.testing.expectApproxEqRel(dem_fast.state.births, dem_slow.state.births, 1.0e-12);
    try std.testing.expectApproxEqRel(dem_fast.state.deaths, dem_slow.state.deaths, 1.0e-12);
    // Age 0 reflects pairwise vs linear SIMD birth reduction (identical within <= 1e-14 rel tol)
    try std.testing.expectApproxEqRel(dem_fast.state.males[0], dem_slow.state.males[0], 1.0e-14);
    try std.testing.expectApproxEqRel(dem_fast.state.females[0], dem_slow.state.females[0], 1.0e-14);
    for (1..104) |a| {
        try std.testing.expectEqual(dem_fast.state.males[a], dem_slow.state.males[a]);
        try std.testing.expectEqual(dem_fast.state.females[a], dem_slow.state.females[a]);
    }
}

test "Demographics: sex_ratio_at_birth sanitization and custom split conservation" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    var init_f = [_]f64{0.0} ** 104;
    init_f[25] = 1_000_000.0;
    var asfr = [_]f64{0.0} ** 104;
    asfr[25] = 0.20; // 200,000 births
    const zero_mort = [_]f64{0.0} ** 104;

    // Invalid SRBs fall back identically to DEFAULT_SEX_RATIO_AT_BIRTH
    var d_ref = Demographics.init();
    d_ref.loadInitialData([_]f64{0.0} ** 104, init_f);
    d_ref.stepWithSexRatioPtr(&asfr, &zero_mort, &zero_mort, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);

    for ([_]f64{ nan, inf, -inf, 0.0, -1.5 }) |bad_srb| {
        var d = Demographics.init();
        d.loadInitialData([_]f64{0.0} ** 104, init_f);
        d.stepWithSexRatioPtr(&asfr, &zero_mort, &zero_mort, bad_srb);
        try std.testing.expectEqual(d_ref.state.males[0], d.state.males[0]);
        try std.testing.expectEqual(d_ref.state.females[0], d.state.females[0]);
    }

    // Custom SRB = 3.0 splits 75% male / 25% female exactly
    var d_custom = Demographics.init();
    d_custom.loadInitialData([_]f64{0.0} ** 104, init_f);
    d_custom.stepWithSexRatioPtr(&asfr, &zero_mort, &zero_mort, 3.0);
    try std.testing.expectApproxEqAbs(@as(f64, 150_000.0), d_custom.state.males[0], 1.0e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 50_000.0), d_custom.state.females[0], 1.0e-6);
}

test "Demographics: stepWithRootSurvivalPtr and stepCleanWithRootSurvivalPtr reject adversarial rm/rf and scalars" {
    const asfr = [_]f64{0.0} ** 104;
    const init_m = [_]f64{1_000_000.0} ** 104;
    const init_f = [_]f64{1_000_000.0} ** 104;

    // 1. Adversarial rm/rf containing NaN, +/-Inf, negative, and >1.0 must never produce NaN,
    //    negative cohorts, or spontaneous population creation (> prev_pop + births)
    var rm = [_]f32{0.99} ** 104;
    var rf = [_]f32{0.99} ** 104;
    rm[1] = std.math.nan(f32);
    rm[20] = 2.5;
    rm[50] = -1.0;
    rm[102] = std.math.inf(f32);
    rf[15] = -std.math.inf(f32);
    rf[40] = std.math.nan(f32);
    rf[103] = 3.0;

    var dem = Demographics.init();
    dem.loadInitialData(init_m, init_f);
    const prev_pop = dem.state.total_pop;
    dem.stepWithRootSurvivalPtr(&asfr, &rm, &rf, 1.0, 1.0, 1.0, 1.0, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);

    try std.testing.expect(std.math.isFinite(dem.state.total_pop) and dem.state.total_pop >= 0.0);
    try std.testing.expect(std.math.isFinite(dem.state.deaths) and dem.state.deaths >= 0.0);
    try std.testing.expect(dem.state.total_pop <= prev_pop + dem.state.births + 1.0e-6);
    for (0..104) |a| {
        try std.testing.expect(std.math.isFinite(dem.state.males[a]) and dem.state.males[a] >= 0.0);
        try std.testing.expect(std.math.isFinite(dem.state.females[a]) and dem.state.females[a] >= 0.0);
        // No cohort (except 103+ accumulator) can exceed initial cohort size of 1,000,000
        if (a < 103) {
            try std.testing.expect(dem.state.males[a] <= 1_000_000.0 + 1.0e-6);
            try std.testing.expect(dem.state.females[a] <= 1_000_000.0 + 1.0e-6);
        }
    }

    // 2. stepCleanWithRootSurvivalPtr sanitizes invalid scalar args (e.g. srb = -1.0, NaN births)
    const valid_r = [_]f32{0.99} ** 104;
    var dem2 = Demographics.init();
    dem2.loadInitialData(init_m, init_f);
    dem2.stepCleanWithRootSurvivalPtr(std.math.nan(f64), -100.0, &valid_r, &valid_r, 1.0, 1.0, 1.0, 1.0, -1.0);
    try std.testing.expect(std.math.isFinite(dem2.state.total_pop) and dem2.state.total_pop > 0.0);
    try std.testing.expectEqual(@as(f64, 0.0), dem2.state.births);
    try std.testing.expect(std.math.isFinite(dem2.state.deaths) and dem2.state.deaths >= 0.0);
}
