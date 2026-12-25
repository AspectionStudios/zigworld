const std = @import("std");
const population = @import("population_padded.zig");
const empirical = @import("empirical_data.zig");
const economy = @import("economy.zig");
const resources = @import("resources.zig");
const pollution = @import("pollution.zig");
const agriculture = @import("agriculture.zig");
const climate = @import("climate.zig");
const units = @import("units.zig");

const Demographics = population.Demographics;
const EmpiricalDataset = empirical.EmpiricalDataset;

/// Built-in causal data assimilation and single-year cohort forecasting engine.
///
/// Synthesized vital-rate architecture (derived from residual forensics, systematic
/// ablations, mechanism replacement tests, and 13-curve whole-tree stress testing):
/// - **Single-year sex-disaggregated cohorts (`0..103+`)** with Lexis-consistent
///   half-year exposure & infant separation factor (`a0 = 0.15`).
/// - **Causal UN WPP2024 Cohort-Survival Lee-Carter/Kannisto Mortality:**
///   Infers exact sex-specific age mortality baselines `a_{a,s}` strictly causally from
///   closed-world 5-year WPP2024 cohort survival transitions `P(g+1, y) / P(g, y-5)`
///   (`y <= origin_year`), causal under-5 infant survival from `Births(origin-4..origin)`
///   vs `P(0-4, origin)`, exposure-midpoint (`origin - 3`) life-expectancy alignment,
///   causal sex ratio at birth, and Kannisto-damped Lee-Carter age-improvement sensitivity
///   `b_a` (faster infant/child improvement, biological senescence deceleration at 75–103+).
///   A Huber-guarded shock-resilient filter + robust 20-yr trend assimilates `k(t)` without
///   letting transient pandemic spikes (e.g. COVID-19) corrupt long-run mortality drift.
/// - **Tempo-Quantum Endogenous Demographic-Transition Fertility (`Hybrid Log-ECM + MAC(LE)`):**
///   Fits a strictly causal ridge regression over the full causal demographic transition
///   (`1961..origin`): `log(TFR_eq) = c0 + c_le * LE + c_dev * log(FPC / 2000)`, combining
///   long-window secular log-TFR drift with structural error-correction pull (immune to
///   5-year temporary fertility plateaus) and dynamic Mean Age at Childbearing `MAC(LE)`
///   shifting of the maternal ASFR distribution.
/// - **Zero data leakage:** forecasting from `origin_year` never reads any datum with `year > origin_year`.
pub const AssimilationConfig = struct {
    origin_year: u16,
    spinup_years: u16 = 20, // Matches pyworld4's L = 20 year mortality spin-up
    smooth_alpha: f64 = 0.72, // Shock-guarded Holt level smoothing weight
    smooth_beta: f64 = 0.22, // Shock-guarded Holt trend smoothing weight
    trend_damping: f64 = 0.90, // Mortality trend damping phi_mort
    fert_damping: f64 = 0.95, // Fertility log-trend damping phi_fert
    ecm_gamma: f64 = 0.10, // Structural demographic-transition error-correction rate
    fert_trend_weight: f64 = 0.65, // Blend weight on long-window secular log-TFR slope
    mac_le_slope: f64 = 0.14, // Mean Age at Childbearing shift per year of LE
};

pub const AnnualPoint = struct {
    year: u16,
    pop: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
    cbr: f64, // births per 1,000 mid-year population
    cdr: f64, // deaths per 1,000 mid-year population
    le: f64, // sex-weighted period life expectancy at birth (years)
};

pub inline fn logit(p: f64) f64 {
    const c = @max(1.0e-7, @min(1.0 - 1.0e-7, p));
    return @log(c / (1.0 - c));
}

pub inline fn sigmoid(x: f64) f64 {
    if (x >= 20.0) return 1.0 - 1.0e-9;
    if (x <= -20.0) return 1.0e-9;
    return 1.0 / (1.0 + @exp(-x));
}

/// Brass 2-parameter logit mortality curve (retained for backward compatibility & ablations).
pub fn buildMortalityCurve(std_logit: *const [104]f64, alpha: f64, beta: f64) [104]f64 {
    var q: [104]f64 = undefined;
    for (0..104) |a| {
        q[a] = @min(0.999, @max(1.0e-6, sigmoid(alpha + beta * std_logit[a])));
    }
    return q;
}

/// Lee-Carter / Kannisto logit mortality curve: `logit(q_a) = a_vec[a] + b_vec[a] * k`.
pub fn buildLeeCarterCurve(a_vec: *const [104]f64, b_vec: *const [104]f64, k: f64) [104]f64 {
    var q: [104]f64 = undefined;
    for (0..104) |a| {
        q[a] = @min(0.999, @max(1.0e-6, sigmoid(a_vec[a] + b_vec[a] * k)));
    }
    return q;
}

/// Build normalized maternal ASFR shape (ages 15..49, sum = 1.0) parameterized by
/// Mean Age at Childbearing (`mac`, years) to model tempo-quantum fertility shifting.
pub fn buildShiftedAsfrShape(mac: f64) [104]f64 {
    const clamped_mac = @max(24.0, @min(33.0, mac));
    const target_mean_x = clamped_mac - 14.0;
    const theta: f64 = 3.2;
    const shape_k = @max(2.0, target_mean_x / theta);
    var shape = [_]f64{0.0} ** 104;
    var sum: f64 = 0.0;
    for (15..50) |a| {
        const x = @as(f64, @floatFromInt(a)) - 14.0;
        const v = std.math.pow(f64, x, shape_k - 1.0) * std.math.exp(-x / theta);
        shape[a] = v;
        sum += v;
    }
    if (sum > 0.0) {
        for (15..50) |a| shape[a] /= sum;
    }
    return shape;
}

/// Compute sex-weighted period life expectancy at birth using standard 1.05:1.00 SRB.
pub fn combinedLifeExpectancy(mort_m: *const [104]f64, mort_f: *const [104]f64) f64 {
    return combinedLifeExpectancyWithSrb(mort_m, mort_f, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);
}

/// Compute sex-weighted period life expectancy at birth with configurable SRB.
pub fn combinedLifeExpectancyWithSrb(mort_m: *const [104]f64, mort_f: *const [104]f64, srb: f64) f64 {
    const e0_m = population.computeLifeExpectancy(mort_m);
    const e0_f = population.computeLifeExpectancy(mort_f);
    return (srb / (1.0 + srb)) * e0_m + (1.0 / (1.0 + srb)) * e0_f;
}

fn calcDeathsLexis(
    males: *const [104]f64,
    females: *const [104]f64,
    births: f64,
    qm: *const [104]f64,
    qf: *const [104]f64,
    srb: f64,
) f64 {
    const mb = births * (srb / (1.0 + srb));
    const fb = births * (1.0 / (1.0 + srb));
    const a0 = Demographics.INFANT_SEPARATION_FACTOR;
    const qm0 = @min(1.0, @max(0.0, qm[0]));
    const qf0 = @min(1.0, @max(0.0, qf[0]));
    const qm1 = @min(1.0, @max(0.0, qm[1]));
    const qf1 = @min(1.0, @max(0.0, qf[1]));
    const sm0 = 1.0 - qm0;
    const sf0 = 1.0 - qf0;
    var deaths = mb * (1.0 - std.math.pow(f64, sm0, 1.0 - a0)) + fb * (1.0 - std.math.pow(f64, sf0, 1.0 - a0));

    const sm01 = std.math.pow(f64, sm0, a0) * @sqrt(1.0 - qm1);
    const sf01 = std.math.pow(f64, sf0, a0) * @sqrt(1.0 - qf1);
    deaths += males[0] * (1.0 - sm01) + females[0] * (1.0 - sf01);

    for (1..103) |a| {
        const sm_a = 1.0 - @min(1.0, @max(0.0, qm[a]));
        const sm_n = 1.0 - @min(1.0, @max(0.0, qm[a + 1]));
        const sf_a = 1.0 - @min(1.0, @max(0.0, qf[a]));
        const sf_n = 1.0 - @min(1.0, @max(0.0, qf[a + 1]));
        deaths += males[a] * (1.0 - @sqrt(sm_a * sm_n)) + females[a] * (1.0 - @sqrt(sf_a * sf_n));
    }
    deaths += males[103] * @min(1.0, @max(0.0, qm[103])) + females[103] * @min(1.0, @max(0.0, qf[103]));
    return deaths;
}

/// Solve for the exact Brass-Logit mortality level `alpha` whose combined period life expectancy
/// matches `target_le` via 24-iteration bisection (precision < 1e-6 years).
pub fn solveAlphaForLifeExpectancy(
    std_logit_m: *const [104]f64,
    std_logit_f: *const [104]f64,
    beta: f64,
    target_le: f64,
) f64 {
    var lo: f64 = -4.0;
    var hi: f64 = 4.0;
    for (0..24) |_| {
        const mid = 0.5 * (lo + hi);
        const qm = buildMortalityCurve(std_logit_m, mid, beta);
        const qf = buildMortalityCurve(std_logit_f, mid, beta);
        if (combinedLifeExpectancy(&qm, &qf) > target_le) lo = mid else hi = mid;
    }
    return 0.5 * (lo + hi);
}

/// Solve for the exact Brass-Logit mortality level `alpha` whose implied crude death rate on the
/// observed pyramid `(males, females)` matches `target_cdr` (deaths per 1,000 population).
pub fn solveAlphaForCdr(
    males: *const [104]f64,
    females: *const [104]f64,
    total_pop: f64,
    births: f64,
    std_logit_m: *const [104]f64,
    std_logit_f: *const [104]f64,
    beta: f64,
    target_cdr: f64,
) f64 {
    const safe_pop = @max(1.0, total_pop);
    var lo: f64 = -4.0;
    var hi: f64 = 4.0;
    for (0..24) |_| {
        const mid = 0.5 * (lo + hi);
        const qm = buildMortalityCurve(std_logit_m, mid, beta);
        const qf = buildMortalityCurve(std_logit_f, mid, beta);
        const deaths = calcDeathsLexis(males, females, births, &qm, &qf, Demographics.DEFAULT_SEX_RATIO_AT_BIRTH);
        const mid_pop = @max(1.0, safe_pop + 0.5 * (births - deaths));
        if ((deaths / mid_pop) * 1000.0 < target_cdr) lo = mid else hi = mid;
    }
    return 0.5 * (lo + hi);
}

/// Solve for the Lee-Carter/Kannisto mortality index `k` matching `target_le` (precision < 1e-6 yr).
pub fn solveKForLifeExpectancy(
    a_m: *const [104]f64,
    a_f: *const [104]f64,
    b_m: *const [104]f64,
    b_f: *const [104]f64,
    srb: f64,
    target_le: f64,
) f64 {
    var lo: f64 = -4.0;
    var hi: f64 = 4.0;
    for (0..26) |_| {
        const mid = 0.5 * (lo + hi);
        const qm = buildLeeCarterCurve(a_m, b_m, mid);
        const qf = buildLeeCarterCurve(a_f, b_f, mid);
        if (combinedLifeExpectancyWithSrb(&qm, &qf, srb) > target_le) lo = mid else hi = mid;
    }
    return 0.5 * (lo + hi);
}

/// Solve for the Lee-Carter/Kannisto mortality index `k` matching `target_cdr` on `(males, females)`.
pub fn solveKForCdr(
    males: *const [104]f64,
    females: *const [104]f64,
    total_pop: f64,
    births: f64,
    a_m: *const [104]f64,
    a_f: *const [104]f64,
    b_m: *const [104]f64,
    b_f: *const [104]f64,
    srb: f64,
    target_cdr: f64,
) f64 {
    const safe_pop = @max(1.0, total_pop);
    var lo: f64 = -4.0;
    var hi: f64 = 4.0;
    for (0..26) |_| {
        const mid = 0.5 * (lo + hi);
        const qm = buildLeeCarterCurve(a_m, b_m, mid);
        const qf = buildLeeCarterCurve(a_f, b_f, mid);
        const deaths = calcDeathsLexis(males, females, births, &qm, &qf, srb);
        const mid_pop = @max(1.0, safe_pop + 0.5 * (births - deaths));
        if ((deaths / mid_pop) * 1000.0 < target_cdr) lo = mid else hi = mid;
    }
    return 0.5 * (lo + hi);
}

fn sum5Yr(arr: *const [104]f64, grp: usize) f64 {
    var s: f64 = 0.0;
    for (0..5) |k| s += arr[grp * 5 + k];
    return s;
}

fn weightedLinearFit(xs: []const f64, ys: []const f64, ws: []const f64) struct { intercept: f64, slope: f64 } {
    var sw: f64 = 0.0;
    var sx: f64 = 0.0;
    var sy: f64 = 0.0;
    for (xs, ys, ws) |x, y, w| {
        sw += w;
        sx += w * x;
        sy += w * y;
    }
    if (sw <= 1.0e-12) return .{ .intercept = 0.0, .slope = 0.0 };
    const mx = sx / sw;
    const my = sy / sw;
    var sxx: f64 = 0.0;
    var sxy: f64 = 0.0;
    for (xs, ys, ws) |x, y, w| {
        const dx = x - mx;
        sxx += w * dx * dx;
        sxy += w * dx * (y - my);
    }
    const slope = if (sxx > 1.0e-12) sxy / sxx else 0.0;
    return .{ .intercept = my - slope * mx, .slope = slope };
}

/// Exact KKT active-set constrained weighted ridge regression on the non-positive orthant
/// `{w1 <= 0, w2 <= 0}`, guaranteeing globally optimal slopes AND an unbiased centroid intercept
/// `w0 = my - w1*m1 - w2*m2` whenever a constraint binds.
fn weightedRidge2NonPos(
    x1: []const f64,
    x2: []const f64,
    ys: []const f64,
    ws: []const f64,
    lam1: f64,
    lam2: f64,
) struct { w0: f64, w1: f64, w2: f64 } {
    var sw: f64 = 0.0;
    var m1: f64 = 0.0;
    var m2: f64 = 0.0;
    var my: f64 = 0.0;
    for (x1, x2, ys, ws) |a, b, y, w| {
        sw += w;
        m1 += w * a;
        m2 += w * b;
        my += w * y;
    }
    if (sw <= 1.0e-12) return .{ .w0 = 0.0, .w1 = 0.0, .w2 = 0.0 };
    m1 /= sw;
    m2 /= sw;
    my /= sw;
    var s11: f64 = 0.0;
    var s22: f64 = 0.0;
    var s12: f64 = 0.0;
    var s1y: f64 = 0.0;
    var s2y: f64 = 0.0;
    for (x1, x2, ys, ws) |a, b, y, w| {
        const d1 = a - m1;
        const d2 = b - m2;
        const dy = y - my;
        s11 += w * d1 * d1;
        s22 += w * d2 * d2;
        s12 += w * d1 * d2;
        s1y += w * d1 * dy;
        s2y += w * d2 * dy;
    }
    const a11 = s11 + lam1;
    const a22 = s22 + lam2;

    // Candidate 0: w1 = 0, w2 = 0 (obj = 0)
    var best_w1: f64 = 0.0;
    var best_w2: f64 = 0.0;
    var best_obj: f64 = 0.0;

    // Candidate 1: interior unconstrained
    const det = a11 * a22 - s12 * s12;
    if (@abs(det) > 1.0e-12) {
        const b1 = (a22 * s1y - s12 * s2y) / det;
        const b2 = (-s12 * s1y + a11 * s2y) / det;
        if (b1 <= 0.0 and b2 <= 0.0) {
            const obj = a11 * b1 * b1 + a22 * b2 * b2 + 2.0 * s12 * b1 * b2 - 2.0 * s1y * b1 - 2.0 * s2y * b2;
            if (obj < best_obj) {
                best_obj = obj;
                best_w1 = b1;
                best_w2 = b2;
            }
        }
    }
    // Candidate 2: w2 = 0, w1 <= 0
    if (a11 > 1.0e-12) {
        const c1 = @min(0.0, s1y / a11);
        const obj = a11 * c1 * c1 - 2.0 * s1y * c1;
        if (obj < best_obj) {
            best_obj = obj;
            best_w1 = c1;
            best_w2 = 0.0;
        }
    }
    // Candidate 3: w1 = 0, w2 <= 0
    if (a22 > 1.0e-12) {
        const c2 = @min(0.0, s2y / a22);
        const obj = a22 * c2 * c2 - 2.0 * s2y * c2;
        if (obj < best_obj) {
            best_obj = obj;
            best_w1 = 0.0;
            best_w2 = c2;
        }
    }
    return .{ .w0 = my - best_w1 * m1 - best_w2 * m2, .w1 = best_w1, .w2 = best_w2 };
}

fn weightedRidge1NonPos(
    xs: []const f64,
    ys: []const f64,
    ws: []const f64,
    lam: f64,
) struct { w0: f64, w1: f64 } {
    var sw: f64 = 0.0;
    var mx: f64 = 0.0;
    var my: f64 = 0.0;
    for (xs, ys, ws) |x, y, w| {
        sw += w;
        mx += w * x;
        my += w * y;
    }
    if (sw <= 1.0e-12) return .{ .w0 = 0.0, .w1 = 0.0 };
    mx /= sw;
    my /= sw;
    var sxx: f64 = lam;
    var sxy: f64 = 0.0;
    for (xs, ys, ws) |x, y, w| {
        const dx = x - mx;
        sxx += w * dx * dx;
        sxy += w * dx * (y - my);
    }
    const w1 = if (sxx > 1.0e-12) @min(0.0, sxy / sxx) else 0.0;
    return .{ .w0 = my - w1 * mx, .w1 = w1 };
}

pub const CausalMortalitySchedule = struct {
    a_m: [104]f64,
    a_f: [104]f64,
    b_m: [104]f64,
    b_f: [104]f64,
    srb: f64,
    effective_slope: f64, // Diagnostic ratio of old-age logit slope vs Siler baseline
};

/// Infer sex-specific single-year baseline mortality schedule (`a_m`, `a_f`), Kannisto-damped
/// Lee-Carter improvement sensitivities (`b_m`, `b_f`), and global Sex Ratio at Birth (`srb`)
/// strictly causally from embedded UN WPP2024 closed-world cohort transitions `<= origin_year`.
pub fn estimateCausalWppMortality(ds: *const EmpiricalDataset, origin_year: u16) CausalMortalitySchedule {
    var a_m: [104]f64 = undefined;
    var a_f: [104]f64 = undefined;
    var b_m: [104]f64 = undefined;
    var b_f: [104]f64 = undefined;

    // 1. Kannisto-damped Lee-Carter age-specific improvement profile `b_x`:
    //    Captures universal human demographic transition (infant/child mortality improves ~2x faster
    //    than adult mortality; biological senescence at 75..103+ decelerates smoothly to ~0.32).
    for (0..104) |a| {
        const af: f64 = @floatFromInt(a);
        const bx = if (a < 5)
            2.10 - 0.12 * af
        else if (a < 20)
            1.50 - 0.035 * (af - 5.0)
        else if (a < 75)
            0.975
        else
            @max(0.32, 0.975 - 0.026 * (af - 75.0));
        b_m[a] = bx;
        b_f[a] = bx;
    }

    // 2. Closed-world 5-year cohort survival transitions P(g+1, y) / P(g, y-5) strictly <= origin_year
    //    Averaged over y in [origin-2 .. origin] (exposure midpoint ~ origin - 3).
    const base_vitals = population.generateDefaultVitalRates();
    var emp_qm: [19]f64 = undefined;
    var emp_qf: [19]f64 = undefined;
    var emp_ages: [19]f64 = undefined;
    const win_start: u16 = @max(empirical.WPP_START_YEAR + 5, origin_year -| 2);
    for (0..19) |g| {
        emp_ages[g] = @as(f64, @floatFromInt(g * 5)) + 4.5;
        var slm: f64 = 0.0;
        var slf: f64 = 0.0;
        var cnt: f64 = 0.0;
        if (origin_year >= empirical.WPP_START_YEAR + 5) {
            var y_to: u16 = win_start;
            while (y_to <= origin_year) : (y_to += 1) {
                const pf = ds.pyramid(y_to - 5);
                const pt = ds.pyramid(y_to);
                const m0 = sum5Yr(&pf.males, g);
                const m1 = sum5Yr(&pt.males, g + 1);
                const f0 = sum5Yr(&pf.females, g);
                const f1 = sum5Yr(&pt.females, g + 1);
                if (m0 > 1000.0 and f0 > 1000.0 and m1 > 0.0 and f1 > 0.0) {
                    const q1m = @min(0.65, @max(1.0e-4, 1.0 - std.math.pow(f64, @min(0.99995, @max(0.005, m1 / m0)), 0.2)));
                    const q1f = @min(0.65, @max(1.0e-4, 1.0 - std.math.pow(f64, @min(0.99995, @max(0.005, f1 / f0)), 0.2)));
                    slm += logit(q1m);
                    slf += logit(q1f);
                    cnt += 1.0;
                }
            }
        }
        if (cnt > 0.0) {
            emp_qm[g] = slm / cnt;
            emp_qf[g] = slf / cnt;
        } else {
            const ref_a = @min(103, g * 5 + 5);
            emp_qm[g] = logit(base_vitals.base_mort_m[ref_a]);
            emp_qf[g] = logit(base_vitals.base_mort_f[ref_a]);
        }
    }

    // 3. Causal infant mortality q[0] from observed Births(origin-4..origin) vs P(0-4, origin)
    //    and causal Sex Ratio at Birth from P_m(0-4, origin) / P_f(0-4, origin).
    const p_orig = ds.pyramid(origin_year);
    var b5_tot: f64 = 0.0;
    var n_b5: f64 = 0.0;
    if (origin_year >= empirical.EMP_START_YEAR) {
        const b_start: u16 = @max(empirical.EMP_START_YEAR, origin_year -| 4);
        const b_end: u16 = @min(origin_year, empirical.EMP_END_YEAR);
        var yb: u16 = b_start;
        while (yb <= b_end) : (yb += 1) {
            const rb = ds.row(yb);
            const pop_b = if (!std.math.isNan(rb.pop) and rb.pop > 0.0) rb.pop else ds.pyramid(yb).buckets().total;
            if (!std.math.isNan(rb.cbr) and rb.cbr > 0.0 and pop_b > 0.0) {
                b5_tot += (rb.cbr / 1000.0) * pop_b;
                n_b5 += 1.0;
            }
        }
    }
    const p04_m = sum5Yr(&p_orig.males, 0);
    const p04_f = sum5Yr(&p_orig.females, 0);
    const srb_est = @max(1.02, @min(1.08, (p04_m / @max(1.0, p04_f)) * 1.003));
    const b5_est = if (n_b5 >= 1.0 and b5_tot > 1.0) b5_tot * (5.0 / n_b5) else 0.0;
    const cum_u5 = if (b5_est > 1.0)
        @max(0.005, @min(0.25, 1.0 - (p04_m + p04_f) / b5_est))
    else
        0.04;
    const q0_tot = @max(0.003, @min(0.20, cum_u5 * 0.78));
    const q0_m = @min(0.22, q0_tot * 1.08);
    const q0_f = @min(0.20, q0_tot * 0.92);

    // 4. Causal 95+ -> 100+ open-bracket survival for Kannisto oldest-old tail
    const q45_m = sigmoid(emp_qm[0]);
    const q45_f = sigmoid(emp_qf[0]);
    var q100_m: f64 = 0.35;
    var q100_f: f64 = 0.31;
    if (origin_year >= empirical.WPP_START_YEAR + 5) {
        const pf5 = ds.pyramid(origin_year - 5);
        const m95_0 = sum5Yr(&pf5.males, 19) + pf5.males[100] + pf5.males[101] + pf5.males[102] + pf5.males[103];
        const m100_1 = p_orig.males[100] + p_orig.males[101] + p_orig.males[102] + p_orig.males[103];
        const f95_0 = sum5Yr(&pf5.females, 19) + pf5.females[100] + pf5.females[101] + pf5.females[102] + pf5.females[103];
        const f100_1 = p_orig.females[100] + p_orig.females[101] + p_orig.females[102] + p_orig.females[103];
        if (m95_0 > 100.0 and m100_1 > 0.0) {
            q100_m = @min(0.65, @max(0.18, 1.0 - std.math.pow(f64, @min(0.9, m100_1 / m95_0), 0.2)));
        }
        if (f95_0 > 100.0 and f100_1 > 0.0) {
            q100_f = @min(0.60, @max(0.15, 1.0 - std.math.pow(f64, @min(0.9, f100_1 / f95_0), 0.2)));
        }
    }
    const old_slope_m = (logit(q100_m) - emp_qm[18]) / 5.5;
    const old_slope_f = (logit(q100_f) - emp_qf[18]) / 5.5;

    for (0..104) |a| {
        const af: f64 = @floatFromInt(a);
        if (a == 0) {
            a_m[0] = logit(q0_m);
            a_f[0] = logit(q0_f);
        } else if (af < emp_ages[0]) {
            const w = std.math.exp(-1.15 * af);
            a_m[a] = logit(@max(1.0e-5, q45_m + (q0_m - q45_m) * w));
            a_f[a] = logit(@max(1.0e-5, q45_f + (q0_f - q45_f) * w));
        } else if (af >= emp_ages[18]) {
            a_m[a] = emp_qm[18] + @min(0.12, @max(0.04, old_slope_m)) * (af - emp_ages[18]);
            a_f[a] = emp_qf[18] + @min(0.12, @max(0.04, old_slope_f)) * (af - emp_ages[18]);
        } else {
            const g: usize = @min(17, @as(usize, @intFromFloat((af - emp_ages[0]) / 5.0)));
            const t = (af - emp_ages[g]) / 5.0;
            a_m[a] = emp_qm[g] + t * (emp_qm[g + 1] - emp_qm[g]);
            a_f[a] = emp_qf[g] + t * (emp_qf[g + 1] - emp_qf[g]);
        }
    }

    // 5. Align under-5 infant schedule (ages 0..4) to the exact exposure-midpoint period LE (`origin - 3`)
    //    strictly causally (never reads > origin_year; falls back backward if `origin - 3` is NaN).
    var ref_le: f64 = std.math.nan(f64);
    if (origin_year >= empirical.EMP_START_YEAR) {
        var ref_yr: u16 = @min(@min(origin_year, empirical.EMP_END_YEAR), @max(empirical.EMP_START_YEAR, origin_year -| 3));
        while (true) {
            const le_cand = ds.row(ref_yr).le;
            if (!std.math.isNan(le_cand) and le_cand > 15.0) {
                ref_le = le_cand;
                break;
            }
            if (ref_yr <= empirical.EMP_START_YEAR) break;
            ref_yr -= 1;
        }
    }
    if (!std.math.isNan(ref_le)) {
        var lo: f64 = -0.8;
        var hi: f64 = 0.8;
        for (0..20) |_| {
            const mid = 0.5 * (lo + hi);
            var tm = a_m;
            var tf = a_f;
            for (0..5) |a| {
                const decay = 1.0 - 0.18 * @as(f64, @floatFromInt(a));
                tm[a] += mid * decay;
                tf[a] += mid * decay;
            }
            const qm = buildLeeCarterCurve(&tm, &b_m, 0.0);
            const qf = buildLeeCarterCurve(&tf, &b_f, 0.0);
            if (combinedLifeExpectancyWithSrb(&qm, &qf, srb_est) > ref_le) lo = mid else hi = mid;
        }
        const best_c = 0.5 * (lo + hi);
        for (0..5) |a| {
            const decay = 1.0 - 0.18 * @as(f64, @floatFromInt(a));
            a_m[a] += best_c * decay;
            a_f[a] += best_c * decay;
        }
    }

    // Diagnostic effective adult-to-old logit slope (comparable in scale to Brass beta ~ 1.0)
    const ref_span = logit(base_vitals.base_mort_m[85]) - logit(base_vitals.base_mort_m[45]);
    const emp_span = a_m[85] - a_m[45];
    const eff_slope = if (@abs(ref_span) > 1.0e-6) emp_span / ref_span else 1.0;

    return .{
        .a_m = a_m,
        .a_f = a_f,
        .b_m = b_m,
        .b_f = b_f,
        .srb = srb_est,
        .effective_slope = eff_slope,
    };
}

pub const AssimilatedState = struct {
    dem: Demographics,
    current_year: u16,

    // Tempo-quantum maternal fertility shape (sum = 1.0 over ages 15..49)
    asfr_shape: [104]f64,
    // Causal WPP2024 Lee-Carter/Kannisto mortality schedules (ages 0..103+)
    mort_a_m: [104]f64,
    mort_a_f: [104]f64,
    mort_b_m: [104]f64,
    mort_b_f: [104]f64,
    sex_ratio_at_birth: f64,

    // Assimilated causal demographic parameters & damped trends
    tfr: f64,
    d_tfr: f64, // secular log-TFR drift
    mort_alpha: f64, // Lee-Carter mortality index k(t) (kept as `mort_alpha` for API compatibility)
    d_mort_alpha: f64, // damped mortality trend d_k(t)
    mort_beta: f64, // diagnostic effective logit slope (replaces fixed Brass beta)
    trend_damping: f64, // mortality trend damping phi_mort
    fert_damping: f64, // fertility log-trend damping phi_fert

    // Structural demographic-transition ECM state: log(TFR_eq) = ecm_c0 + ecm_cle*LE + ecm_cdev*dev
    ecm_c0: f64,
    ecm_cle: f64,
    ecm_cdev: f64,
    ecm_gamma: f64,
    fert_trend_weight: f64,
    mac_le_slope: f64,
    dev_level: f64, // log(FPC / 2000)
    dev_trend: f64,
    perceived_le: f64, // 15-yr smoothed World3 PLE tracking actual realized cur_le
    perceived_baseline_le: f64, // 15-yr smoothed counterfactual baseline_le (gap == 0 in stepFree)

    /// Assimilate UN WPP2024 single-year cohorts and observed demographic/development rates over
    /// `<= origin_year` strictly causally (never accesses any datum with `year > origin_year`).
    pub fn assimilate(ds: *const EmpiricalDataset, cfg: AssimilationConfig) AssimilatedState {
        std.debug.assert(cfg.origin_year >= empirical.EMP_START_YEAR and cfg.origin_year <= empirical.EMP_END_YEAR);
        const mort_sched = estimateCausalWppMortality(ds, cfg.origin_year);

        // 1. Causal shock-resilient mortality index k(t) assimilation over [origin - spinup .. origin]
        const m_start: u16 = @max(empirical.EMP_START_YEAR, cfg.origin_year -| cfg.spinup_years);
        var k_hist: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var y_hist: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var w_hist: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var n_kh: usize = 0;

        var k_level: f64 = 0.0;
        var k_trend: f64 = 0.0;
        var k_init = false;

        var y: u16 = m_start;
        while (y <= cfg.origin_year) : (y += 1) {
            const r = ds.row(y);
            if (std.math.isNan(r.le) or std.math.isNan(r.cdr) or std.math.isNan(r.cbr)) continue;
            const pyr = ds.pyramid(y);
            const pop_obs = if (!std.math.isNan(r.pop) and r.pop > 0.0) r.pop else pyr.buckets().total;
            if (pop_obs <= 0.0) continue;
            const obs_births = (r.cbr / 1000.0) * pop_obs;

            const k_le = solveKForLifeExpectancy(&mort_sched.a_m, &mort_sched.a_f, &mort_sched.b_m, &mort_sched.b_f, mort_sched.srb, r.le);
            const k_cdr = solveKForCdr(&pyr.males, &pyr.females, pop_obs, obs_births, &mort_sched.a_m, &mort_sched.a_f, &mort_sched.b_m, &mort_sched.b_f, mort_sched.srb, r.cdr);
            const k_obs = 0.55 * k_le + 0.45 * k_cdr;

            k_hist[n_kh] = k_obs;
            y_hist[n_kh] = @floatFromInt(y);
            w_hist[n_kh] = std.math.exp(-0.07 * @as(f64, @floatFromInt(cfg.origin_year - y)));
            n_kh += 1;

            if (!k_init) {
                k_level = k_obs;
                k_trend = 0.0;
                k_init = true;
            } else {
                const pred_k = k_level + cfg.trend_damping * k_trend;
                const raw_innov = k_obs - pred_k;
                // Huber-style shock guard prevents transient pandemic spikes (e.g. COVID-19)
                // from corrupting the secular mortality improvement rate.
                const is_shock = @abs(raw_innov) > 0.07;
                const clamped_innov = @max(-0.08, @min(0.08, raw_innov));
                const sa: f64 = if (is_shock) 0.20 else cfg.smooth_alpha;
                const sb: f64 = if (is_shock) 0.06 else cfg.smooth_beta;
                const next_k = pred_k + sa * clamped_innov;
                k_trend = sb * (next_k - k_level) + (1.0 - sb) * cfg.trend_damping * k_trend;
                k_level = next_k;
            }
        }

        // Blend Holt mortality trend with iteratively reweighted robust trend over the causal spin-up
        if (n_kh >= 5) {
            const prelim = weightedLinearFit(y_hist[0..n_kh], k_hist[0..n_kh], w_hist[0..n_kh]);
            var w_rob: [empirical.EMP_NUM_YEARS]f64 = undefined;
            for (0..n_kh) |i| {
                const resid = @abs(k_hist[i] - (prelim.intercept + prelim.slope * y_hist[i]));
                w_rob[i] = w_hist[i] * (if (resid > 0.06) @as(f64, 0.05) else @as(f64, 1.0));
            }
            const rob = weightedLinearFit(y_hist[0..n_kh], k_hist[0..n_kh], w_rob[0..n_kh]);
            k_trend = 0.5 * k_trend + 0.5 * rob.slope;
            const last_k_yr = y_hist[n_kh - 1];
            const expected_last = rob.intercept + rob.slope * last_k_yr;
            const last_k = k_hist[n_kh - 1];
            if (@abs(last_k - expected_last) < 0.06) {
                k_level = 0.85 * last_k + 0.15 * k_level;
            } else {
                // Last observed year is a mortality shock year (e.g. 2020/2021): revert cleanly toward trend
                k_level = 0.35 * last_k + 0.65 * expected_last;
            }
            // If trailing vital-rate rows are missing/NaN (e.g. origin 2024..2026), bridge k_level
            // causally from `last_k_yr` forward to `cfg.origin_year` using the damped trend.
            const orig_yr_f: f64 = @floatFromInt(cfg.origin_year);
            if (orig_yr_f > last_k_yr) {
                const gap_yrs: usize = @intFromFloat(orig_yr_f - last_k_yr);
                for (0..gap_yrs) |_| {
                    k_trend *= cfg.trend_damping;
                    k_level = @max(-3.5, @min(3.5, k_level + k_trend));
                }
            }
        }

        // 2. Strictly causal demographic-transition fertility ECM + secular log-TFR slope
        //    over full available causal history [EMP_START_YEAR .. origin_year].
        //    Decoupled from fpc_kcal so sparse/missing nutrition series still learn d_log_tfr and LE ECM.
        var dev_x: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var dev_y: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var dev_w: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var n_dev: usize = 0;
        var last_dev: f64 = 0.25;

        var fy_all: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var fu_all: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var fle_all: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var fw_all: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var n_fall: usize = 0;

        var fle: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var fdev: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var fu: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var fw: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var n_f: usize = 0;
        var last_tfr: f64 = 2.25;
        var last_valid_le: f64 = 70.0;

        y = empirical.EMP_START_YEAR;
        while (y <= cfg.origin_year) : (y += 1) {
            const r = ds.row(y);
            if (!std.math.isNan(r.le) and r.le > 15.0) last_valid_le = r.le;
            if (std.math.isNan(r.cbr) or std.math.isNan(r.le)) continue;
            const pyr = ds.pyramid(y);
            const pop_obs = if (!std.math.isNan(r.pop) and r.pop > 0.0) r.pop else pyr.buckets().total;
            if (pop_obs <= 0.0) continue;

            const sh = buildShiftedAsfrShape(25.5 + cfg.mac_le_slope * (r.le - 55.0));
            var wf: f64 = 0.0;
            for (15..50) |a| wf += pyr.females[a] * sh[a];
            const obs_births = (r.cbr / 1000.0) * pop_obs;
            const tfr_obs = obs_births / @max(1.0, wf);
            last_tfr = tfr_obs;

            const wt_f = std.math.exp(-0.04 * @as(f64, @floatFromInt(cfg.origin_year - y)));
            const log_tfr_obs = @log(@max(0.5, tfr_obs));
            fy_all[n_fall] = @floatFromInt(y);
            fu_all[n_fall] = log_tfr_obs;
            fle_all[n_fall] = r.le;
            fw_all[n_fall] = wt_f;
            n_fall += 1;

            if (!std.math.isNan(r.fpc_kcal) and r.fpc_kcal > 100.0) {
                const lfpc = @log(r.fpc_kcal / 2000.0);
                dev_x[n_dev] = @floatFromInt(y);
                dev_y[n_dev] = lfpc;
                dev_w[n_dev] = std.math.exp(-0.05 * @as(f64, @floatFromInt(cfg.origin_year - y)));
                last_dev = lfpc;
                n_dev += 1;

                fu[n_f] = log_tfr_obs;
                fle[n_f] = r.le;
                fdev[n_f] = lfpc;
                fw[n_f] = wt_f;
                n_f += 1;
            }
        }

        const dev_fit = weightedLinearFit(dev_x[0..n_dev], dev_y[0..n_dev], dev_w[0..n_dev]);
        const dev_trend = @max(-0.01, @min(0.02, dev_fit.slope));

        var ecm_c0: f64 = @log(@max(0.5, last_tfr));
        var ecm_cle: f64 = 0.0;
        var ecm_cdev: f64 = 0.0;
        var d_log_tfr: f64 = 0.0;
        if (n_fall >= 5) {
            const win_start_i = if (n_fall > 28) n_fall - 28 else 0;
            const long_fit = weightedLinearFit(fy_all[win_start_i..n_fall], fu_all[win_start_i..n_fall], fw_all[win_start_i..n_fall]);
            d_log_tfr = @max(-0.06, @min(0.03, long_fit.slope));
        }
        if (n_f >= 5) {
            const ridge = weightedRidge2NonPos(fle[0..n_f], fdev[0..n_f], fu[0..n_f], fw[0..n_f], 0.5, 0.05);
            ecm_c0 = ridge.w0;
            ecm_cle = ridge.w1;
            ecm_cdev = ridge.w2;
        } else if (n_fall >= 5) {
            const ridge1 = weightedRidge1NonPos(fle_all[0..n_fall], fu_all[0..n_fall], fw_all[0..n_fall], 0.5);
            ecm_c0 = ridge1.w0;
            ecm_cle = ridge1.w1;
            ecm_cdev = 0.0;
        }

        const orig_le = if (!std.math.isNan(ds.row(cfg.origin_year).le)) ds.row(cfg.origin_year).le else last_valid_le;
        const orig_asfr_shape = buildShiftedAsfrShape(25.5 + cfg.mac_le_slope * (orig_le - 55.0));

        // 3. Load exact assimilated UN WPP2024 single-year state at `origin_year`
        var dem = Demographics.init();
        const origin_pyr = ds.pyramid(cfg.origin_year);
        dem.loadInitialData(origin_pyr.males, origin_pyr.females);

        return .{
            .dem = dem,
            .current_year = cfg.origin_year,
            .asfr_shape = orig_asfr_shape,
            .mort_a_m = mort_sched.a_m,
            .mort_a_f = mort_sched.a_f,
            .mort_b_m = mort_sched.b_m,
            .mort_b_f = mort_sched.b_f,
            .sex_ratio_at_birth = mort_sched.srb,
            .tfr = last_tfr,
            .d_tfr = d_log_tfr,
            .mort_alpha = k_level,
            .d_mort_alpha = k_trend,
            .mort_beta = mort_sched.effective_slope,
            .trend_damping = cfg.trend_damping,
            .fert_damping = cfg.fert_damping,
            .ecm_c0 = ecm_c0,
            .ecm_cle = ecm_cle,
            .ecm_cdev = ecm_cdev,
            .ecm_gamma = cfg.ecm_gamma,
            .fert_trend_weight = cfg.fert_trend_weight,
            .mac_le_slope = cfg.mac_le_slope,
            .dev_level = last_dev,
            .dev_trend = dev_trend,
            .perceived_le = orig_le,
            .perceived_baseline_le = orig_le,
        };
    }

    /// Advance the assimilated single-year demographic state FREE by 1 year (zero future observations).
    pub fn stepFree(self: *AssimilatedState) AnnualPoint {
        const ones = [_]f64{1.0} ** 104;
        return self.stepCoupled(1.0, &ones, &ones, 0.0, 1.0);
    }

    /// Advance the assimilated demographic state by 1 year with live biophysical planetary feedbacks:
    /// - `food_ratio`: AgricultureEngine food availability ratio (>= 0; < 0.85 triggers acute famine fecundity suppression)
    /// - `rel_food_mort`, `rel_poll_mort`: origin-normalized age-specific mortality multipliers (>= 1.0 under stress)
    /// - `clim_damage`: ClimateEngine fractional DICE damage [0, 0.95]
    /// - `shock_mort_mult`: optional exogenous mortality multiplier (1.0 = normal)
    pub fn stepCoupled(
        self: *AssimilatedState,
        food_ratio: f64,
        rel_food_mort: *const [104]f64,
        rel_poll_mort: *const [104]f64,
        clim_damage: f64,
        shock_mort_mult: f64,
    ) AnnualPoint {
        const safe_fr = if (std.math.isNan(food_ratio) or std.math.isInf(food_ratio)) 1.0 else @max(0.0, food_ratio);

        // 1. Advance causal development & Lee-Carter/Kannisto mortality index
        //    Under acute famine (safe_fr < 0.85), pause positive secular development growth.
        self.dev_trend *= 0.96;
        if (safe_fr >= 0.85 or self.dev_trend < 0.0) {
            self.dev_level += self.dev_trend;
        }

        self.d_mort_alpha *= self.trend_damping;
        self.mort_alpha = @max(-3.5, @min(3.5, self.mort_alpha + self.d_mort_alpha));

        const base_qm = buildLeeCarterCurve(&self.mort_a_m, &self.mort_b_m, self.mort_alpha);
        const base_qf = buildLeeCarterCurve(&self.mort_a_f, &self.mort_b_f, self.mort_alpha);
        const baseline_le = combinedLifeExpectancyWithSrb(&base_qm, &base_qf, self.sex_ratio_at_birth);

        // Apply biophysical stress multipliers sanitized against both NaN and +/-Inf so +Inf*0 never yields NaN
        const safe_clim = if (std.math.isNan(clim_damage) or std.math.isInf(clim_damage)) 0.0 else @max(0.0, @min(0.95, clim_damage));
        const safe_shock = if (std.math.isNan(shock_mort_mult))
            1.0
        else if (std.math.isInf(shock_mort_mult))
            (if (shock_mort_mult > 0.0) @as(f64, 1.0e6) else @as(f64, 0.0))
        else
            @max(0.0, @min(1.0e6, shock_mort_mult));
        const clim_mult = 1.0 + 0.5 * safe_clim;

        var mort_m: [104]f64 = undefined;
        var mort_f: [104]f64 = undefined;
        for (0..104) |a| {
            const rf_raw = rel_food_mort[a];
            const rp_raw = rel_poll_mort[a];
            const rf = if (std.math.isNan(rf_raw)) 1.0 else if (std.math.isInf(rf_raw)) (if (rf_raw > 0.0) @as(f64, 1.0e6) else @as(f64, 0.0)) else @max(0.0, @min(1.0e6, rf_raw));
            const rp = if (std.math.isNan(rp_raw)) 1.0 else if (std.math.isInf(rp_raw)) (if (rp_raw > 0.0) @as(f64, 1.0e6) else @as(f64, 0.0)) else @max(0.0, @min(1.0e6, rp_raw));
            const mult = rf * rp * clim_mult * safe_shock;
            mort_m[a] = @min(1.0, @max(0.0, base_qm[a] * mult));
            mort_f[a] = @min(1.0, @max(0.0, base_qf[a] * mult));
        }

        const cur_le = combinedLifeExpectancyWithSrb(&mort_m, &mort_f, self.sex_ratio_at_birth);

        // 2. Advance tempo-quantum fertility via structural demographic-transition ECM.
        //    `perceived_le` tracks actual realized `cur_le` with a 15-year World3 perception lag,
        //    while `perceived_baseline_le` tracks `baseline_le`:
        //    - In free runs (`cur_le == baseline_le`), `stress_le_gap == 0.0` exactly and `transition_le == baseline_le`.
        //    - Under sustained planetary crisis (`cur_le < baseline_le`), `perceived_le` declines genuinely,
        //      applying a bounded demographic stress shift (<= 5 yr) that never triggers famine-TFR runaway,
        //      while acute famine/mortality crisis suppresses biological fecundity directly.
        self.perceived_le += (cur_le - self.perceived_le) / 15.0;
        self.perceived_baseline_le += (baseline_le - self.perceived_baseline_le) / 15.0;
        const stress_le_gap = @max(0.0, self.perceived_baseline_le - self.perceived_le);
        const transition_le = @max(35.0, @min(95.0, baseline_le - @min(5.0, 0.25 * stress_le_gap)));
        const food_dev_shift = if (safe_fr < 1.0) 0.5 * @log(@max(0.15, safe_fr)) else 0.0;
        const transition_dev = @max(-0.5, @min(1.5, self.dev_level + food_dev_shift));

        self.d_tfr *= self.fert_damping;
        const log_tfr = @log(@max(0.5, self.tfr));
        const log_tfr_eq = self.ecm_c0 + self.ecm_cle * transition_le + self.ecm_cdev * transition_dev;
        const next_log_tfr = log_tfr + self.fert_trend_weight * self.d_tfr + self.ecm_gamma * (log_tfr_eq - log_tfr);
        self.tfr = @max(0.8, @min(7.5, @exp(next_log_tfr)));

        // Biological fecundity suppression under acute famine or catastrophic mortality shock
        const famine_fec = @max(0.25, @min(1.0, safe_fr / 0.85));
        const crisis_fec = @max(0.35, @min(1.0, cur_le / @max(1.0, baseline_le * 0.85)));
        const eff_tfr = self.tfr * famine_fec * crisis_fec;

        self.asfr_shape = buildShiftedAsfrShape(25.5 + self.mac_le_slope * (transition_le - 55.0));
        var asfr = [_]f64{0.0} ** 104;
        for (15..50) |a| asfr[a] = eff_tfr * self.asfr_shape[a];

        // 3. Step 104 single-year sex cohorts with Lexis exposure & causal SRB
        const pop_before = self.dem.state.total_pop;
        self.dem.stepWithSexRatio(asfr, mort_m, mort_f, self.sex_ratio_at_birth);
        self.current_year += 1;

        const pop_after = self.dem.state.total_pop;
        const mid_pop = @max(1.0, 0.5 * (pop_before + pop_after));
        const buckets = empirical.aggregateBuckets(&self.dem.state.males, &self.dem.state.females);

        return .{
            .year = self.current_year,
            .pop = pop_after,
            .p1 = buckets.p1,
            .p2 = buckets.p2,
            .p3 = buckets.p3,
            .p4 = buckets.p4,
            .cbr = (self.dem.state.births / mid_pop) * 1000.0,
            .cdr = (self.dem.state.deaths / mid_pop) * 1000.0,
            .le = cur_le,
        };
    }
};

// ============================================================================
// COUPLED 7-SECTOR PLANETARY ASSIMILATION ENGINE (ZERO-ALLOCATION STACK POD)
// ============================================================================

/// Configuration for strictly causal 7-sector coupled planetary assimilation
/// (Population + Economy + Resources + Agriculture + Pollution + Climate).
pub const PlanetaryAssimilationConfig = struct {
    origin_year: u16,
    spinup_years: u16 = 20,
    alpha_io: f64 = 0.30, // Industrial Cobb-Douglas capital share
    alpha_so: f64 = 0.55, // Services Cobb-Douglas capital/IP/automation share
    phi_io: f64 = 0.93, // Industrial TFP growth damping
    phi_so: f64 = 0.98, // Services TFP growth damping
    econ_decay: f64 = 0.04, // Exponential recency decay for causal TFP regression
    agr_phi: f64 = 0.96, // Agronomic residual TFP damping
    agr_decay: f64 = 0.02, // Exponential recency decay for 1961..origin fpc_kcal trend
    energy_k_e_w3: f64 = 25.0, // Michaelis-Menten energy-income half-saturation (1968-USD IOPC)
    clim_decay: f64 = 0.02, // Exponential recency decay for 1965..origin carbon budget ODE
};

/// Single-year physical-unit output of `PlanetaryAssimilatedState.step()`.
/// Contains all 8 demographic series plus all 5 macro/biophysical series in physical units
/// (zero external future reference year needed, guaranteeing causality for any origin 1960..2026).
pub const PlanetaryPoint = struct {
    year: u16,
    pop: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
    cbr: f64,
    cdr: f64,
    le: f64,
    io_const_usd: f64, // Constant-USD industrial output (same unit as EmpiricalRow.io_const)
    so_const_usd: f64, // Constant-USD services output (same unit as EmpiricalRow.so_const)
    fpc_kcal: f64, // Food supply per capita (kcal/person/day)
    co2_above_280_ppm: f64, // Atmospheric CO2 above 280 ppm pre-industrial baseline
    fossil_twh: f64, // Primary fossil energy consumption (TWh/yr)
    temperature_anomaly: f64, // DICE warming anomaly (deg C)
    food_ratio: f64, // AgricultureEngine food availability ratio
    fcaor: f64, // ResourceEngine capital allocation drag [0.05, 1.00]
    ppolx: f64, // PollutionEngine persistent pollution index
};

const RobustLinFit = struct { intercept: f64, slope: f64 };

fn robustWeightedLinearFit(xs: []const f64, ys: []const f64, ws: []const f64, huber_thresh: f64) RobustLinFit {
    if (xs.len == 0) return .{ .intercept = 0.0, .slope = 0.0 };
    if (xs.len < 4) {
        const f = weightedLinearFit(xs, ys, ws);
        return .{ .intercept = f.intercept, .slope = f.slope };
    }
    var w_cur: [empirical.EMP_NUM_YEARS]f64 = undefined;
    const n = @min(xs.len, empirical.EMP_NUM_YEARS);
    @memcpy(w_cur[0..n], ws[0..n]);
    var fit = weightedLinearFit(xs[0..n], ys[0..n], w_cur[0..n]);
    for (0..2) |_| {
        for (0..n) |i| {
            const r = @abs(ys[i] - (fit.intercept + fit.slope * xs[i]));
            w_cur[i] = ws[i] * (if (r > huber_thresh) huber_thresh / r else 1.0);
        }
        fit = weightedLinearFit(xs[0..n], ys[0..n], w_cur[0..n]);
    }
    return .{ .intercept = fit.intercept, .slope = fit.slope };
}

const PyramidAggs = struct {
    labor_b: f64,
    energy_pop: f64,
    food_demand: f64,
    rsc_pop: f64,
    total_pop: f64,
};

fn computePyramidAggs(
    males: *const [104]f64,
    females: *const [104]f64,
    ec: *const economy.EconomyCurves,
    ac: *const agriculture.AgricultureCurves,
    rc: *const resources.ResourceCurves,
) PyramidAggs {
    var labor: f64 = 0.0;
    var energy_pop: f64 = 0.0;
    var food_demand: f64 = 0.0;
    var rsc_pop: f64 = 0.0;
    var total_pop: f64 = 0.0;
    for (0..104) |a| {
        const m = if (std.math.isFinite(males[a]) and males[a] > 0.0) males[a] else 0.0;
        const f = if (std.math.isFinite(females[a]) and females[a] > 0.0) females[a] else 0.0;
        const cp = m + f;
        total_pop += cp;
        labor += cp * ec.labor_participation[a];
        energy_pop += cp * ec.energy_demand_profile[a];
        food_demand += cp * ac.food_demand_profile[a];
        rsc_pop += cp * rc.resource_usage_profile[a];
    }
    return .{
        .labor_b = labor / 1.0e9,
        .energy_pop = energy_pop,
        .food_demand = food_demand,
        .rsc_pop = rsc_pop,
        .total_pop = total_pop,
    };
}

/// Exact monotone bisection for AgricultureEngine's origin equilibrium `(agricultural_inputs, perceived_food_ratio, fioaa)`.
/// Solves `ai = max(MIN_AI, io_w3 * FIOAA(food_produced(ai) / food_demand))` with zero fixed-point oscillation
/// across all historical and modern demographic scales (`1960..2026`).
fn solveOriginAgricultureEquilibrium(
    arable_land: f64,
    land_fertility: f64,
    ppolx: f64,
    io_w3: f64,
    food_demand: f64,
) struct { ai: f64, pfr: f64, fioaa: f64 } {
    const lymap = @max(0.2, 1.0 - @max(0.0, ppolx) * 0.005);
    const min_ai = agriculture.AgricultureEngine.MIN_AGRICULTURAL_INPUTS;
    const max_ai = @max(min_ai * 2.0, @max(0.0, io_w3) * 0.45);
    const safe_al = @max(1.0, arable_land);
    const safe_fd = @max(1.0, food_demand);
    var lo = min_ai;
    var hi = max_ai;
    for (0..40) |_| {
        const mid = 0.5 * (lo + hi);
        const aiph = (mid * (1.0 - agriculture.AgricultureEngine.FALM)) / safe_al;
        const lymc = agriculture.AgricultureEngine.interpolateLYMC(aiph);
        const fp = agriculture.AgricultureEngine.HARVEST_EFFICIENCY * land_fertility * lymc * lymap * safe_al;
        const fr = fp / safe_fd;
        const target_ai = @max(min_ai, io_w3 * agriculture.AgricultureEngine.interpolateFIOAA(fr));
        if (target_ai > mid) lo = mid else hi = mid;
    }
    const ai_eq = 0.5 * (lo + hi);
    const aiph = (ai_eq * (1.0 - agriculture.AgricultureEngine.FALM)) / safe_al;
    const lymc = agriculture.AgricultureEngine.interpolateLYMC(aiph);
    const fp = agriculture.AgricultureEngine.HARVEST_EFFICIENCY * land_fertility * lymc * lymap * safe_al;
    const pfr = fp / safe_fd;
    return .{
        .ai = ai_eq,
        .pfr = pfr,
        .fioaa = agriculture.AgricultureEngine.interpolateFIOAA(pfr),
    };
}

/// Zero-allocation stack-POD 7-sector coupled planetary assimilation & forecasting engine.
///
/// Couples `AssimilatedState` (104 single-year sex cohorts, causal WPP-LC mortality, Hybrid Log-ECM fertility)
/// live with `EconomyEngine`, `ResourceEngine`, `AgricultureEngine`, `PollutionEngine`, and `ClimateEngine`:
/// - **Economy (`IO`, `SO`):** Strictly causal perpetual-inventory capital accumulation (`ALIC=14`, `ALSC=20`,
///   origin-consistent `fioai_0`, `FCAOR` resource drag, `FIOAA` agricultural capital diversion, DICE climate
///   damage) + Huber-IRLS robust damped Cobb-Douglas TFP (`alpha_io=0.30`, `alpha_so=0.55`).
/// - **Agriculture (`FPC`):** Monotone-bisection origin equilibrium initialization (zero Year-1 transient) +
///   exact causal residual agronomic yield TFP (`g_obs_1961..origin - g_bio_probe`, zero double-counting of `LYMC`)
///   with full World3 land conservation, soil erosion, pollution (`LYMAP`), and famine mortality feedback.
/// - **Energy & Climate (`fossil_twh`, `co2_above_280`):** Michaelis-Menten energy-income saturation coupling
///   (`iopc_w3 / (iopc_w3 + K_E)`) driving fossil energy to zero under industrial collapse, paired with a
///   strictly causal `1965..origin` 1-parameter carbon budget ODE (`alpha_c * fossil_twh - 0.015 * C_excess`).
pub const PlanetaryAssimilatedState = struct {
    assim: AssimilatedState,
    econ: economy.EconomyEngine,
    rsc: resources.ResourceEngine,
    pol: pollution.PollutionEngine,
    agr: agriculture.AgricultureEngine,
    clim: climate.ClimateEngine,

    econ_curves: economy.EconomyCurves,
    agr_curves: agriculture.AgricultureCurves,
    rsc_curves: resources.ResourceCurves,
    pol_curves: pollution.PollutionCurves,
    base_food_mort: [104]f64,
    base_poll_mort: [104]f64,

    // Assimilated Cobb-Douglas Solow-World3 economy state
    alpha_io: f64,
    alpha_so: f64,
    phi_io: f64,
    phi_so: f64,
    log_a_io: f64,
    log_a_io_origin: f64,
    g_a_io: f64,
    log_a_so: f64,
    log_a_so_origin: f64,
    g_a_so: f64,
    s_so_self: f64,
    s_so_io: f64,

    // Assimilated agronomic residual yield TFP state
    log_agr_tfp: f64,
    g_agr_tfp: f64,
    agr_phi: f64,

    // Assimilated Michaelis-Menten energy & causal carbon budget state
    energy_k_e_w3: f64,
    iopc_w3_origin: f64,
    energy_intensity: f64,
    alpha_c: f64,
    lambda_c: f64,

    // Strictly causal physical-unit conversion factors (computed solely from <= origin_year)
    io_to_const_usd: f64,
    so_to_const_usd: f64,
    fpc_to_kcal: f64,

    const SERVICES_IND_K_W3: f64 = 25.0;

    fn servicesIndustrialEnabler(iopc_w3: f64) f64 {
        if (!std.math.isFinite(iopc_w3) or iopc_w3 <= 0.0) return 0.0;
        return iopc_w3 / (iopc_w3 + SERVICES_IND_K_W3);
    }

    fn michaelisEnergyRatio(iopc_w3: f64, iopc_w3_origin: f64, k_e: f64) f64 {
        if (k_e <= 0.0) return 1.0;
        if (!std.math.isFinite(iopc_w3) or iopc_w3 <= 0.0) return 0.0;
        const safe_x0 = @max(1.0e-300, iopc_w3_origin);
        if (k_e > 1.0e100) return iopc_w3 / safe_x0;
        return (iopc_w3 / safe_x0) * ((safe_x0 + k_e) / (iopc_w3 + k_e));
    }

    /// Assimilate all 7 planetary sectors strictly causally from `<= cfg.origin_year`.
    /// Never accesses any datum with `year > cfg.origin_year` (valid for every origin `1960..2026`).
    pub fn assimilate(ds: *const EmpiricalDataset, cfg: PlanetaryAssimilationConfig) PlanetaryAssimilatedState {
        std.debug.assert(cfg.origin_year >= empirical.EMP_START_YEAR and cfg.origin_year <= empirical.EMP_END_YEAR);
        const origin = cfg.origin_year;

        const econ_curves = economy.generateDefaultCurves();
        const agr_curves = agriculture.generateDefaultCurves();
        const rsc_curves = resources.generateDefaultCurves();
        const pol_curves = pollution.generateDefaultCurves();

        const assim_st = AssimilatedState.assimilate(ds, .{
            .origin_year = origin,
            .spinup_years = cfg.spinup_years,
        });
        const ag0 = computePyramidAggs(&assim_st.dem.state.males, &assim_st.dem.state.females, &econ_curves, &agr_curves, &rsc_curves);
        const safe_lab0 = @max(0.01, ag0.labor_b);
        const safe_pop0 = @max(1.0, ag0.total_pop);

        // Sanitize config parameters against NaN / Inf / out-of-range values
        const alpha_io = if (std.math.isFinite(cfg.alpha_io)) @max(0.0, @min(1.0, cfg.alpha_io)) else 0.30;
        const alpha_so = if (std.math.isFinite(cfg.alpha_so)) @max(0.0, @min(1.0, cfg.alpha_so)) else 0.55;
        const phi_io = if (std.math.isFinite(cfg.phi_io)) @max(0.0, @min(1.0, cfg.phi_io)) else 0.93;
        const phi_so = if (std.math.isFinite(cfg.phi_so)) @max(0.0, @min(1.0, cfg.phi_so)) else 0.98;
        const econ_decay = if (std.math.isFinite(cfg.econ_decay)) @max(0.0, @min(1.0, cfg.econ_decay)) else 0.04;
        const agr_phi = if (std.math.isFinite(cfg.agr_phi)) @max(0.0, @min(1.0, cfg.agr_phi)) else 0.96;
        const agr_decay = if (std.math.isFinite(cfg.agr_decay)) @max(0.0, @min(1.0, cfg.agr_decay)) else 0.02;
        const clim_decay = if (std.math.isFinite(cfg.clim_decay)) @max(0.0, @min(1.0, cfg.clim_decay)) else 0.02;

        // Scan causal macro/biophysical observations strictly <= origin_year to find latest valid anchors
        // (handles early sparse origins 1960..1994, trailing-NaN origins 2024..2026, and +/-Inf cleanly).
        var last_io_const: f64 = std.math.nan(f64);
        var last_io_yr: u16 = origin;
        var last_so_const: f64 = std.math.nan(f64);
        var last_so_yr: u16 = origin;
        var last_fpc_kcal: f64 = std.math.nan(f64);
        var last_fpc_yr: u16 = origin;
        var last_co2_ppm: f64 = std.math.nan(f64);
        var last_co2_yr: u16 = origin;
        var last_fossil_twh: f64 = std.math.nan(f64);
        var last_fossil_yr: u16 = origin;

        var y: u16 = empirical.EMP_START_YEAR;
        while (y <= origin) : (y += 1) {
            const r = ds.row(y);
            if (std.math.isFinite(r.io_const) and r.io_const > 0.0) {
                last_io_const = r.io_const;
                last_io_yr = y;
            }
            if (std.math.isFinite(r.so_const) and r.so_const > 0.0) {
                last_so_const = r.so_const;
                last_so_yr = y;
            }
            if (std.math.isFinite(r.fpc_kcal) and r.fpc_kcal > 100.0) {
                last_fpc_kcal = r.fpc_kcal;
                last_fpc_yr = y;
            }
            if (std.math.isFinite(r.co2_above_280) and r.co2_above_280 > 0.0) {
                last_co2_ppm = r.co2_above_280;
                last_co2_yr = y;
            }
            if (std.math.isFinite(r.fossil_twh) and r.fossil_twh > 0.0) {
                last_fossil_twh = r.fossil_twh;
                last_fossil_yr = y;
            }
        }

        const has_io_hist = !std.math.isNan(last_io_const);
        const has_so_hist = !std.math.isNan(last_so_const);
        const io_anchor_const = if (has_io_hist) last_io_const else (safe_lab0 * 6.5e12);
        const so_anchor_const = if (has_so_hist) last_so_const else (safe_lab0 * 14.5e12);
        const io_anchor_t = (io_anchor_const / 1.0e12) * 1.30;
        const so_anchor_t = (so_anchor_const / 1.0e12) * 1.30;

        // 1. Initialize AgricultureEngine at exact origin monotone-bisection equilibrium
        const pol = pollution.PollutionEngine.init();
        var agr = agriculture.AgricultureEngine.init();
        agr.state.arable_land = 1.40e9;
        agr.state.potentially_arable = 1.75e9;
        agr.state.urban_land = agriculture.AgricultureEngine.TOTAL_LAND_CONSERVATION - 1.40e9 - 1.75e9;
        const bio0 = units.toBiophysicalInputs(units.UsdTrillions.init(io_anchor_t), safe_pop0, units.MonetaryScale.MODERN_2025);
        const agr_eq = solveOriginAgricultureEquilibrium(
            agr.state.arable_land,
            agr.state.land_fertility,
            pol.state.ppolx,
            bio0.io_w3_usd.value,
            ag0.food_demand,
        );
        agr.state.agricultural_inputs = agr_eq.ai;
        agr.state.perceived_food_ratio = agr_eq.pfr;

        // 2. Causal Perpetual-Inventory Capital Accumulation & Robust Cobb-Douglas TFP (<= origin)
        //    Align historical industrial investment share `s_io_nom` with exact origin `fioai_0`
        //    so capital accumulation has zero discontinuity across `origin`.
        const s_io_nom: f64 = @max(0.05, 1.0 - economy.EconomyEngine.FIOAC - economy.EconomyEngine.FIOAS - agr_eq.fioaa);
        const s_so_self: f64 = 0.14;
        const s_so_io: f64 = 0.04;

        var ic_hist: f64 = 0.0;
        var sc_hist: f64 = 0.0;
        var ic_init = false;
        var sc_init = false;

        var ix_y: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var ix_a: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var ix_w: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var n_io: usize = 0;

        var sx_y: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var sx_a: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var sx_w: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var n_so: usize = 0;

        y = empirical.EMP_START_YEAR;
        while (y <= origin) : (y += 1) {
            const r = ds.row(y);
            const pyr = ds.pyramid(y);
            const ag = computePyramidAggs(&pyr.males, &pyr.females, &econ_curves, &agr_curves, &rsc_curves);
            const lab_b = @max(0.01, ag.labor_b);
            if (std.math.isFinite(r.io_const) and r.io_const > 0.0) {
                const io_t = (r.io_const / 1.0e12) * 1.30;
                if (!ic_init) {
                    ic_hist = @max(1.0e-300, (s_io_nom * io_t) / (1.0 / economy.EconomyEngine.ALIC + 0.025));
                    ic_init = true;
                }
                const k_eff = @max(1.0e-300, ic_hist * 0.95);
                const denom = @max(1.0e-300, std.math.pow(f64, k_eff, alpha_io) * std.math.pow(f64, lab_b, 1.0 - alpha_io));
                ix_y[n_io] = @floatFromInt(y);
                ix_a[n_io] = @log(@max(1.0e-300, io_t / denom));
                ix_w[n_io] = std.math.exp(-econ_decay * @as(f64, @floatFromInt(origin - y)));
                n_io += 1;
                if (y < last_io_yr) {
                    ic_hist = @max(1.0e-300, ic_hist + s_io_nom * io_t - ic_hist / economy.EconomyEngine.ALIC);
                }
            }
            if (std.math.isFinite(r.so_const) and r.so_const > 0.0) {
                const so_t = (r.so_const / 1.0e12) * 1.30;
                const io_t = if (std.math.isFinite(r.io_const) and r.io_const > 0.0) (r.io_const / 1.0e12) * 1.30 else so_t * 0.44;
                if (!sc_init) {
                    sc_hist = @max(1.0e-300, (s_so_self * so_t + s_so_io * io_t) / (1.0 / economy.EconomyEngine.ALSC + 0.030));
                    sc_init = true;
                }
                const bio_y = units.toBiophysicalInputs(units.UsdTrillions.init(io_t), @max(1.0, ag.total_pop), units.MonetaryScale.MODERN_2025);
                const enabler_y = @max(1.0e-300, servicesIndustrialEnabler(bio_y.iopc_w3_usd.value));
                const denom = @max(1.0e-300, enabler_y * std.math.pow(f64, @max(1.0e-300, sc_hist), alpha_so) * std.math.pow(f64, lab_b, 1.0 - alpha_so));
                sx_y[n_so] = @floatFromInt(y);
                sx_a[n_so] = @log(@max(1.0e-300, so_t / denom));
                sx_w[n_so] = std.math.exp(-econ_decay * @as(f64, @floatFromInt(origin - y)));
                n_so += 1;
                if (y < last_so_yr) {
                    sc_hist = @max(1.0e-300, sc_hist + s_so_self * so_t + s_so_io * io_t - sc_hist / economy.EconomyEngine.ALSC);
                }
            }
        }

        const fit_io = if (n_io >= 4)
            robustWeightedLinearFit(ix_y[0..n_io], ix_a[0..n_io], ix_w[0..n_io], 0.035)
        else
            RobustLinFit{ .intercept = 0.0, .slope = 0.008 };
        const fit_so = if (n_so >= 4)
            robustWeightedLinearFit(sx_y[0..n_so], sx_a[0..n_so], sx_w[0..n_so], 0.025)
        else
            RobustLinFit{ .intercept = 0.0, .slope = 0.010 };

        if (!ic_init) ic_hist = @max(1.0e-300, (s_io_nom * io_anchor_t) / (1.0 / economy.EconomyEngine.ALIC + 0.025));
        if (!sc_init) sc_hist = @max(1.0e-300, (s_so_self * so_anchor_t + s_so_io * io_anchor_t) / (1.0 / economy.EconomyEngine.ALSC + 0.030));

        const enabler_anchor = @max(1.0e-300, servicesIndustrialEnabler(bio0.iopc_w3_usd.value));
        var log_a_io = if (n_io > 0)
            ix_a[n_io - 1]
        else
            @log(@max(1.0e-300, io_anchor_t / @max(1.0e-300, std.math.pow(f64, @max(1.0e-300, ic_hist * 0.95), alpha_io) * std.math.pow(f64, safe_lab0, 1.0 - alpha_io))));
        const raw_g_io = if (n_io >= 4)
            (@as(f64, @floatFromInt(n_io)) * fit_io.slope + 2.0 * 0.008) / (@as(f64, @floatFromInt(n_io)) + 2.0)
        else
            fit_io.slope;
        var g_a_io = @max(-0.02, @min(0.035, raw_g_io));

        var log_a_so = if (n_so > 0)
            sx_a[n_so - 1]
        else
            @log(@max(1.0e-300, so_anchor_t / @max(1.0e-300, enabler_anchor * std.math.pow(f64, @max(1.0e-300, sc_hist), alpha_so) * std.math.pow(f64, safe_lab0, 1.0 - alpha_so))));
        const raw_g_so = if (n_so >= 4)
            (@as(f64, @floatFromInt(n_so)) * fit_so.slope + 2.0 * 0.010) / (@as(f64, @floatFromInt(n_so)) + 2.0)
        else
            fit_so.slope;
        var g_a_so = @max(-0.02, @min(0.035, raw_g_so));

        // Causally bridge capital & TFP across any trailing-NaN gap (e.g. origin = 2025/2026)
        const log_a_io_base = log_a_io;
        const log_a_so_base = log_a_so;
        var io_at_origin_t = io_anchor_t;
        var so_at_origin_t = so_anchor_t;
        if (has_io_hist and last_io_yr < origin) {
            var yb = last_io_yr;
            while (yb < origin) : (yb += 1) {
                ic_hist = @max(1.0e-300, ic_hist + s_io_nom * io_at_origin_t - ic_hist / economy.EconomyEngine.ALIC);
                g_a_io *= phi_io;
                log_a_io = @max(log_a_io_base - 6.0, @min(log_a_io_base + 6.0, log_a_io + g_a_io));
                const pb = ds.pyramid(yb + 1);
                const agb = computePyramidAggs(&pb.males, &pb.females, &econ_curves, &agr_curves, &rsc_curves);
                io_at_origin_t = @exp(log_a_io) * std.math.pow(f64, @max(1.0e-300, ic_hist * 0.95), alpha_io) * std.math.pow(f64, @max(0.01, agb.labor_b), 1.0 - alpha_io);
            }
        }
        if (has_so_hist and last_so_yr < origin) {
            var yb = last_so_yr;
            while (yb < origin) : (yb += 1) {
                sc_hist = @max(1.0e-300, sc_hist + s_so_self * so_at_origin_t + s_so_io * io_at_origin_t - sc_hist / economy.EconomyEngine.ALSC);
                g_a_so *= phi_so;
                log_a_so = @max(log_a_so_base - 6.0, @min(log_a_so_base + 6.0, log_a_so + g_a_so));
                const pb = ds.pyramid(yb + 1);
                const agb = computePyramidAggs(&pb.males, &pb.females, &econ_curves, &agr_curves, &rsc_curves);
                const biob = units.toBiophysicalInputs(units.UsdTrillions.init(io_at_origin_t), @max(1.0, agb.total_pop), units.MonetaryScale.MODERN_2025);
                const enb = servicesIndustrialEnabler(biob.iopc_w3_usd.value);
                so_at_origin_t = enb * @exp(log_a_so) * std.math.pow(f64, @max(1.0e-300, sc_hist), alpha_so) * std.math.pow(f64, @max(0.01, agb.labor_b), 1.0 - alpha_so);
            }
        }

        // Advance capital from origin -> origin+1 using origin's output (eliminates 1-year phase lag)
        const econ = economy.EconomyEngine{
            .state = .{
                .industrial_capital = @max(1.0e-300, ic_hist + s_io_nom * io_at_origin_t - ic_hist / economy.EconomyEngine.ALIC),
                .service_capital = @max(1.0e-300, sc_hist + s_so_self * so_at_origin_t + s_so_io * io_at_origin_t - sc_hist / economy.EconomyEngine.ALSC),
            },
        };

        // 3. Causal Agronomic Residual Yield TFP (1961..origin, zero double-counting of LYMC)
        var agr_tmp = agr;
        const bio_orig = units.toBiophysicalInputs(units.UsdTrillions.init(io_at_origin_t), safe_pop0, units.MonetaryScale.MODERN_2025);
        const agr0 = agr_tmp.step(safe_pop0, bio_orig.io_w3_usd.value, bio_orig.iopc_w3_usd.value, pol.state.ppolx, ag0.food_demand, 0.0);
        const fpc0 = @max(1.0, agr0.food_per_capita);
        const base_food_mort = agriculture.AgricultureEngine.calculateMortalityMultiplier(agr0.food_ratio, &agr_curves.starvation_vulnerability);
        const base_poll_mort = pollution.PollutionEngine.calculateMortalityMultiplier(pol.state.ppolx, &pol_curves.vulnerability_profile);

        var fx: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var fy: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var fw: [empirical.EMP_NUM_YEARS]f64 = undefined;
        var nf: usize = 0;
        y = empirical.EMP_START_YEAR;
        while (y <= origin) : (y += 1) {
            const r = ds.row(y);
            if (std.math.isFinite(r.fpc_kcal) and r.fpc_kcal > 100.0) {
                fx[nf] = @floatFromInt(y);
                fy[nf] = @log(r.fpc_kcal);
                fw[nf] = std.math.exp(-agr_decay * @as(f64, @floatFromInt(origin - y)));
                nf += 1;
            }
        }
        const fit_fpc = if (nf >= 4)
            robustWeightedLinearFit(fx[0..nf], fy[0..nf], fw[0..nf], 0.02)
        else
            RobustLinFit{ .intercept = 0.0, .slope = 0.005 };

        // Probe AgricultureEngine's exact local biophysical fpc drift over 3 virtual years under causal local growth
        const y_prev: u16 = @max(empirical.EMP_START_YEAR, origin -| 5);
        const span_f: f64 = @floatFromInt(@max(@as(u16, 1), origin - y_prev));
        const pop_prev = @max(1.0, ds.pyramid(y_prev).buckets().total);
        const g_pop_loc = @log(safe_pop0 / pop_prev) / span_f;
        const g_io_loc = @max(-0.01, @min(0.05, g_pop_loc + g_a_io));

        var agr_probe = agr;
        var p_pop = safe_pop0;
        var p_fdem = ag0.food_demand;
        var p_io = io_at_origin_t;
        var fpc_probe_end = fpc0;
        for (0..3) |_| {
            p_pop *= @exp(g_pop_loc);
            p_fdem *= @exp(g_pop_loc);
            p_io *= @exp(g_io_loc);
            const biop = units.toBiophysicalInputs(units.UsdTrillions.init(p_io), p_pop, units.MonetaryScale.MODERN_2025);
            const op = agr_probe.step(p_pop, biop.io_w3_usd.value, biop.iopc_w3_usd.value, pol.state.ppolx, p_fdem, 1.0);
            fpc_probe_end = op.food_per_capita;
        }
        const g_bio_fpc = @log(@max(1.0, fpc_probe_end) / fpc0) / 3.0;
        var g_agr_tfp = @max(-0.01, @min(0.030, fit_fpc.slope - g_bio_fpc));

        var fpc_kcal_orig = if (!std.math.isNan(last_fpc_kcal)) last_fpc_kcal else 2400.0;
        if (!std.math.isNan(last_fpc_kcal) and last_fpc_yr < origin) {
            const gap_f: f64 = @floatFromInt(origin - last_fpc_yr);
            fpc_kcal_orig *= @exp(@max(-0.01, @min(0.02, fit_fpc.slope)) * gap_f);
            for (0..(origin - last_fpc_yr)) |_| g_agr_tfp *= agr_phi;
        }

        // 4. Causal Michaelis-Menten Energy-Income Coupling & 1965..origin Carbon Budget ODE
        const k_e = if (std.math.isFinite(cfg.energy_k_e_w3)) @max(0.0, cfg.energy_k_e_w3) else 25.0;
        const iopc_w3_origin = @max(1.0e-300, bio_orig.iopc_w3_usd.value);

        var fossil_orig = if (!std.math.isNan(last_fossil_twh)) last_fossil_twh else @max(1.0, ag0.energy_pop);
        if (!std.math.isNan(last_fossil_twh) and last_fossil_yr < origin) {
            const p_last = ds.pyramid(last_fossil_yr);
            const ag_last = computePyramidAggs(&p_last.males, &p_last.females, &econ_curves, &agr_curves, &rsc_curves);
            if (ag_last.energy_pop > 1.0e-6) {
                fossil_orig = last_fossil_twh * (ag0.energy_pop / ag_last.energy_pop);
            }
        }
        const energy_intensity = fossil_orig / @max(1.0e-9, ag0.energy_pop);

        // 1-parameter causal carbon budget ODE: dC = alpha_c * fossil_twh - 0.015 * C_excess (1965..origin)
        var s_ee: f64 = 0.0;
        var s_ey_fix: f64 = 0.0;
        y = empirical.EMP_START_YEAR + 1;
        while (y <= origin) : (y += 1) {
            const r = ds.row(y);
            const rp = ds.row(y - 1);
            if (std.math.isFinite(r.co2_above_280) and std.math.isFinite(rp.co2_above_280) and
                std.math.isFinite(r.fossil_twh) and r.fossil_twh > 0.0)
            {
                const dc = 2.107 * (r.co2_above_280 - rp.co2_above_280);
                const c_ex = 2.107 * rp.co2_above_280;
                const ef = r.fossil_twh;
                const w = std.math.exp(-clim_decay * @as(f64, @floatFromInt(origin - y)));
                s_ee += w * ef * ef;
                s_ey_fix += w * ef * (dc + climate.ClimateEngine.SINK_DECAY_RATE * c_ex);
            }
        }
        const alpha_c: f64 = if (s_ee > 1.0e-6)
            @max(0.00003, @min(0.00020, s_ey_fix / s_ee))
        else
            0.000072;
        const lambda_c: f64 = climate.ClimateEngine.SINK_DECAY_RATE;

        var c_gtc_orig = climate.ClimateEngine.PREINDUSTRIAL_GTC + 2.107 * (if (!std.math.isNan(last_co2_ppm)) last_co2_ppm else 90.0);
        if (!std.math.isNan(last_co2_ppm) and last_co2_yr < origin) {
            for (0..(origin - last_co2_yr)) |_| {
                const ex_c = @max(0.0, c_gtc_orig - climate.ClimateEngine.PREINDUSTRIAL_GTC);
                c_gtc_orig = @max(climate.ClimateEngine.PREINDUSTRIAL_GTC, c_gtc_orig + alpha_c * fossil_orig - lambda_c * ex_c);
            }
        }
        const init_temp = climate.ClimateEngine.CLIMATE_SENSITIVITY * @log2(@max(1.0, c_gtc_orig / climate.ClimateEngine.REF_2025_GTC));

        // Physical unit conversion constants (purely <= origin_year; never touches ds.row(2000))
        const io_to_const_usd: f64 = 1.0e12 / 1.30;
        const so_to_const_usd: f64 = 1.0e12 / 1.30;
        const fpc_to_kcal = fpc_kcal_orig / fpc0;

        return .{
            .assim = assim_st,
            .econ = econ,
            .rsc = resources.ResourceEngine.init(),
            .pol = pol,
            .agr = agr,
            .clim = climate.ClimateEngine.init(c_gtc_orig, init_temp),
            .econ_curves = econ_curves,
            .agr_curves = agr_curves,
            .rsc_curves = rsc_curves,
            .pol_curves = pol_curves,
            .base_food_mort = base_food_mort,
            .base_poll_mort = base_poll_mort,
            .alpha_io = alpha_io,
            .alpha_so = alpha_so,
            .phi_io = phi_io,
            .phi_so = phi_so,
            .log_a_io = log_a_io,
            .log_a_io_origin = log_a_io,
            .g_a_io = g_a_io,
            .log_a_so = log_a_so,
            .log_a_so_origin = log_a_so,
            .g_a_so = g_a_so,
            .s_so_self = s_so_self,
            .s_so_io = s_so_io,
            .log_agr_tfp = 0.0,
            .g_agr_tfp = g_agr_tfp,
            .agr_phi = agr_phi,
            .energy_k_e_w3 = k_e,
            .iopc_w3_origin = iopc_w3_origin,
            .energy_intensity = energy_intensity,
            .alpha_c = alpha_c,
            .lambda_c = lambda_c,
            .io_to_const_usd = io_to_const_usd,
            .so_to_const_usd = so_to_const_usd,
            .fpc_to_kcal = fpc_to_kcal,
        };
    }

    /// Advance the 7-sector coupled planetary system FREE by 1 year (zero shocks, zero future observations).
    pub fn step(self: *PlanetaryAssimilatedState) PlanetaryPoint {
        return self.stepWithShocks(1.0, 1.0);
    }

    /// Advance the 7-sector coupled planetary system by 1 year with optional exogenous shocks:
    /// - `shock_food_mult`: multiplicative harvest shock (1.0 = normal, 0.35 = severe famine)
    /// - `shock_mort_mult`: multiplicative exogenous mortality shock (1.0 = normal, 5.0 = mega-pandemic)
    pub fn stepWithShocks(
        self: *PlanetaryAssimilatedState,
        shock_food_mult: f64,
        shock_mort_mult: f64,
    ) PlanetaryPoint {
        const safe_fm = if (std.math.isNan(shock_food_mult))
            1.0
        else if (std.math.isInf(shock_food_mult))
            (if (shock_food_mult > 0.0) @as(f64, 10.0) else @as(f64, 0.0))
        else
            @max(0.0, @min(10.0, shock_food_mult));

        const safe_mm = if (std.math.isNan(shock_mort_mult))
            1.0
        else if (std.math.isInf(shock_mort_mult))
            (if (shock_mort_mult > 0.0) @as(f64, 1.0e6) else @as(f64, 0.0))
        else
            @max(0.0, @min(1.0e6, shock_mort_mult));

        // 1. Pre-step demographic aggregates & TFP advance (pauses positive TFP under severe resource exhaustion)
        const ag_pre = computePyramidAggs(&self.assim.dem.state.males, &self.assim.dem.state.females, &self.econ_curves, &self.agr_curves, &self.rsc_curves);
        const safe_ic_pre = if (std.math.isFinite(self.econ.state.industrial_capital)) @max(0.0, self.econ.state.industrial_capital) else 0.0;
        const safe_fcaor_pre = if (std.math.isFinite(self.rsc.state.fcaor)) @max(0.0, @min(1.0, self.rsc.state.fcaor)) else 1.0;
        const eff_ic_pre = @max(0.0, safe_ic_pre * (1.0 - safe_fcaor_pre));

        self.g_a_io *= self.phi_io;
        if (safe_fcaor_pre < 0.50 or self.g_a_io < 0.0) {
            self.log_a_io = @max(self.log_a_io_origin - 6.0, @min(self.log_a_io_origin + 6.0, self.log_a_io + self.g_a_io));
        }
        self.g_a_so *= self.phi_so;
        if (safe_fcaor_pre < 0.50 or self.g_a_so < 0.0) {
            self.log_a_so = @max(self.log_a_so_origin - 6.0, @min(self.log_a_so_origin + 6.0, self.log_a_so + self.g_a_so));
        }

        const prev_temp = if (std.math.isFinite(self.clim.state.temperature_anomaly)) self.clim.state.temperature_anomaly else 0.0;
        const prev_clim_damage = @max(0.0, @min(0.95, 1.0 - (1.0 / (1.0 + climate.ClimateEngine.DICE_DAMAGE_COEFF * prev_temp * prev_temp))));

        const io_pre = if (eff_ic_pre > 0.0 and ag_pre.labor_b > 0.0)
            (1.0 - prev_clim_damage) * @exp(self.log_a_io) * std.math.pow(f64, eff_ic_pre, self.alpha_io) * std.math.pow(f64, ag_pre.labor_b, 1.0 - self.alpha_io)
        else
            0.0;
        const bio_pre = units.toBiophysicalInputs(units.UsdTrillions.init(io_pre), ag_pre.total_pop, units.MonetaryScale.MODERN_2025);

        // 2. Step Agriculture, Resources, Pollution, and Climate sectors
        const agr_out = self.agr.step(ag_pre.total_pop, bio_pre.io_w3_usd.value, bio_pre.iopc_w3_usd.value, self.pol.state.ppolx, ag_pre.food_demand, 1.0);
        const rsc_out = self.rsc.step(ag_pre.rsc_pop, bio_pre.iopc_w3_usd.value, 1.0);
        const pol_out = self.pol.step(ag_pre.total_pop, rsc_out.pcrum, agr_out.aiph, agr_out.arable_land, 1.0);

        const agr_tfp_mult_pre = @exp(self.log_agr_tfp);
        const eff_food_ratio = agr_out.food_ratio * agr_tfp_mult_pre * safe_fm;
        const food_mort = agriculture.AgricultureEngine.calculateMortalityMultiplier(eff_food_ratio, &self.agr_curves.starvation_vulnerability);
        const poll_mort = pollution.PollutionEngine.calculateMortalityMultiplier(pol_out.ppolx, &self.pol_curves.vulnerability_profile);
        var rel_food: [104]f64 = undefined;
        var rel_poll: [104]f64 = undefined;
        for (0..104) |a| {
            rel_food[a] = @max(1.0, food_mort[a] / @max(0.1, self.base_food_mort[a]));
            rel_poll[a] = @max(1.0, poll_mort[a] / @max(0.1, self.base_poll_mort[a]));
        }

        const sat_ratio_pre = michaelisEnergyRatio(bio_pre.iopc_w3_usd.value, self.iopc_w3_origin, self.energy_k_e_w3);
        const fossil_pre = ag_pre.energy_pop * sat_ratio_pre * self.energy_intensity;

        const cur_c_raw = if (std.math.isFinite(self.clim.state.atmospheric_carbon_gtc)) self.clim.state.atmospheric_carbon_gtc else climate.ClimateEngine.PREINDUSTRIAL_GTC;
        const cur_c = @max(climate.ClimateEngine.PREINDUSTRIAL_GTC, cur_c_raw);
        const ex_c = @max(0.0, cur_c - climate.ClimateEngine.PREINDUSTRIAL_GTC);
        const next_c = @max(climate.ClimateEngine.PREINDUSTRIAL_GTC, cur_c + self.alpha_c * fossil_pre - self.lambda_c * ex_c);
        const temp = climate.ClimateEngine.CLIMATE_SENSITIVITY * @log2(@max(1.0, next_c / climate.ClimateEngine.REF_2025_GTC));
        const clim_damage = @max(0.0, @min(0.95, 1.0 - (1.0 / (1.0 + climate.ClimateEngine.DICE_DAMAGE_COEFF * temp * temp))));
        self.clim.state.atmospheric_carbon_gtc = next_c;
        self.clim.state.temperature_anomaly = temp;

        // 3. Step 104 single-year demographic cohorts with live biophysical feedbacks
        const pt = self.assim.stepCoupled(eff_food_ratio, &rel_food, &rel_poll, clim_damage, safe_mm);
        const ag_post = computePyramidAggs(&self.assim.dem.state.males, &self.assim.dem.state.females, &self.econ_curves, &self.agr_curves, &self.rsc_curves);

        // 4. Evaluate year-end macro outputs & update World3 capital stocks + soil fertility
        const safe_ic_post = if (std.math.isFinite(self.econ.state.industrial_capital)) @max(0.0, self.econ.state.industrial_capital) else 0.0;
        const safe_sc_post = if (std.math.isFinite(self.econ.state.service_capital)) @max(0.0, self.econ.state.service_capital) else 0.0;
        const safe_fcaor_post = if (std.math.isFinite(self.rsc.state.fcaor)) @max(0.0, @min(1.0, self.rsc.state.fcaor)) else 1.0;
        const eff_ic = @max(0.0, safe_ic_post * (1.0 - safe_fcaor_post));
        const io_t_raw = if (eff_ic > 0.0 and ag_post.labor_b > 0.0)
            (1.0 - clim_damage) * @exp(self.log_a_io) * std.math.pow(f64, eff_ic, self.alpha_io) * std.math.pow(f64, ag_post.labor_b, 1.0 - self.alpha_io)
        else
            0.0;
        const io_t = if (std.math.isFinite(io_t_raw)) @max(0.0, io_t_raw) else 0.0;

        // Industrial-infrastructure enabler prevents perpetual-motion services output when IO -> 0
        const bio_post = units.toBiophysicalInputs(units.UsdTrillions.init(io_t), pt.pop, units.MonetaryScale.MODERN_2025);
        const ind_enabler = servicesIndustrialEnabler(bio_post.iopc_w3_usd.value);
        const so_t_raw = if (safe_sc_post > 0.0 and ag_post.labor_b > 0.0 and ind_enabler > 0.0)
            ind_enabler * (1.0 - clim_damage) * @exp(self.log_a_so) * std.math.pow(f64, safe_sc_post, self.alpha_so) * std.math.pow(f64, ag_post.labor_b, 1.0 - self.alpha_so)
        else
            0.0;
        const so_t = if (std.math.isFinite(so_t_raw)) @max(0.0, so_t_raw) else 0.0;

        const fioai = @max(0.0, 1.0 - economy.EconomyEngine.FIOAC - economy.EconomyEngine.FIOAS - agr_out.fioaa);
        self.econ.state.industrial_capital = @max(0.0, safe_ic_post + fioai * io_t - safe_ic_post / economy.EconomyEngine.ALIC);
        self.econ.state.service_capital = @max(0.0, safe_sc_post + self.s_so_self * so_t + self.s_so_io * io_t - safe_sc_post / economy.EconomyEngine.ALSC);
        self.agr.state.land_fertility *= (1.0 - clim_damage * 0.1);

        // 5. Advance residual agronomic TFP (pauses positive growth under acute famine) & compute physical outputs
        self.g_agr_tfp *= self.agr_phi;
        if (eff_food_ratio >= 0.85 or self.g_agr_tfp < 0.0) {
            self.log_agr_tfp = @max(-2.0, @min(2.0, self.log_agr_tfp + self.g_agr_tfp));
        }
        const fpc_year = if (pt.pop > 0.0)
            ((agr_out.food_produced * safe_fm) / pt.pop) * @exp(self.log_agr_tfp)
        else
            0.0;

        const sat_ratio_post = michaelisEnergyRatio(bio_post.iopc_w3_usd.value, self.iopc_w3_origin, self.energy_k_e_w3);
        const fossil_post = ag_post.energy_pop * sat_ratio_post * self.energy_intensity;

        return .{
            .year = pt.year,
            .pop = pt.pop,
            .p1 = pt.p1,
            .p2 = pt.p2,
            .p3 = pt.p3,
            .p4 = pt.p4,
            .cbr = pt.cbr,
            .cdr = pt.cdr,
            .le = pt.le,
            .io_const_usd = io_t * self.io_to_const_usd,
            .so_const_usd = so_t * self.so_to_const_usd,
            .fpc_kcal = fpc_year * self.fpc_to_kcal,
            .co2_above_280_ppm = (next_c - climate.ClimateEngine.PREINDUSTRIAL_GTC) / 2.107,
            .fossil_twh = fossil_post,
            .temperature_anomaly = temp,
            .food_ratio = eff_food_ratio,
            .fcaor = self.rsc.state.fcaor,
            .ppolx = pol_out.ppolx,
        };
    }
};
