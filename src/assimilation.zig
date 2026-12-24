const std = @import("std");
const population = @import("population_padded.zig");
const empirical = @import("empirical_data.zig");

const Demographics = population.Demographics;
const EmpiricalDataset = empirical.EmpiricalDataset;

/// Built-in causal data assimilation and single-year cohort forecasting engine.
///
/// Directly fulfills `pyworld4/results/report.md` Lessons 1–4:
/// - Single-year sex-disaggregated cohorts (`0..103+`) eliminate World3's 4-bucket maturation bias.
/// - Brass 2-parameter logit relational mortality (`logit(q_a) = alpha(t) + beta * logit(q_std_a)`)
///   + maternal ASFR scaling calibrated strictly on historical spin-up years `<= origin_year`.
/// - Zero data leakage: forecasting from `origin_year` never reads any datum with `year > origin_year`.

pub const AssimilationConfig = struct {
    origin_year: u16,
    spinup_years: u16 = 20, // Matches pyworld4's L = 20 year spin-up
    smooth_alpha: f64 = 0.50, // Holt level smoothing weight
    smooth_beta: f64 = 0.25,  // Holt trend smoothing weight
    trend_damping: f64 = 0.85, // Gardner-McKenzie trend damping phi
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
    le: f64,  // sex-weighted period life expectancy at birth (years)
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

pub fn buildMortalityCurve(std_logit: *const [104]f64, alpha: f64, beta: f64) [104]f64 {
    var q: [104]f64 = undefined;
    for (0..104) |a| {
        q[a] = @min(0.999, @max(1.0e-6, sigmoid(alpha + beta * std_logit[a])));
    }
    return q;
}

/// Compute sex-weighted period life expectancy at birth (using biological 1.05:1.00 birth ratio).
pub fn combinedLifeExpectancy(mort_m: *const [104]f64, mort_f: *const [104]f64) f64 {
    const e0_m = population.computeLifeExpectancy(mort_m);
    const e0_f = population.computeLifeExpectancy(mort_f);
    return (1.05 / 2.05) * e0_m + (1.00 / 2.05) * e0_f;
}

/// Solve for the exact Brass-Logit mortality level `alpha` whose combined period life expectancy
/// matches `target_le` via 24-iteration bisection (precision < 1e-6 years).
pub fn solveAlphaForLifeExpectancy(
    std_logit_m: *const [104]f64,
    std_logit_f: *const [104]f64,
    beta: f64,
    target_le: f64,
) f64 {
    var lo: f64 = -4.0; // very low mortality -> high e0
    var hi: f64 = 4.0;  // very high mortality -> low e0
    for (0..24) |_| {
        const mid = 0.5 * (lo + hi);
        const qm = buildMortalityCurve(std_logit_m, mid, beta);
        const qf = buildMortalityCurve(std_logit_f, mid, beta);
        const le_mid = combinedLifeExpectancy(&qm, &qf);
        if (le_mid > target_le) {
            lo = mid; // need higher mortality (larger alpha)
        } else {
            hi = mid;
        }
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
    const male_births = births * (1.05 / 2.05);
    const female_births = births * (1.00 / 2.05);
    var lo: f64 = -4.0;
    var hi: f64 = 4.0;
    for (0..24) |_| {
        const mid = 0.5 * (lo + hi);
        const qm = buildMortalityCurve(std_logit_m, mid, beta);
        const qf = buildMortalityCurve(std_logit_f, mid, beta);
        var deaths: f64 = male_births * qm[0] + female_births * qf[0];
        for (0..103) |a| {
            deaths += males[a] * qm[a + 1] + females[a] * qf[a + 1];
        }
        deaths += males[103] * qm[103] + females[103] * qf[103];
        const mid_pop = safe_pop + 0.5 * (births - deaths);
        const cdr_mid = (deaths / @max(1.0, mid_pop)) * 1000.0;
        if (cdr_mid < target_cdr) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

pub const AssimilatedState = struct {
    dem: Demographics,
    current_year: u16,

    // Normalized maternal fertility shape (sum = 1.0 over ages 15..49)
    asfr_shape: [104]f64,
    // Standard Siler/Gompertz-Makeham logit baseline schedules
    std_logit_m: [104]f64,
    std_logit_f: [104]f64,

    // Assimilated causal demographic parameters & damped trends
    tfr: f64,
    d_tfr: f64,
    mort_alpha: f64,
    d_mort_alpha: f64,
    mort_beta: f64,
    trend_damping: f64,

    /// Assimilate UN WPP2024 single-year cohorts and observed demographic rates over
    /// `[origin_year - spinup_years .. origin_year]` strictly causally (never accesses `> origin_year`).
    pub fn assimilate(ds: *const EmpiricalDataset, cfg: AssimilationConfig) AssimilatedState {
        const base_vitals = population.generateDefaultVitalRates();

        // Normalize maternal ASFR shape to sum = 1.0
        var asfr_shape = [_]f64{0.0} ** 104;
        var asfr_sum: f64 = 0.0;
        for (base_vitals.asfr) |v| asfr_sum += v;
        for (0..104) |a| asfr_shape[a] = base_vitals.asfr[a] / asfr_sum;

        var std_logit_m: [104]f64 = undefined;
        var std_logit_f: [104]f64 = undefined;
        for (0..104) |a| {
            std_logit_m[a] = logit(base_vitals.base_mort_m[a]);
            std_logit_f[a] = logit(base_vitals.base_mort_f[a]);
        }

        const start_yr: u16 = @max(empirical.EMP_START_YEAR, cfg.origin_year -| cfg.spinup_years);

        // 1. Calibrate Brass age-slope `beta` strictly on the causal spin-up window [start_yr .. origin_year]
        //    so that matching `obs_le(y)` simultaneously minimizes `obs_cdr(y)` and `65+` cohort aging error.
        var best_beta: f64 = 1.0;
        var best_loss: f64 = std.math.inf(f64);
        var b_idx: usize = 0;
        while (b_idx <= 30) : (b_idx += 1) {
            const candidate_beta = 0.75 + @as(f64, @floatFromInt(b_idx)) * (0.55 / 30.0); // [0.75 .. 1.30]
            var loss: f64 = 0.0;
            var n_pts: f64 = 0.0;

            var y: u16 = start_yr;
            while (y <= cfg.origin_year) : (y += 1) {
                const r = ds.row(y);
                if (std.math.isNan(r.le) or std.math.isNan(r.cdr) or std.math.isNan(r.cbr)) continue;
                const pyr = ds.pyramid(y);
                const alpha = solveAlphaForLifeExpectancy(&std_logit_m, &std_logit_f, candidate_beta, r.le);
                const qm = buildMortalityCurve(&std_logit_m, alpha, candidate_beta);
                const qf = buildMortalityCurve(&std_logit_f, alpha, candidate_beta);

                const obs_births = (r.cbr / 1000.0) * r.pop;
                const mb = obs_births * (1.05 / 2.05);
                const fb = obs_births * (1.00 / 2.05);
                var pred_deaths = mb * qm[0] + fb * qf[0];
                for (0..103) |a| {
                    pred_deaths += pyr.males[a] * qm[a + 1] + pyr.females[a] * qf[a + 1];
                }
                pred_deaths += pyr.males[103] * qm[103] + pyr.females[103] * qf[103];

                const mid_pop = r.pop + 0.5 * (obs_births - pred_deaths);
                const pred_cdr = (pred_deaths / @max(1.0, mid_pop)) * 1000.0;
                const rel_cdr_err = (pred_cdr - r.cdr) / @max(1.0, r.cdr);
                loss += rel_cdr_err * rel_cdr_err;

                // Also score 1-step-ahead 65+ survival error when y+1 <= origin_year (strictly causal!)
                if (y < cfg.origin_year) {
                    const pyr_next = ds.pyramid(y + 1);
                    var pred_p4: f64 = 0.0;
                    for (64..103) |a| {
                        pred_p4 += pyr.males[a] * (1.0 - qm[a + 1]) + pyr.females[a] * (1.0 - qf[a + 1]);
                    }
                    pred_p4 += pyr.males[103] * (1.0 - qm[103]) + pyr.females[103] * (1.0 - qf[103]);
                    const obs_p4_next = pyr_next.buckets().p4;
                    const rel_p4_err = (pred_p4 - obs_p4_next) / @max(1.0, obs_p4_next);
                    loss += 2.0 * rel_p4_err * rel_p4_err;
                }
                n_pts += 1.0;
            }
            if (n_pts > 0.0 and loss < best_loss) {
                best_loss = loss;
                best_beta = candidate_beta;
            }
        }

        // 2. Run strictly causal Holt damped-trend assimilation over [start_yr .. origin_year]
        //    to extract smooth TFR and Brass mortality level + damped secular trends.
        var tfr_level: f64 = 2.25;
        var tfr_trend: f64 = 0.0;
        var alpha_level: f64 = 0.0;
        var alpha_trend: f64 = 0.0;
        var initialized = false;

        var y: u16 = start_yr;
        while (y <= cfg.origin_year) : (y += 1) {
            const r = ds.row(y);
            if (std.math.isNan(r.cbr) or std.math.isNan(r.cdr) or std.math.isNan(r.le)) continue;
            const pyr = ds.pyramid(y);

            // Exact TFR implied by observed CBR on observed single-year female age structure
            var weighted_females: f64 = 0.0;
            for (15..50) |a| weighted_females += pyr.females[a] * asfr_shape[a];
            const obs_births = (r.cbr / 1000.0) * r.pop;
            const tfr_obs = obs_births / @max(1.0, weighted_females);

            // Mortality level matching observed CDR/LE blend (robust to transient 1-yr shocks)
            const a_le = solveAlphaForLifeExpectancy(&std_logit_m, &std_logit_f, best_beta, r.le);
            const a_cdr = solveAlphaForCdr(&pyr.males, &pyr.females, r.pop, obs_births, &std_logit_m, &std_logit_f, best_beta, r.cdr);
            const alpha_obs = 0.5 * (a_le + a_cdr);

            if (!initialized) {
                tfr_level = tfr_obs;
                alpha_level = alpha_obs;
                tfr_trend = 0.0;
                alpha_trend = 0.0;
                initialized = true;
            } else {
                // Clamp single-year innovation on mortality (prevents 1-year COVID shock from corrupting long-run trend)
                const pred_tfr = tfr_level + cfg.trend_damping * tfr_trend;
                const next_tfr_level = cfg.smooth_alpha * tfr_obs + (1.0 - cfg.smooth_alpha) * pred_tfr;
                tfr_trend = cfg.smooth_beta * (next_tfr_level - tfr_level) + (1.0 - cfg.smooth_beta) * cfg.trend_damping * tfr_trend;
                tfr_level = next_tfr_level;

                const pred_alpha = alpha_level + cfg.trend_damping * alpha_trend;
                const innov = @max(-0.12, @min(0.12, alpha_obs - pred_alpha));
                const next_alpha_level = pred_alpha + cfg.smooth_alpha * innov;
                alpha_trend = cfg.smooth_beta * (next_alpha_level - alpha_level) + (1.0 - cfg.smooth_beta) * cfg.trend_damping * alpha_trend;
                alpha_level = next_alpha_level;
            }
        }

        // 3. Load exact assimilated UN WPP2024 single-year state at `origin_year`
        var dem = Demographics.init();
        const origin_pyr = ds.pyramid(cfg.origin_year);
        dem.loadInitialData(origin_pyr.males, origin_pyr.females);

        return .{
            .dem = dem,
            .current_year = cfg.origin_year,
            .asfr_shape = asfr_shape,
            .std_logit_m = std_logit_m,
            .std_logit_f = std_logit_f,
            .tfr = tfr_level,
            .d_tfr = tfr_trend,
            .mort_alpha = alpha_level,
            .d_mort_alpha = alpha_trend,
            .mort_beta = best_beta,
            .trend_damping = cfg.trend_damping,
        };
    }

    /// Advance the assimilated single-year demographic state FREE by 1 year (zero future observations).
    pub fn stepFree(self: *AssimilatedState) AnnualPoint {
        // Advance damped causal trends
        self.d_tfr *= self.trend_damping;
        self.tfr = @max(0.8, @min(7.5, self.tfr + self.d_tfr));

        self.d_mort_alpha *= self.trend_damping;
        self.mort_alpha = @max(-3.5, @min(3.5, self.mort_alpha + self.d_mort_alpha));

        var asfr = [_]f64{0.0} ** 104;
        for (15..50) |a| asfr[a] = self.tfr * self.asfr_shape[a];

        const mort_m = buildMortalityCurve(&self.std_logit_m, self.mort_alpha, self.mort_beta);
        const mort_f = buildMortalityCurve(&self.std_logit_f, self.mort_alpha, self.mort_beta);

        const pop_before = self.dem.state.total_pop;
        self.dem.step(asfr, mort_m, mort_f);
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
            .le = combinedLifeExpectancy(&mort_m, &mort_f),
        };
    }
};
