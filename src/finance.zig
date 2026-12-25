const std = @import("std");

pub const FinanceState = struct {
    inflation: f64,
    interest_rate: f64,
    output_gap: f64,
};

pub const FinanceCurves = struct {
    // Hardware-aligned unemployment vulnerability profile
    unemployment_vulnerability: [104]f64 align(64),
};

pub const FinanceStepOutput = struct {
    unemployment_multiplier: f64,
};

pub const FinanceEngine = struct {
    state: FinanceState,

    // Base parameters for 3-Equation Model (New Keynesian)
    const r_n: f64 = 0.02; // Natural rate of interest (2%)
    const pi_star: f64 = 0.02; // Target inflation (2%)
    const phi_pi: f64 = 1.5; // Taylor rule inflation response
    const phi_x: f64 = 0.0; // Taylor rule output gap response (0 to increase cycling)

    // Model sensitivities chosen to produce boom-bust cycles
    const alpha_x: f64 = 1.0; // IS curve sensitivity
    const kappa: f64 = 0.2; // Phillips curve sensitivity

    pub fn init() FinanceEngine {
        return .{
            .state = .{
                .inflation = 0.02,
                .interest_rate = 0.04,
                // Initial animal spirits shock to kickstart business cycles
                .output_gap = 0.05,
            },
        };
    }

    inline fn sanitizeShock(x: f64) f64 {
        if (std.math.isNan(x)) return 0.0;
        if (std.math.isInf(x)) return if (x > 0.0) 1.0 else 0.0;
        return @max(0.0, @min(1.0, x));
    }

    /// Advance macro model by one year with zero exogenous shocks.
    /// Delegates cleanly to `stepWithShocks(0.0, 0.0, 0.0)` for exact bit-identity.
    pub fn step(self: *@This()) FinanceStepOutput {
        return self.stepWithShocks(0.0, 0.0, 0.0);
    }

    /// Advance macro model by one year under real planetary supply shocks:
    /// - `supply_drag`: resource extraction capital drag in [0, 1] (e.g. `(FCAOR - 0.05) / 0.95`)
    /// - `clim_damage`: DICE fractional climate damage in [0, 1]
    /// - `food_stress`: acute food shortfall stress in [0, 1] (e.g. `max(0, 1 - food_ratio)`)
    ///
    /// Positive shocks generate realistic cost-push stagflation (higher inflation + negative
    /// output-gap drag driving age-specific unemployment via Okun's law). Sanitizes NaN, +/-Inf,
    /// and negative inputs while enforcing all physical bounds.
    pub fn stepWithShocks(
        self: *@This(),
        supply_drag: f64,
        clim_damage: f64,
        food_stress: f64,
    ) FinanceStepOutput {
        const s_drag = sanitizeShock(supply_drag);
        const s_clim = sanitizeShock(clim_damage);
        const s_food = sanitizeShock(food_stress);

        // Guard against externally corrupted non-finite or out-of-range internal state
        // (avoids Taylor-rule overflow on huge finite values while staying bit-identical on valid trajectories)
        if (!std.math.isFinite(self.state.inflation)) {
            self.state.inflation = pi_star;
        } else {
            self.state.inflation = @max(-0.2, @min(50.0, self.state.inflation));
        }
        if (!std.math.isFinite(self.state.output_gap)) {
            self.state.output_gap = 0.0;
        } else {
            self.state.output_gap = @max(-0.8, @min(0.5, self.state.output_gap));
        }

        // 1. Taylor Rule: Central bank sets nominal interest rate based on current inflation and output gap
        self.state.interest_rate = r_n + pi_star + phi_pi * (self.state.inflation - pi_star) + phi_x * self.state.output_gap;

        // Zero Lower Bound (ZLB)
        if (self.state.interest_rate < 0.0) {
            self.state.interest_rate = 0.0;
        }

        // 2. IS Curve: Output gap depends on real interest rate vs natural rate, plus planetary supply-shock drag.
        //    When shocks are active, demand_drag < cost_push / kappa for every shock channel so steady-state
        //    inflation is strictly stagflationary (pi* > pi_star) at all scales down to tiny climate damages,
        //    and max total cost_push (0.15) stays strictly below kappa * |x_min| (0.16) to prevent unbounded
        //    5000% hyperinflation runaway under sustained simultaneous shocks.
        const real_rate = self.state.interest_rate - self.state.inflation;
        const total_shock = s_drag + s_clim + s_food;
        if (total_shock > 0.0) {
            const demand_drag = 0.12 * s_drag + 0.14 * s_clim + 0.12 * s_food;
            const rho = 0.35 * (total_shock / (total_shock + 0.25));
            self.state.output_gap = self.state.output_gap - alpha_x * (real_rate - r_n) - rho * (self.state.output_gap + demand_drag);
        } else {
            self.state.output_gap = self.state.output_gap - alpha_x * (real_rate - r_n);
        }

        // Clamp output_gap to physical limits (e.g. -80% depression to +50% overheating)
        self.state.output_gap = @max(-0.8, @min(0.5, self.state.output_gap));

        // 3. Phillips Curve: Inflation driven by output gap plus cost-push supply shocks
        if (total_shock > 0.0) {
            const cost_push = 0.05 * s_drag + 0.05 * s_clim + 0.05 * s_food;
            self.state.inflation = self.state.inflation + kappa * self.state.output_gap + cost_push;
        } else {
            self.state.inflation = self.state.inflation + kappa * self.state.output_gap;
        }

        // Clamp inflation to prevent infinite deflationary spirals (ZLB trap) or hyperinflation overflow
        self.state.inflation = @max(-0.2, @min(50.0, self.state.inflation));

        // Okun's Law: Output gap inversely drives unemployment.
        // Base unemployment multiplier = 1.0.
        // If output_gap is -0.1 (10% recession), multiplier is 0.9.
        const okun_coef: f64 = 1.0;
        const base_multiplier = 1.0 + okun_coef * self.state.output_gap;

        // Clamp multiplier to sane limits [0.5, 1.2]
        const unemployment_multiplier = @max(0.5, @min(1.2, base_multiplier));

        return .{
            .unemployment_multiplier = unemployment_multiplier,
        };
    }
};

pub fn generateDefaultCurves() FinanceCurves {
    var curves = FinanceCurves{
        .unemployment_vulnerability = [_]f64{1.0} ** 104,
    };

    for (0..104) |age| {
        if (age < 25) {
            curves.unemployment_vulnerability[age] = 1.5; // Youth hit 50% harder by recession
        } else if (age > 55) {
            curves.unemployment_vulnerability[age] = 1.2; // Older workers hit 20% harder
        } else {
            curves.unemployment_vulnerability[age] = 1.0;
        }
    }

    return curves;
}

test "FinanceEngine: step() is bit-identical to stepWithShocks(0, 0, 0)" {
    var a = FinanceEngine.init();
    var b = FinanceEngine.init();
    for (0..200) |_| {
        const oa = a.step();
        const ob = b.stepWithShocks(0.0, 0.0, 0.0);
        try std.testing.expectEqual(oa.unemployment_multiplier, ob.unemployment_multiplier);
        try std.testing.expectEqual(a.state.inflation, b.state.inflation);
        try std.testing.expectEqual(a.state.interest_rate, b.state.interest_rate);
        try std.testing.expectEqual(a.state.output_gap, b.state.output_gap);
    }
}

test "FinanceEngine: stepWithShocks monotonicity across supply_drag, clim_damage, food_stress (including tiny shocks)" {
    const levels = [_]f64{ 0.0, 0.001, 0.004, 0.008, 0.05, 0.20, 0.50, 1.0 };

    // 1. Supply drag monotonicity from FinanceEngine.init() (step-1 and 50-year mean)
    var prev_x1: f64 = 10.0;
    var prev_pi1: f64 = -10.0;
    var prev_mean_u: f64 = 10.0;
    var prev_mean_pi: f64 = -10.0;
    for (levels) |lvl| {
        var f = FinanceEngine.init();
        const o1 = f.stepWithShocks(lvl, 0.0, 0.0);
        try std.testing.expect(f.state.output_gap < prev_x1);
        try std.testing.expect(f.state.inflation > prev_pi1);
        prev_x1 = f.state.output_gap;
        prev_pi1 = f.state.inflation;

        var sum_u: f64 = o1.unemployment_multiplier;
        var sum_pi: f64 = f.state.inflation;
        for (1..50) |_| {
            const o = f.stepWithShocks(lvl, 0.0, 0.0);
            sum_u += o.unemployment_multiplier;
            sum_pi += f.state.inflation;
        }
        try std.testing.expect(sum_u / 50.0 < prev_mean_u);
        try std.testing.expect(sum_pi / 50.0 > prev_mean_pi);
        prev_mean_u = sum_u / 50.0;
        prev_mean_pi = sum_pi / 50.0;
    }

    // 2. Climate damage monotonicity from neutral steady state (0.02, 0.04, 0.0):
    //    verifies zero small-shock deflationary inversion at 0.001..0.008 (realistic 21st-century DICE damage)
    prev_x1 = 10.0;
    prev_pi1 = -10.0;
    prev_mean_u = 10.0;
    prev_mean_pi = -10.0;
    for (levels) |lvl| {
        var f = FinanceEngine{ .state = .{ .inflation = 0.02, .interest_rate = 0.04, .output_gap = 0.0 } };
        const o1 = f.stepWithShocks(0.0, lvl, 0.0);
        try std.testing.expect(f.state.output_gap < prev_x1);
        try std.testing.expect(f.state.inflation > prev_pi1);
        prev_x1 = f.state.output_gap;
        prev_pi1 = f.state.inflation;

        var sum_u: f64 = o1.unemployment_multiplier;
        var sum_pi: f64 = f.state.inflation;
        for (1..200) |_| {
            const o = f.stepWithShocks(0.0, lvl, 0.0);
            sum_u += o.unemployment_multiplier;
            sum_pi += f.state.inflation;
        }
        try std.testing.expect(sum_u / 200.0 < prev_mean_u);
        try std.testing.expect(sum_pi / 200.0 > prev_mean_pi);
        if (lvl > 0.0) {
            try std.testing.expect(sum_pi / 200.0 > 0.02);
        }
        prev_mean_u = sum_u / 200.0;
        prev_mean_pi = sum_pi / 200.0;
    }

    // 3. Food stress monotonicity
    prev_x1 = 10.0;
    prev_pi1 = -10.0;
    for (levels) |lvl| {
        var f = FinanceEngine.init();
        _ = f.stepWithShocks(0.0, 0.0, lvl);
        try std.testing.expect(f.state.output_gap < prev_x1);
        try std.testing.expect(f.state.inflation > prev_pi1);
        prev_x1 = f.state.output_gap;
        prev_pi1 = f.state.inflation;
    }
}

test "FinanceEngine: NaN, +/-Inf, negative inputs, huge corrupted state, ZLB, and 200-yr physical bounds" {
    const nan = std.math.nan(f64);
    const pinf = std.math.inf(f64);
    const ninf = -std.math.inf(f64);

    // Negative and NaN shocks behave identically to zero shocks
    var f_zero = FinanceEngine.init();
    var f_neg = FinanceEngine.init();
    var f_nan = FinanceEngine.init();
    const oz = f_zero.stepWithShocks(0.0, 0.0, 0.0);
    const on = f_neg.stepWithShocks(-0.5, -1.0, ninf);
    const oa = f_nan.stepWithShocks(nan, nan, nan);
    try std.testing.expectEqual(oz.unemployment_multiplier, on.unemployment_multiplier);
    try std.testing.expectEqual(oz.unemployment_multiplier, oa.unemployment_multiplier);
    try std.testing.expectEqual(f_zero.state.inflation, f_neg.state.inflation);
    try std.testing.expectEqual(f_zero.state.inflation, f_nan.state.inflation);

    // Externally corrupted huge finite internal state must never overflow interest_rate to +Inf
    var f_huge = FinanceEngine{
        .state = .{ .inflation = 1.0e308, .interest_rate = nan, .output_gap = -1.0e308 },
    };
    const oh = f_huge.stepWithShocks(0.1, 0.1, 0.1);
    try std.testing.expect(std.math.isFinite(f_huge.state.interest_rate) and f_huge.state.interest_rate >= 0.0);
    try std.testing.expect(std.math.isFinite(f_huge.state.inflation) and f_huge.state.inflation >= -0.2 and f_huge.state.inflation <= 50.0);
    try std.testing.expect(std.math.isFinite(f_huge.state.output_gap) and f_huge.state.output_gap >= -0.8 and f_huge.state.output_gap <= 0.5);
    try std.testing.expect(std.math.isFinite(oh.unemployment_multiplier) and oh.unemployment_multiplier >= 0.5 and oh.unemployment_multiplier <= 1.2);

    // +Inf saturates cleanly at 1.0, preserves all bounds, and converges to bounded stagflation (no 5000% runaway)
    var f_inf = FinanceEngine.init();
    var f_one = FinanceEngine.init();
    for (0..200) |_| {
        const oi = f_inf.stepWithShocks(pinf, pinf, pinf);
        const o1 = f_one.stepWithShocks(1.0, 1.0, 1.0);
        try std.testing.expectEqual(o1.unemployment_multiplier, oi.unemployment_multiplier);
        try std.testing.expect(std.math.isFinite(f_inf.state.output_gap));
        try std.testing.expect(std.math.isFinite(f_inf.state.inflation));
        try std.testing.expect(std.math.isFinite(f_inf.state.interest_rate));
        try std.testing.expect(std.math.isFinite(oi.unemployment_multiplier));
        try std.testing.expect(f_inf.state.output_gap >= -0.8 and f_inf.state.output_gap <= 0.5);
        try std.testing.expect(f_inf.state.inflation >= -0.2 and f_inf.state.inflation <= 50.0);
        try std.testing.expect(f_inf.state.interest_rate >= 0.0);
        try std.testing.expect(oi.unemployment_multiplier >= 0.5 and oi.unemployment_multiplier <= 1.2);
    }
    try std.testing.expect(f_one.state.inflation > 0.15 and f_one.state.inflation < 0.50);
    try std.testing.expect(f_one.state.output_gap > -0.80 and f_one.state.output_gap < -0.50);

    // ZLB depression start and alternating 0/1 shocks stay strictly finite and within bounds
    var f_zlb = FinanceEngine{ .state = .{ .inflation = -0.15, .interest_rate = 0.0, .output_gap = -0.70 } };
    var f_alt = FinanceEngine.init();
    for (0..200) |t| {
        const o_z = f_zlb.stepWithShocks(0.5, 0.5, 0.5);
        const s_alt: f64 = if (t % 2 == 0) 1.0 else 0.0;
        const o_a = f_alt.stepWithShocks(s_alt, s_alt, s_alt);
        try std.testing.expect(std.math.isFinite(o_z.unemployment_multiplier) and o_z.unemployment_multiplier >= 0.5 and o_z.unemployment_multiplier <= 1.2);
        try std.testing.expect(std.math.isFinite(f_zlb.state.interest_rate) and f_zlb.state.interest_rate >= 0.0);
        try std.testing.expect(std.math.isFinite(o_a.unemployment_multiplier) and o_a.unemployment_multiplier >= 0.5 and o_a.unemployment_multiplier <= 1.2);
        try std.testing.expect(std.math.isFinite(f_alt.state.interest_rate) and f_alt.state.interest_rate >= 0.0);
    }
}
