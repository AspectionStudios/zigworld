const std = @import("std");

/// DICE-style planetary carbon cycle and climate damage sector (POD, zero-allocation).
pub const ClimateState = struct {
    atmospheric_carbon_gtc: f64, // Atmospheric carbon stock (GtC; ~800 GtC in 2025, ~590 GtC pre-industrial)
    temperature_anomaly: f64,    // Warming anomaly (deg C relative to reference carbon baseline)
};

pub const ClimateOutput = struct {
    atmospheric_carbon_gtc: f64,
    temperature_anomaly: f64,
    emissions_gtc: f64,
    carbon_sink_gtc: f64,
    damage_fraction: f64, // Fractional economic damage [0.0, 0.95]
};

pub inline fn sanitizeNonNegative(val: f64) f64 {
    if (std.math.isNan(val) or std.math.isInf(val)) return 0.0;
    return @max(0.0, val);
}

pub const ClimateEngine = struct {
    state: ClimateState,

    pub const PREINDUSTRIAL_GTC: f64 = 590.0; // ~280 ppm CO2 equilibrium
    pub const REF_2025_GTC: f64 = 800.0;      // 2025 reference baseline for incremental anomaly
    pub const CLIMATE_SENSITIVITY: f64 = 3.0; // Equilibrium warming per CO2 doubling (deg C)
    pub const FOSSIL_FRACTION: f64 = 0.80;    // Share of energy from fossil fuels
    pub const GTC_PER_FOSSIL_TWH: f64 = 0.0001; // ~9.7 GtC/yr at ~97,000 fossil TWh
    pub const SINK_DECAY_RATE: f64 = 0.015;   // Natural ocean + biosphere uptake rate (yr^-1 of excess > 590 GtC)
    pub const DICE_DAMAGE_COEFF: f64 = 0.00227; // Nordhaus quadratic damage coefficient

    pub fn init(initial_carbon_gtc: f64, initial_temp: f64) ClimateEngine {
        const safe_c = @max(PREINDUSTRIAL_GTC, sanitizeNonNegative(initial_carbon_gtc));
        const safe_t = if (std.math.isNan(initial_temp) or std.math.isInf(initial_temp)) 0.0 else initial_temp;
        return .{
            .state = .{
                .atmospheric_carbon_gtc = safe_c,
                .temperature_anomaly = safe_t,
            },
        };
    }

    /// Advance carbon stock, natural ocean/biosphere uptake, warming, and DICE damage by `dt` years.
    pub fn step(self: *@This(), total_energy_twh: f64, dt: f64) ClimateOutput {
        const safe_energy = sanitizeNonNegative(total_energy_twh);
        const safe_dt = sanitizeNonNegative(dt);

        const fossil_twh = safe_energy * FOSSIL_FRACTION;
        const emissions = fossil_twh * GTC_PER_FOSSIL_TWH;

        // Natural ocean/biosphere carbon sink absorbs excess carbon above pre-industrial equilibrium
        const current_c = @max(PREINDUSTRIAL_GTC, sanitizeNonNegative(self.state.atmospheric_carbon_gtc));
        const excess_c = @max(0.0, current_c - PREINDUSTRIAL_GTC);
        const sink = excess_c * SINK_DECAY_RATE;

        const next_c = @max(PREINDUSTRIAL_GTC, current_c + safe_dt * (emissions - sink));
        const temp = CLIMATE_SENSITIVITY * @log2(@max(1.0, next_c / REF_2025_GTC));

        // DICE quadratic damage function: D(T) = 1 - 1 / (1 + 0.00227 * T^2), clamped to [0, 0.95]
        const raw_damage = 1.0 - (1.0 / (1.0 + DICE_DAMAGE_COEFF * temp * temp));
        const damage = @max(0.0, @min(0.95, raw_damage));

        self.state.atmospheric_carbon_gtc = next_c;
        self.state.temperature_anomaly = temp;

        return .{
            .atmospheric_carbon_gtc = next_c,
            .temperature_anomaly = temp,
            .emissions_gtc = emissions,
            .carbon_sink_gtc = sink,
            .damage_fraction = damage,
        };
    }
};

// ============================================================================
// EMBEDDED UNIT TESTS
// ============================================================================

test "ClimateEngine: zero emissions decays smoothly toward pre-industrial equilibrium" {
    var clim = ClimateEngine.init(1000.0, 1.0);
    const start_c = clim.state.atmospheric_carbon_gtc;

    for (0..50) |_| {
        const out = clim.step(0.0, 1.0);
        try std.testing.expect(out.carbon_sink_gtc > 0.0);
        try std.testing.expect(out.atmospheric_carbon_gtc >= ClimateEngine.PREINDUSTRIAL_GTC);
    }

    // Carbon must decline meaningfully under zero emissions (unlike sink-less monotonic accumulation)
    try std.testing.expect(clim.state.atmospheric_carbon_gtc < start_c - 150.0);
    try std.testing.expect(clim.state.atmospheric_carbon_gtc > ClimateEngine.PREINDUSTRIAL_GTC);
}

test "ClimateEngine: high fossil energy warms logarithmically with bounded DICE damage" {
    var clim = ClimateEngine.init(800.0, 0.0);
    for (0..50) |_| {
        const out = clim.step(120_000.0, 1.0);
        try std.testing.expect(!std.math.isNan(out.temperature_anomaly));
        try std.testing.expect(out.damage_fraction >= 0.0 and out.damage_fraction <= 0.95);
    }
    try std.testing.expect(clim.state.atmospheric_carbon_gtc > 950.0);
    try std.testing.expect(clim.state.temperature_anomaly > 0.5);
}

test "ClimateEngine: adversarial NaN/Inf/negative inputs stay finite" {
    var clim = ClimateEngine.init(800.0, 0.0);
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);

    const o1 = clim.step(nan, 1.0);
    try std.testing.expect(!std.math.isNan(o1.atmospheric_carbon_gtc));
    try std.testing.expect(!std.math.isNan(o1.damage_fraction));

    const o2 = clim.step(inf, -2.0);
    try std.testing.expect(!std.math.isInf(o2.atmospheric_carbon_gtc));
    try std.testing.expect(!std.math.isNan(o2.temperature_anomaly));
}
