const std = @import("std");

pub const EconomyState = struct {
    industrial_capital: f64,
    service_capital: f64,
};

pub const EconomyCurves = struct {
    labor_participation: [104]f64,
    energy_demand_profile: [104]f64,
};

pub const EconomyEngine = struct {
    state: EconomyState,

    // World3 capital lifetime and allocation constants
    pub const ALIC: f64 = 14.0; // Average lifetime of industrial capital (years)
    pub const ALSC: f64 = 20.0; // Average lifetime of service capital (years)
    pub const FIOAC: f64 = 0.55; // Fraction of industrial output allocated to consumption
    pub const FIOAS: f64 = 0.18; // Fraction of industrial output allocated to services capital

    pub fn step(self: *@This(), males: *const [104]f64, females: *const [104]f64, curves: *const EconomyCurves) struct {
        industrial_output: f64,
        services_output: f64,
        energy_twh: f64,
    } {
        var total_labor: f64 = 0;
        var total_energy: f64 = 0;

        for (0..104) |age| {
            const cohort_pop = males[age] + females[age];
            total_labor += cohort_pop * curves.labor_participation[age];
            total_energy += cohort_pop * curves.energy_demand_profile[age];
        }

        // Apply labor to capital to get real-world calibrated outputs
        // (Dividing by 1 billion to scale labor to billions of workers)
        // With 8B pop distributed evenly, the Gaussian labor curve integral yields ~2.27B effective full-time workers.
        // 2.275B * 105T capital * 0.13184 = $31.5T Industrial
        // 2.275B * 128T capital * 0.22111 = $64.4T Services
        const industrial_output = (self.state.industrial_capital * 0.13184) * (total_labor / 1_000_000_000.0);
        const services_output = (self.state.service_capital * 0.22111) * (total_labor / 1_000_000_000.0);

        return .{
            .industrial_output = industrial_output,
            .services_output = services_output,
            .energy_twh = total_energy,
        };
    }

    /// Update industrial and service capital stocks (in USD Trillions) with World3 investment,
    /// FIOAA agricultural capital diversion, and ALIC/ALSC depreciation.
    /// Preserves EconomyState's 2-field POD layout.
    pub fn updateCapital(self: *@This(), industrial_output_trillions: f64, fioaa: f64, dt: f64) void {
        const safe_io = if (std.math.isNan(industrial_output_trillions) or std.math.isInf(industrial_output_trillions))
            0.0
        else
            @max(0.0, industrial_output_trillions);
        const safe_fioaa = if (std.math.isNan(fioaa) or std.math.isInf(fioaa))
            0.0
        else
            @max(0.0, @min(0.45, fioaa));
        const safe_dt = if (std.math.isNan(dt) or std.math.isInf(dt)) 0.0 else @max(0.0, dt);

        const current_ic = @max(0.0, self.state.industrial_capital);
        const current_sc = @max(0.0, self.state.service_capital);

        // Residual industrial reinvestment after consumption (FIOAC), services (FIOAS), and agriculture (FIOAA)
        const fioai = @max(0.0, 1.0 - FIOAC - FIOAS - safe_fioaa);
        const icir = safe_io * fioai;
        const icdr = current_ic / ALIC;
        self.state.industrial_capital = @max(0.0, current_ic + safe_dt * (icir - icdr));

        // Service capital investment & depreciation
        const scir = safe_io * FIOAS;
        const scdr = current_sc / ALSC;
        self.state.service_capital = @max(0.0, current_sc + safe_dt * (scir - scdr));
    }
};

pub fn generateDefaultCurves() EconomyCurves {
    var curves = EconomyCurves{
        .labor_participation = [_]f64{0.0} ** 104,
        .energy_demand_profile = [_]f64{0.0} ** 104,
    };

    for (0..104) |age| {
        const a: f64 = @floatFromInt(age);

        // 1. Labor Participation Curve (Gaussian bell curve peaking at age 45)
        if (age >= 18 and age <= 75) {
            const z = (a - 45.0) / 12.0;
            curves.labor_participation[age] = std.math.exp(-0.5 * z * z);
        }

        // 2. Energy Demand Profile (TWh per individual)
        if (age < 15) {
            curves.energy_demand_profile[age] = 0.5 * (a / 15.0);
        } else if (age <= 80) {
            curves.energy_demand_profile[age] = 1.0;
        } else {
            const drop = (a - 80.0) / 24.0;
            curves.energy_demand_profile[age] = @max(0.5, 1.0 - (drop * 0.5));
        }

        // Scale energy demand to hit the Tribunal's ~116,600 TWh when applied to 8 billion people
        // True multiplier based on the integral of the profile is ~17.473 TWh per 1M people
        curves.energy_demand_profile[age] *= (17.473 / 1_000_000.0);
    }

    return curves;
}

test "EconomyEngine: updateCapital reflects FIOAA diversion and ALIC/ALSC depreciation" {
    var econ_normal = EconomyEngine{ .state = .{ .industrial_capital = 100.0, .service_capital = 120.0 } };
    var econ_famine = EconomyEngine{ .state = .{ .industrial_capital = 100.0, .service_capital = 120.0 } };

    // Under normal FIOAA = 0.05, industrial reinvestment outpaces depreciation
    econ_normal.updateCapital(40.0, 0.05, 1.0);
    // Under famine FIOAA = 0.35, agriculture diverts capital so industrial capital contracts
    econ_famine.updateCapital(40.0, 0.35, 1.0);

    try std.testing.expect(econ_normal.state.industrial_capital > 100.0);
    try std.testing.expect(econ_famine.state.industrial_capital < 100.0);
    try std.testing.expect(econ_normal.state.service_capital > 120.0);

    // Zero output causes clean depreciation without negative values or NaN
    var econ_zero = EconomyEngine{ .state = .{ .industrial_capital = 10.0, .service_capital = 10.0 } };
    for (0..100) |_| econ_zero.updateCapital(0.0, 0.10, 1.0);
    try std.testing.expect(econ_zero.state.industrial_capital >= 0.0 and econ_zero.state.industrial_capital < 1.0);
    try std.testing.expect(econ_zero.state.service_capital >= 0.0 and econ_zero.state.service_capital < 1.0);
}

test "EconomyEngine: Year-0 standalone calibration matches $31.50T IO and $64.40T SO within 2%" {
    const calib = @import("calibration.zig").calib;
    const curves = generateDefaultCurves();
    var econ = EconomyEngine{
        .state = .{
            .industrial_capital = calib.industrial_capital,
            .service_capital = calib.service_capital,
        },
    };
    const out = econ.step(&calib.init_m, &calib.init_f, &curves);

    const target_io: f64 = 31.50;
    const target_so: f64 = 64.40;
    const io_rel_err = @abs(out.industrial_output - target_io) / target_io;
    const so_rel_err = @abs(out.services_output - target_so) / target_so;

    try std.testing.expect(std.math.isFinite(out.industrial_output));
    try std.testing.expect(std.math.isFinite(out.services_output));
    try std.testing.expect(std.math.isFinite(out.energy_twh));
    try std.testing.expect(io_rel_err < 0.02);
    try std.testing.expect(so_rel_err < 0.02);
}
