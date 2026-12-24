const std = @import("std");

/// Zero-overhead typed monetary & biophysical unit boundary for PyWorld5 (Zigworld).
///
/// Why this exists (retrocausal finding):
/// - EconomyEngine & World Bank ingestion operate in nominal 2025 USD Trillions (~$37T).
/// - World3 biophysical lookup tables — PCRUM(IOPC), LYMC(AIPH), PPGAO(AIPH),
///   INITIAL_AGRICULTURAL_INPUTS ($5B), and MIN_AGRICULTURAL_INPUTS ($100M) — are all
///   calibrated in 1968 real-output USD (~9x smaller per unit than 2025 nominal USD).
/// - Passing raw Trillions (~37.1) collapses PCRUM -> 0 and starves agriculture at $100M.
/// - Passing raw 2025 USD saturates PCRUM=7.0 and compresses resource depletion into ~15 yrs.
/// - Half-deflating only Resources while leaving Agriculture in 2025 USD creates an internal
///   monetary arbitrage loop (AIPH -> $8,195/ha -> PPOLX -> 511 -> 99.5% extinction).
///
/// Converting atomically via `toBiophysicalInputs` enforces dimensional consistency across
/// Resources, Agriculture, and Pollution at zero runtime overhead (single-field f64 PODs).

pub const TRILLION: f64 = 1_000_000_000_000.0;

pub const UsdTrillions = struct {
    value: f64,

    pub inline fn init(v: f64) UsdTrillions {
        return .{ .value = sanitizeNonNegative(v) };
    }

    pub inline fn toNominalUsd(self: UsdTrillions) UsdNominal {
        return .{ .value = sanitizeNonNegative(self.value) * TRILLION };
    }
};

pub const UsdNominal = struct {
    value: f64,

    pub inline fn init(v: f64) UsdNominal {
        return .{ .value = sanitizeNonNegative(v) };
    }

    pub inline fn toWorld3Real(self: UsdNominal, scale: MonetaryScale) World3RealUsd {
        const deflator = scale.safeDeflator();
        return .{ .value = sanitizeNonNegative(self.value) / deflator };
    }
};

pub const World3RealUsd = struct {
    value: f64,

    pub inline fn init(v: f64) World3RealUsd {
        return .{ .value = sanitizeNonNegative(v) };
    }
};

pub const MonetaryScale = struct {
    /// Nominal-USD-per-World3-1968-USD CPI deflator (1.0 for 1968 USD, ~9.0 for 2025 USD).
    cpi_deflator: f64,

    pub const WORLD3_1968 = MonetaryScale{ .cpi_deflator = 1.0 };
    pub const MODERN_2025 = MonetaryScale{ .cpi_deflator = 9.0 };

    pub inline fn safeDeflator(self: MonetaryScale) f64 {
        if (std.math.isNan(self.cpi_deflator) or std.math.isInf(self.cpi_deflator) or self.cpi_deflator <= 1.0e-12) {
            return 1.0;
        }
        return self.cpi_deflator;
    }
};

/// Atomic cross-sector biophysical inputs derived from macro industrial output.
/// Guarantees Resources (IOPC) and Agriculture (IO) share the exact same real-unit basis.
pub const BiophysicalMacroInputs = struct {
    io_nominal_usd: UsdNominal,
    iopc_nominal_usd: UsdNominal,
    io_w3_usd: World3RealUsd,
    iopc_w3_usd: World3RealUsd,
};

pub inline fn sanitizeNonNegative(val: f64) f64 {
    if (std.math.isNan(val) or std.math.isInf(val)) return 0.0;
    return @max(0.0, val);
}

pub inline fn toBiophysicalInputs(
    io_trillions: UsdTrillions,
    total_pop: f64,
    scale: MonetaryScale,
) BiophysicalMacroInputs {
    const safe_pop = @max(1.0, sanitizeNonNegative(total_pop));
    const io_nom = io_trillions.toNominalUsd();
    const io_w3 = io_nom.toWorld3Real(scale);
    return .{
        .io_nominal_usd = io_nom,
        .iopc_nominal_usd = UsdNominal.init(io_nom.value / safe_pop),
        .io_w3_usd = io_w3,
        .iopc_w3_usd = World3RealUsd.init(io_w3.value / safe_pop),
    };
}

// ============================================================================
// EMBEDDED UNIT TESTS
// ============================================================================

test "units: zero-overhead POD sizes" {
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(UsdTrillions));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(UsdNominal));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(World3RealUsd));
}

test "units: atomic 2025-to-World3 conversion maintains cross-sector consistency" {
    const io_t = UsdTrillions.init(36.0); // $36T nominal 2025 USD
    const pop: f64 = 8.0e9;
    const bio = toBiophysicalInputs(io_t, pop, MonetaryScale.MODERN_2025);

    try std.testing.expectApproxEqAbs(@as(f64, 36.0e12), bio.io_nominal_usd.value, 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 4500.0), bio.iopc_nominal_usd.value, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0e12), bio.io_w3_usd.value, 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 500.0), bio.iopc_w3_usd.value, 1e-6);

    // Dimensional conservation: io_w3 / pop == iopc_w3
    try std.testing.expectApproxEqAbs(bio.io_w3_usd.value / pop, bio.iopc_w3_usd.value, 1e-9);
}

test "units: 1968 scale is identity on nominal USD" {
    const bio = toBiophysicalInputs(UsdTrillions.init(1.6), 4.0e9, MonetaryScale.WORLD3_1968);
    try std.testing.expectApproxEqAbs(@as(f64, 1.6e12), bio.io_w3_usd.value, 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 400.0), bio.iopc_w3_usd.value, 1e-6);
}

test "units: adversarial inputs (NaN, Inf, negative, zero pop/deflator)" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);

    const b1 = toBiophysicalInputs(UsdTrillions.init(nan), 8.0e9, MonetaryScale.MODERN_2025);
    try std.testing.expectEqual(@as(f64, 0.0), b1.io_w3_usd.value);
    try std.testing.expectEqual(@as(f64, 0.0), b1.iopc_w3_usd.value);

    const b2 = toBiophysicalInputs(UsdTrillions.init(inf), 0.0, .{ .cpi_deflator = -5.0 });
    try std.testing.expect(!std.math.isNan(b2.io_w3_usd.value));
    try std.testing.expect(!std.math.isInf(b2.iopc_w3_usd.value));

    const b3 = toBiophysicalInputs(UsdTrillions.init(-100.0), -50.0, .{ .cpi_deflator = 0.0 });
    try std.testing.expectEqual(@as(f64, 0.0), b3.io_w3_usd.value);
    try std.testing.expectEqual(@as(f64, 0.0), b3.iopc_w3_usd.value);
}
