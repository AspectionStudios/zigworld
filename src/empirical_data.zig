const std = @import("std");

/// Embedded curated empirical ground truth (same UN WPP2024 / World Bank / FAO / Mauna Loa
/// sources as `pyworld4/data/`, enabling zero-dependency, apples-to-apples backtesting).
const WPP_5YR_CSV = @embedFile("data/wpp2024_world_5yr_sex.csv");
const EMPIRICAL_CSV = @embedFile("data/empirical_world_1960_2026.csv");

pub const WPP_START_YEAR: u16 = 1950;
pub const WPP_END_YEAR: u16 = 2030;
pub const WPP_NUM_YEARS: usize = (WPP_END_YEAR - WPP_START_YEAR) + 1; // 81 years

pub const EMP_START_YEAR: u16 = 1960;
pub const EMP_END_YEAR: u16 = 2026;
pub const EMP_NUM_YEARS: usize = (EMP_END_YEAR - EMP_START_YEAR) + 1; // 67 years

pub const CohortBuckets = struct {
    p1: f64, // 0..14
    p2: f64, // 15..44
    p3: f64, // 45..64
    p4: f64, // 65..103+
    total: f64,
};

pub const WppPyramid = struct {
    males: [104]f64,
    females: [104]f64,

    pub fn buckets(self: *const WppPyramid) CohortBuckets {
        return aggregateBuckets(&self.males, &self.females);
    }
};

pub fn aggregateBuckets(males: *const [104]f64, females: *const [104]f64) CohortBuckets {
    var p1: f64 = 0.0;
    var p2: f64 = 0.0;
    var p3: f64 = 0.0;
    var p4: f64 = 0.0;
    for (0..15) |a| p1 += males[a] + females[a];
    for (15..45) |a| p2 += males[a] + females[a];
    for (45..65) |a| p3 += males[a] + females[a];
    for (65..104) |a| p4 += males[a] + females[a];
    return .{
        .p1 = p1,
        .p2 = p2,
        .p3 = p3,
        .p4 = p4,
        .total = p1 + p2 + p3 + p4,
    };
}

pub const EmpiricalRow = struct {
    year: u16,
    pop: f64,
    p1: f64,
    p2: f64,
    p3: f64,
    p4: f64,
    cbr: f64,
    cdr: f64,
    le: f64,
    io_const: f64,
    so_const: f64,
    fpc_kcal: f64,
    co2_above_280: f64,
    fossil_twh: f64,
};

/// Exact mass-preserving Fritsch-Carlson Monotone Cubic Hermite (PCHIP) disaggregation
/// from 21 five-year UN WPP2024 brackets (0-4, 5-9, ..., 95-99, 100+) into 104 single-year
/// cohorts (0..103+).
///
/// Guarantees:
/// 1. Every single-year cohort is strictly >= 0.0 (monotone cumulative spline never oscillates).
/// 2. Every 5-year bracket sum equals the exact UN WPP2024 bracket count to machine precision,
///    preserving p1 (0-14), p2 (15-44), p3 (45-64), and p4 (65+) exactly.
pub fn disaggregate5YrTo104(groups_21: [21]f64) [104]f64 {
    var out = [_]f64{0.0} ** 104;

    // Build cumulative knot values F[0..20] at ages 0, 5, 10, ..., 100
    var F: [21]f64 = undefined;
    F[0] = 0.0;
    for (0..20) |k| {
        F[k + 1] = F[k] + @max(0.0, groups_21[k]);
    }

    // Secant slopes delta[k] = (F[k+1] - F[k]) / 5.0 = groups_21[k] / 5.0
    var delta: [20]f64 = undefined;
    for (0..20) |k| {
        delta[k] = @max(0.0, groups_21[k]) / 5.0;
    }

    // Fritsch-Carlson monotone Hermite knot derivatives d[0..20]
    var d: [21]f64 = undefined;
    d[0] = delta[0];
    d[20] = delta[19];
    for (1..20) |k| {
        if (delta[k - 1] <= 0.0 or delta[k] <= 0.0) {
            d[k] = 0.0;
        } else {
            // Harmonic mean guarantees monotonicity on uniform spacing h = 5.0
            d[k] = (2.0 * delta[k - 1] * delta[k]) / (delta[k - 1] + delta[k]);
        }
    }
    // Enforce Fritsch-Carlson overshoot cap: d[k] <= 3 * delta[k] and d[k+1] <= 3 * delta[k]
    for (0..20) |k| {
        if (delta[k] <= 0.0) {
            d[k] = 0.0;
            d[k + 1] = 0.0;
        } else {
            const a = d[k] / delta[k];
            const b = d[k + 1] / delta[k];
            const r2 = a * a + b * b;
            if (r2 > 9.0) {
                const tau = 3.0 / @sqrt(r2);
                d[k] = tau * a * delta[k];
                d[k + 1] = tau * b * delta[k];
            }
        }
    }

    // Evaluate F(a) via cubic Hermite on each [5k, 5k+5] and take exact first differences F(a+1) - F(a)
    for (0..20) |k| {
        const y0 = F[k];
        const y1 = F[k + 1];
        const m0 = d[k] * 5.0;
        const m1 = d[k + 1] * 5.0;

        var prev_val = y0;
        for (1..6) |step| {
            const val = if (step == 5) y1 else blk: {
                const t = @as(f64, @floatFromInt(step)) / 5.0;
                const t2 = t * t;
                const t3 = t2 * t;
                const h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                const h10 = t3 - 2.0 * t2 + t;
                const h01 = -2.0 * t3 + 3.0 * t2;
                const h11 = t3 - t2;
                break :blk h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;
            };
            out[k * 5 + (step - 1)] = @max(0.0, val - prev_val);
            prev_val = val;
        }
    }

    // Distribute open 100+ bracket (groups_21[20]) cleanly across ages 100, 101, 102, 103+
    const p100_plus = @max(0.0, groups_21[20]);
    const tail_weights = [4]f64{ 0.42, 0.27, 0.17, 0.14 }; // sum == 1.00
    for (0..4) |j| {
        out[100 + j] = p100_plus * tail_weights[j];
    }

    return out;
}

fn parseFloatOrNan(token: []const u8) f64 {
    const trimmed = std.mem.trim(u8, token, " \t\r\n");
    if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "nan")) {
        return std.math.nan(f64);
    }
    return std.fmt.parseFloat(f64, trimmed) catch std.math.nan(f64);
}

pub const EmpiricalDataset = struct {
    pyramids: [WPP_NUM_YEARS]WppPyramid, // indexed by (year - 1950)
    rows: [EMP_NUM_YEARS]EmpiricalRow,   // indexed by (year - 1960)

    /// Load and disaggregate all embedded UN WPP2024 pyramids (1950..2030) and empirical
    /// annual time series (1960..2026) directly on heap (returns caller-owned pointer).
    pub fn load(allocator: std.mem.Allocator) !*EmpiricalDataset {
        const ds = try allocator.create(EmpiricalDataset);
        errdefer allocator.destroy(ds);

        var raw_m: [WPP_NUM_YEARS][21]f64 = [_][21]f64{[_]f64{0.0} ** 21} ** WPP_NUM_YEARS;
        var raw_f: [WPP_NUM_YEARS][21]f64 = [_][21]f64{[_]f64{0.0} ** 21} ** WPP_NUM_YEARS;

        // 1. Parse UN WPP2024 5-year-by-sex table (values in thousands -> multiply by 1000.0)
        var wpp_lines = std.mem.splitScalar(u8, WPP_5YR_CSV, '\n');
        _ = wpp_lines.next(); // skip header
        while (wpp_lines.next()) |raw_line| {
            const line = std.mem.trimRight(u8, raw_line, "\r\n");
            if (line.len == 0) continue;
            var it = std.mem.splitScalar(u8, line, ',');
            const yr_s = it.next() orelse continue;
            const age_s = it.next() orelse continue;
            _ = it.next() orelse continue; // AgeGrpSpan
            const pm_s = it.next() orelse continue;
            const pf_s = it.next() orelse continue;

            const yr = std.fmt.parseInt(u16, yr_s, 10) catch continue;
            if (yr < WPP_START_YEAR or yr > WPP_END_YEAR) continue;
            const age_start = std.fmt.parseInt(usize, age_s, 10) catch continue;
            const grp_idx = age_start / 5;
            if (grp_idx >= 21) continue;

            const y_idx = yr - WPP_START_YEAR;
            raw_m[y_idx][grp_idx] = (std.fmt.parseFloat(f64, pm_s) catch 0.0) * 1000.0;
            raw_f[y_idx][grp_idx] = (std.fmt.parseFloat(f64, pf_s) catch 0.0) * 1000.0;
        }

        for (0..WPP_NUM_YEARS) |yi| {
            ds.pyramids[yi] = .{
                .males = disaggregate5YrTo104(raw_m[yi]),
                .females = disaggregate5YrTo104(raw_f[yi]),
            };
        }

        // 2. Parse curated 1960..2026 empirical scalar table
        for (0..EMP_NUM_YEARS) |i| {
            ds.rows[i] = .{
                .year = @intCast(EMP_START_YEAR + i),
                .pop = std.math.nan(f64),
                .p1 = std.math.nan(f64),
                .p2 = std.math.nan(f64),
                .p3 = std.math.nan(f64),
                .p4 = std.math.nan(f64),
                .cbr = std.math.nan(f64),
                .cdr = std.math.nan(f64),
                .le = std.math.nan(f64),
                .io_const = std.math.nan(f64),
                .so_const = std.math.nan(f64),
                .fpc_kcal = std.math.nan(f64),
                .co2_above_280 = std.math.nan(f64),
                .fossil_twh = std.math.nan(f64),
            };
        }

        var emp_lines = std.mem.splitScalar(u8, EMPIRICAL_CSV, '\n');
        _ = emp_lines.next(); // skip header
        while (emp_lines.next()) |raw_line| {
            const line = std.mem.trimRight(u8, raw_line, "\r\n");
            if (line.len == 0) continue;
            var it = std.mem.splitScalar(u8, line, ',');
            const yr = std.fmt.parseInt(u16, it.next() orelse continue, 10) catch continue;
            if (yr < EMP_START_YEAR or yr > EMP_END_YEAR) continue;
            const idx = yr - EMP_START_YEAR;
            ds.rows[idx] = .{
                .year = yr,
                .pop = parseFloatOrNan(it.next() orelse ""),
                .p1 = parseFloatOrNan(it.next() orelse ""),
                .p2 = parseFloatOrNan(it.next() orelse ""),
                .p3 = parseFloatOrNan(it.next() orelse ""),
                .p4 = parseFloatOrNan(it.next() orelse ""),
                .cbr = parseFloatOrNan(it.next() orelse ""),
                .cdr = parseFloatOrNan(it.next() orelse ""),
                .le = parseFloatOrNan(it.next() orelse ""),
                .io_const = parseFloatOrNan(it.next() orelse ""),
                .so_const = parseFloatOrNan(it.next() orelse ""),
                .fpc_kcal = parseFloatOrNan(it.next() orelse ""),
                .co2_above_280 = parseFloatOrNan(it.next() orelse ""),
                .fossil_twh = parseFloatOrNan(it.next() orelse ""),
            };
        }

        return ds;
    }

    pub fn deinit(self: *EmpiricalDataset, allocator: std.mem.Allocator) void {
        allocator.destroy(self);
    }

    pub fn pyramid(self: *const EmpiricalDataset, year: u16) *const WppPyramid {
        std.debug.assert(year >= WPP_START_YEAR and year <= WPP_END_YEAR);
        return &self.pyramids[year - WPP_START_YEAR];
    }

    pub fn row(self: *const EmpiricalDataset, year: u16) *const EmpiricalRow {
        std.debug.assert(year >= EMP_START_YEAR and year <= EMP_END_YEAR);
        return &self.rows[year - EMP_START_YEAR];
    }
};

// ============================================================================
// EMBEDDED UNIT TESTS
// ============================================================================

test "empirical_data: PCHIP disaggregation preserves exact UN WPP2024 4-bucket & total mass across 1960..2026" {
    const ds = try EmpiricalDataset.load(std.testing.allocator);
    defer ds.deinit(std.testing.allocator);

    for (1960..2027) |y_usize| {
        const y: u16 = @intCast(y_usize);
        const pyr = ds.pyramid(y);
        const r = ds.row(y);
        const b = pyr.buckets();

        // Non-negativity across all 104 single-year cohorts for both sexes
        for (0..104) |a| {
            try std.testing.expect(pyr.males[a] >= 0.0 and !std.math.isNan(pyr.males[a]));
            try std.testing.expect(pyr.females[a] >= 0.0 and !std.math.isNan(pyr.females[a]));
        }

        // Exact mass match against pyworld4/data/cohorts.csv (< 0.01% rounding tolerance)
        try std.testing.expect(@abs(b.p1 - r.p1) / r.p1 < 1e-4);
        try std.testing.expect(@abs(b.p2 - r.p2) / r.p2 < 1e-4);
        try std.testing.expect(@abs(b.p3 - r.p3) / r.p3 < 1e-4);
        try std.testing.expect(@abs(b.p4 - r.p4) / r.p4 < 1e-4);
        try std.testing.expect(@abs(b.total - r.pop) / r.pop < 1e-4);
    }

    // Spot check UN WPP2024 2026 projection benchmark
    const r2026 = ds.row(2026);
    try std.testing.expectApproxEqRel(@as(f64, 8_300_678_395.0), r2026.pop, 1e-6);
    try std.testing.expectApproxEqRel(@as(f64, 880_195_698.0), r2026.p4, 1e-6);
}
