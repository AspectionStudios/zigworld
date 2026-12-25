const std = @import("std");

pub const NUM_HOUSEHOLDS: usize = 10_000_000;
const V_LEN: usize = 16;
const Vec = @Vector(V_LEN, f32);

/// Optional external Metal GPU bridge (only referenced when `enable_metal_gpu` is true
/// and linked with a macOS Objective-C/Swift Metal shim).
const MetalBridge = struct {
    extern "C" fn run_agents_metal(
        x_pos: [*]f32,
        y_pos: [*]f32,
        vuln: [*]const f32,
        temp_anomaly: f32,
        count: u32,
    ) void;
};

/// Compile-time toggle: defaults to false (cross-platform SIMD CPU spatial migration).
/// A root module may expose `pub const enable_metal_gpu = true;` when linking Metal on macOS.
const use_metal_gpu: bool = if (@hasDecl(@import("root"), "enable_metal_gpu"))
    @import("root").enable_metal_gpu
else
    false;

/// Parameterized Struct-of-Arrays (SoA) spatial household ECS.
/// `count` must be a multiple of V_LEN (16) for remainder-free SIMD execution.
pub fn AgentSystemSized(comptime count: usize) type {
    comptime {
        if (count == 0 or count % V_LEN != 0) {
            @compileError("AgentSystemSized count must be a positive multiple of 16");
        }
    }

    return struct {
        const Self = @This();
        pub const COUNT: usize = count;

        age: [count]f32 align(64),
        employed: [count]f32 align(64), // 1.0 for employed, 0.0 for unemployed
        energy_consumed: [count]f32 align(64),
        savings: [count]f32 align(64),
        vulnerability: [count]f32 align(64),
        x_pos: [count]f32 align(64),
        y_pos: [count]f32 align(64),

        /// Heap-allocate the SoA buffer (safe for large counts like 10M = ~280 MB).
        /// Always pair with `deinit()`.
        pub fn initHeap() !*Self {
            const system = try std.heap.page_allocator.create(Self);
            system.reset();
            return system;
        }

        pub fn deinit(self: *Self) void {
            std.heap.page_allocator.destroy(self);
        }

        pub fn reset(self: *Self) void {
            @memset(&self.employed, 1.0);
            @memset(&self.energy_consumed, 0.0);
            @memset(&self.savings, 100.0);

            const denom: f32 = @floatFromInt(count);
            for (0..count) |i| {
                self.vulnerability[i] = @as(f32, @floatFromInt(i)) / denom;
                self.age[i] = @as(f32, @floatFromInt(i % 80)) + 18.0;
                self.x_pos[i] = @as(f32, @floatFromInt(i % 100));
                self.y_pos[i] = @as(f32, @floatFromInt((i / 100) % 100));
            }
        }

        inline fn sanitizeUnemploymentMultiplier(v: f64) f64 {
            if (!std.math.isFinite(v)) return 1.0;
            return @max(0.0, @min(1.0e6, v));
        }

        inline fn sanitizeEnergyPerCapita(v: f64) f64 {
            if (!std.math.isFinite(v)) return 0.0;
            // Clamp below 1e30 so `1.2 * safe_e * V_LEN` never overflows f32 (~3.4e38).
            return @max(0.0, @min(1.0e30, v));
        }

        inline fn sanitizeTemperatureAnomaly(v: f64) f64 {
            if (!std.math.isFinite(v)) return 0.0;
            return @max(-1000.0, @min(1000.0, v));
        }

        inline fn migrateScalar(self: *Self, idx: usize, safe_temp: f32) void {
            const x = self.x_pos[idx];
            const y = self.y_pos[idx];
            const vul = self.vulnerability[idx];
            const y_gt_50 = y > 50.0;
            const dist_eq = if (y_gt_50) y - 50.0 else 50.0 - y;
            const norm_dist = dist_eq / 50.0;
            const local_temp = safe_temp * (1.0 - norm_dist);
            const migration_step = local_temp * 2.0;
            const direction: f32 = if (y_gt_50) 1.0 else -1.0;

            self.y_pos[idx] = @max(@as(f32, 0.0), @min(@as(f32, 100.0), y + direction * migration_step));
            self.x_pos[idx] = @max(@as(f32, 0.0), @min(@as(f32, 100.0), x + (vul - 0.5) * 2.0));
        }

        /// Cross-platform SIMD spatial climate migration kernel matching `src/agents.metal`
        /// over any clamped household range `[start .. min(count, start + len))`.
        /// Aligned 16-household blocks execute via 16-wide SIMD; leading/trailing unaligned elements
        /// execute via an exact scalar mirror so callers can partition arbitrarily without boundary corruption.
        pub fn stepSpatialMigrationCpuRange(self: *Self, start: usize, len: usize, temp_anomaly: f32) void {
            const safe_start: usize = @min(count, start);
            const safe_len: usize = @min(len, count - safe_start);
            if (safe_len == 0) return;
            const end: usize = safe_start + safe_len;

            const safe_temp: f32 = if (!std.math.isFinite(temp_anomaly))
                0.0
            else
                @max(-1000.0, @min(1000.0, temp_anomaly));

            const simd_start: usize = @min(end, ((safe_start + V_LEN - 1) / V_LEN) * V_LEN);
            const simd_end: usize = if (end > simd_start) simd_start + ((end - simd_start) / V_LEN) * V_LEN else simd_start;

            var i: usize = safe_start;
            while (i < simd_start) : (i += 1) {
                self.migrateScalar(i, safe_temp);
            }

            if (simd_start < simd_end) {
                const zero: Vec = @splat(0.0);
                const half: Vec = @splat(0.5);
                const one: Vec = @splat(1.0);
                const neg_one: Vec = @splat(-1.0);
                const fifty: Vec = @splat(50.0);
                const hundred: Vec = @splat(100.0);
                const mig_rate: Vec = @splat(2.0);
                const temp_splat: Vec = @splat(safe_temp);

                while (i < simd_end) : (i += V_LEN) {
                    var x: Vec = self.x_pos[i..][0..V_LEN].*;
                    var y: Vec = self.y_pos[i..][0..V_LEN].*;
                    const vul: Vec = self.vulnerability[i..][0..V_LEN].*;

                    // Equator is at Y=50; poleward migration scales with local warming
                    const y_gt_50 = y > fifty;
                    const dist_eq = @select(f32, y_gt_50, y - fifty, fifty - y);
                    const norm_dist = dist_eq / fifty;
                    const local_temp = temp_splat * (one - norm_dist);
                    const migration_step = local_temp * mig_rate;
                    const direction = @select(f32, y_gt_50, one, neg_one);

                    y = @max(zero, @min(hundred, y + direction * migration_step));
                    x = @max(zero, @min(hundred, x + (vul - half) * mig_rate));

                    self.x_pos[i..][0..V_LEN].* = x;
                    self.y_pos[i..][0..V_LEN].* = y;
                }
            }

            while (i < end) : (i += 1) {
                self.migrateScalar(i, safe_temp);
            }
        }

        /// Cross-platform SIMD spatial climate migration kernel matching `src/agents.metal`.
        pub fn stepSpatialMigrationCpu(self: *Self, temp_anomaly: f32) void {
            self.stepSpatialMigrationCpuRange(0, count, temp_anomaly);
        }

        pub const StepResult = struct {
            total_energy: f64,
            total_savings: f64,
        };

        inline fn stepHouseholdScalar(
            self: *Self,
            idx: usize,
            u_mult_f32: f32,
            emp_e_f32: f32,
            unemp_e_f32: f32,
            temp_f32: f32,
            total_energy_sum: *f64,
            total_savings_sum: *f64,
        ) void {
            const vul = self.vulnerability[idx];
            const age_v = self.age[idx];
            var sav = self.savings[idx];
            const y_v = self.y_pos[idx];

            const dist_eq = if (y_v > 50.0) y_v - 50.0 else 50.0 - y_v;
            const norm_dist = dist_eq / 50.0;
            const local_temp = temp_f32 * (1.0 - norm_dist);
            const effective_vul = vul + (local_temp * 0.1);

            const is_employed = effective_vul < u_mult_f32;
            const emp_f32: f32 = if (is_employed) 1.0 else 0.0;
            const unemp_f32: f32 = 1.0 - emp_f32;
            self.employed[idx] = emp_f32;

            const e_cons = (emp_f32 * emp_e_f32) + (unemp_f32 * unemp_e_f32);
            self.energy_consumed[idx] = e_cons;

            sav = @max(@as(f32, 0.0), sav + (emp_f32 * 10.0) - (unemp_f32 * 5.0));

            const is_old = age_v >= 100.0;
            self.age[idx] = if (is_old) 18.0 else age_v + 1.0;

            const mult: f32 = if (is_old) 0.5 else 1.0;
            sav = sav * mult;
            self.savings[idx] = sav;

            total_energy_sum.* += @as(f64, @floatCast(e_cons));
            total_savings_sum.* += @as(f64, @floatCast(sav));
        }

        /// Step any clamped household range `[start .. min(count, start + len))` forward by 1 year.
        /// Sanitizes `unemployment_multiplier`, `base_energy_per_capita`, and `temperature_anomaly`
        /// against NaN, +/-Inf, negative values, and f64->f32 overflow.
        pub inline fn stepRange(
            self: *Self,
            start: usize,
            len: usize,
            unemployment_multiplier: f64,
            base_energy_per_capita: f64,
            temperature_anomaly: f64,
        ) StepResult {
            const safe_start: usize = @min(count, start);
            const safe_len: usize = @min(len, count - safe_start);
            if (safe_len == 0) {
                return .{ .total_energy = 0.0, .total_savings = 0.0 };
            }
            const end: usize = safe_start + safe_len;

            const safe_u = sanitizeUnemploymentMultiplier(unemployment_multiplier);
            const safe_e = sanitizeEnergyPerCapita(base_energy_per_capita);
            const safe_t = sanitizeTemperatureAnomaly(temperature_anomaly);

            const temp_f32: f32 = @floatCast(safe_t);
            if ((comptime use_metal_gpu) and safe_start == 0 and safe_len == count) {
                MetalBridge.run_agents_metal(
                    @ptrCast(&self.x_pos),
                    @ptrCast(&self.y_pos),
                    @ptrCast(&self.vulnerability),
                    temp_f32,
                    @intCast(count),
                );
            } else {
                self.stepSpatialMigrationCpuRange(safe_start, safe_len, temp_f32);
            }

            const u_mult_f32: f32 = @floatCast(safe_u);
            const emp_e_f32: f32 = @floatCast(safe_e * 1.2);
            const unemp_e_f32: f32 = @floatCast(safe_e * 0.8);

            const simd_start: usize = @min(end, ((safe_start + V_LEN - 1) / V_LEN) * V_LEN);
            const simd_end: usize = if (end > simd_start) simd_start + ((end - simd_start) / V_LEN) * V_LEN else simd_start;

            var total_energy_sum: f64 = 0.0;
            var total_savings_sum: f64 = 0.0;

            var i: usize = safe_start;
            while (i < simd_start) : (i += 1) {
                self.stepHouseholdScalar(i, u_mult_f32, emp_e_f32, unemp_e_f32, temp_f32, &total_energy_sum, &total_savings_sum);
            }

            if (simd_start < simd_end) {
                const u_mult_splat: Vec = @splat(u_mult_f32);
                const emp_e: Vec = @splat(emp_e_f32);
                const unemp_e: Vec = @splat(unemp_e_f32);
                const temp_splat: Vec = @splat(temp_f32);
                const savings_add: Vec = @splat(10.0);
                const savings_sub: Vec = @splat(5.0);
                const zero: Vec = @splat(0.0);
                const one: Vec = @splat(1.0);
                const old_age: Vec = @splat(100.0);
                const reset_age: Vec = @splat(18.0);
                const half: Vec = @splat(0.5);
                const fifty: Vec = @splat(50.0);
                const temp_vul_weight: Vec = @splat(0.1);

                while (i < simd_end) : (i += V_LEN) {
                    const vul: Vec = self.vulnerability[i..][0..V_LEN].*;
                    var age_vec: Vec = self.age[i..][0..V_LEN].*;
                    var sav_vec: Vec = self.savings[i..][0..V_LEN].*;
                    const y_vec: Vec = self.y_pos[i..][0..V_LEN].*;

                    // Climate Zone calculation (0=pole, 50=equator, 100=pole)
                    const y_gt_50 = y_vec > fifty;
                    const dist_eq = @select(f32, y_gt_50, y_vec - fifty, fifty - y_vec);
                    const norm_dist = dist_eq / fifty;

                    // Local temperature damage (higher closer to equator)
                    const local_temp = temp_splat * (one - norm_dist);

                    // Economic viability (vulnerability + local temp impact)
                    const effective_vul = vul + (local_temp * temp_vul_weight);

                    // Employment status
                    const is_employed_bool = effective_vul < u_mult_splat;
                    const emp_f32: Vec = @select(f32, is_employed_bool, one, zero);
                    const unemp_f32: Vec = one - emp_f32;
                    self.employed[i..][0..V_LEN].* = emp_f32;

                    // Energy consumed
                    const e_cons = (emp_f32 * emp_e) + (unemp_f32 * unemp_e);
                    self.energy_consumed[i..][0..V_LEN].* = e_cons;

                    // Update savings
                    sav_vec = @max(zero, sav_vec + (emp_f32 * savings_add) - (unemp_f32 * savings_sub));

                    // Aging & inheritance reset
                    const is_old_bool = age_vec >= old_age;
                    const old_f32: Vec = @select(f32, is_old_bool, one, zero);
                    const not_old_f32: Vec = one - old_f32;

                    age_vec = @select(f32, is_old_bool, reset_age, age_vec + one);
                    self.age[i..][0..V_LEN].* = age_vec;

                    const mult: Vec = not_old_f32 + (old_f32 * half);
                    sav_vec = sav_vec * mult;
                    self.savings[i..][0..V_LEN].* = sav_vec;

                    // Accumulate sums safely in f64
                    total_energy_sum += @as(f64, @floatCast(@reduce(.Add, e_cons)));
                    total_savings_sum += @as(f64, @floatCast(@reduce(.Add, sav_vec)));
                }
            }

            while (i < end) : (i += 1) {
                self.stepHouseholdScalar(i, u_mult_f32, emp_e_f32, unemp_e_f32, temp_f32, &total_energy_sum, &total_savings_sum);
            }

            return .{
                .total_energy = total_energy_sum,
                .total_savings = total_savings_sum,
            };
        }

        pub inline fn step(
            self: *Self,
            unemployment_multiplier: f64,
            base_energy_per_capita: f64,
            temperature_anomaly: f64,
        ) StepResult {
            return self.stepRange(0, count, unemployment_multiplier, base_energy_per_capita, temperature_anomaly);
        }
    };
}

/// Production 10,000,000-household spatial agent system (~280 MB SoA heap allocation).
pub const AgentSystem = AgentSystemSized(NUM_HOUSEHOLDS);

// ============================================================================
// EMBEDDED UNIT TESTS (Fast 1,024-agent SoA instance)
// ============================================================================

test "AgentSystem: SIMD CPU spatial migration moves equatorial agents poleward and clamps bounds" {
    const SmallAgents = AgentSystemSized(1024);
    var sys = try SmallAgents.initHeap();
    defer sys.deinit();

    // Place agents near equator (above and below Y=50)
    for (0..SmallAgents.COUNT) |i| {
        sys.y_pos[i] = if (i % 2 == 0) 52.0 else 48.0;
        sys.x_pos[i] = 50.0;
    }

    const res = sys.step(1.0, 0.000015, 2.0);
    try std.testing.expect(res.total_energy > 0.0);
    try std.testing.expect(res.total_savings > 0.0);
    try std.testing.expect(!std.math.isNan(res.total_energy));
    try std.testing.expect(!std.math.isNan(res.total_savings));

    // Even indices (>50) moved north toward 100; odd indices (<50) moved south toward 0
    try std.testing.expect(sys.y_pos[0] > 52.0);
    try std.testing.expect(sys.y_pos[1] < 48.0);

    // Bounds check across all agents
    for (0..SmallAgents.COUNT) |i| {
        try std.testing.expect(sys.x_pos[i] >= 0.0 and sys.x_pos[i] <= 100.0);
        try std.testing.expect(sys.y_pos[i] >= 0.0 and sys.y_pos[i] <= 100.0);
        try std.testing.expect(sys.savings[i] >= 0.0);
    }
}

test "AgentSystem: adversarial NaN/Inf inputs remain finite" {
    const SmallAgents = AgentSystemSized(256);
    var sys = try SmallAgents.initHeap();
    defer sys.deinit();

    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    const res = sys.step(nan, inf, nan);
    try std.testing.expect(!std.math.isNan(res.total_energy));
    try std.testing.expect(!std.math.isInf(res.total_energy));
    try std.testing.expect(!std.math.isNan(res.total_savings));
    try std.testing.expect(!std.math.isInf(res.total_savings));
}

test "AgentSystem: poleward climate migration monotonicity (temp_anomaly = 4.0 vs 0.0)" {
    const SmallAgents = AgentSystemSized(1024);
    var sys_cool = try SmallAgents.initHeap();
    defer sys_cool.deinit();
    var sys_hot = try SmallAgents.initHeap();
    defer sys_hot.deinit();

    // Place households across interior latitudes [10..90] on both sides of equator (Y=50)
    for (0..SmallAgents.COUNT) |i| {
        const y_init: f32 = 10.0 + @as(f32, @floatFromInt(i % 81));
        sys_cool.y_pos[i] = y_init;
        sys_hot.y_pos[i] = y_init;
        sys_cool.x_pos[i] = 50.0;
        sys_hot.x_pos[i] = 50.0;
    }

    for (0..5) |_| {
        _ = sys_cool.step(1.0, 1.5e-5, 0.0);
        _ = sys_hot.step(1.0, 1.5e-5, 4.0);
    }

    var mean_dist_cool: f64 = 0.0;
    var mean_dist_hot: f64 = 0.0;
    for (0..SmallAgents.COUNT) |i| {
        const d_cool: f64 = @abs(@as(f64, sys_cool.y_pos[i]) - 50.0);
        const d_hot: f64 = @abs(@as(f64, sys_hot.y_pos[i]) - 50.0);
        try std.testing.expect(d_hot >= d_cool);
        try std.testing.expect(sys_hot.y_pos[i] >= 0.0 and sys_hot.y_pos[i] <= 100.0);
        try std.testing.expect(sys_cool.y_pos[i] >= 0.0 and sys_cool.y_pos[i] <= 100.0);
        mean_dist_cool += d_cool;
        mean_dist_hot += d_hot;
    }
    mean_dist_cool /= @as(f64, @floatFromInt(SmallAgents.COUNT));
    mean_dist_hot /= @as(f64, @floatFromInt(SmallAgents.COUNT));

    // Warming of +4.0C must drive households strictly closer to poles (higher mean distance from equator)
    try std.testing.expect(mean_dist_hot > mean_dist_cool + 5.0);
}

test "AgentSystem: unemployment income and savings impact (u_mult = 0.7 vs 1.0)" {
    const SmallAgents = AgentSystemSized(1024);
    var sys_recession = try SmallAgents.initHeap();
    defer sys_recession.deinit();
    var sys_full = try SmallAgents.initHeap();
    defer sys_full.deinit();

    var res_rec: @TypeOf(sys_recession.step(0.7, 1.0e-5, 0.0)) = undefined;
    var res_full: @TypeOf(sys_full.step(1.0, 1.0e-5, 0.0)) = undefined;
    for (0..5) |_| {
        res_rec = sys_recession.step(0.7, 1.0e-5, 0.0);
        res_full = sys_full.step(1.0, 1.0e-5, 0.0);
    }

    // Lower u_mult increases unemployment, strictly reducing total savings and total energy
    try std.testing.expect(res_rec.total_savings < res_full.total_savings);
    try std.testing.expect(res_rec.total_energy < res_full.total_energy);

    var emp_rec: f64 = 0.0;
    var emp_full: f64 = 0.0;
    for (0..SmallAgents.COUNT) |i| {
        emp_rec += sys_recession.employed[i];
        emp_full += sys_full.employed[i];
    }
    try std.testing.expect(emp_rec < emp_full);
}

test "AgentSystem: energy scaling monotonicity and proportionality" {
    const SmallAgents = AgentSystemSized(1024);
    var s0 = try SmallAgents.initHeap();
    defer s0.deinit();
    var s1 = try SmallAgents.initHeap();
    defer s1.deinit();
    var s2 = try SmallAgents.initHeap();
    defer s2.deinit();
    var s5 = try SmallAgents.initHeap();
    defer s5.deinit();

    const r0 = s0.step(0.85, 0.0, 1.5);
    const r1 = s1.step(0.85, 1.0e-5, 1.5);
    const r2 = s2.step(0.85, 2.0e-5, 1.5);
    const r5 = s5.step(0.85, 5.0e-5, 1.5);

    try std.testing.expectEqual(@as(f64, 0.0), r0.total_energy);
    try std.testing.expect(r1.total_energy > 0.0);
    try std.testing.expect(r2.total_energy > r1.total_energy);
    try std.testing.expect(r5.total_energy > r2.total_energy);
    try std.testing.expectApproxEqRel(r1.total_energy * 2.0, r2.total_energy, 1.0e-5);
    try std.testing.expectApproxEqRel(r1.total_energy * 5.0, r5.total_energy, 1.0e-5);
    // Savings dynamics are independent of base_energy_per_capita
    try std.testing.expectApproxEqAbs(r0.total_savings, r5.total_savings, 1.0e-6);
}

test "AgentSystem: adversarial NaN, +/-Inf, negative, and f32-overflow immunity across all arrays" {
    const SmallAgents = AgentSystemSized(512);
    var sys = try SmallAgents.initHeap();
    defer sys.deinit();

    const nan = std.math.nan(f64);
    const pinf = std.math.inf(f64);
    const ninf = -std.math.inf(f64);

    const cases = [_][3]f64{
        .{ nan, nan, nan },
        .{ pinf, pinf, pinf },
        .{ ninf, ninf, ninf },
        .{ -5.0, -10.0, -25.0 },
        .{ 1.0e300, 1.0e300, 1.0e300 },
        .{ 1.0e300, 1.0e300, -1.0e300 },
        .{ 0.0, 1.0e-5, 2.0 },
    };

    for (cases) |c| {
        const res = sys.step(c[0], c[1], c[2]);
        try std.testing.expect(std.math.isFinite(res.total_energy) and res.total_energy >= 0.0);
        try std.testing.expect(std.math.isFinite(res.total_savings) and res.total_savings >= 0.0);
        for (0..SmallAgents.COUNT) |i| {
            try std.testing.expect(std.math.isFinite(sys.x_pos[i]) and sys.x_pos[i] >= 0.0 and sys.x_pos[i] <= 100.0);
            try std.testing.expect(std.math.isFinite(sys.y_pos[i]) and sys.y_pos[i] >= 0.0 and sys.y_pos[i] <= 100.0);
            try std.testing.expect(std.math.isFinite(sys.employed[i]) and (sys.employed[i] == 0.0 or sys.employed[i] == 1.0));
            try std.testing.expect(std.math.isFinite(sys.energy_consumed[i]) and sys.energy_consumed[i] >= 0.0);
            try std.testing.expect(std.math.isFinite(sys.savings[i]) and sys.savings[i] >= 0.0);
            try std.testing.expect(std.math.isFinite(sys.age[i]) and sys.age[i] >= 18.0 and sys.age[i] <= 101.0);
        }
    }

    // Direct spatial migration kernel also rejects NaN and +/-Inf safely
    sys.stepSpatialMigrationCpu(std.math.nan(f32));
    sys.stepSpatialMigrationCpu(std.math.inf(f32));
    sys.stepSpatialMigrationCpu(-std.math.inf(f32));
    for (0..SmallAgents.COUNT) |i| {
        try std.testing.expect(std.math.isFinite(sys.x_pos[i]) and sys.x_pos[i] >= 0.0 and sys.x_pos[i] <= 100.0);
        try std.testing.expect(std.math.isFinite(sys.y_pos[i]) and sys.y_pos[i] >= 0.0 and sys.y_pos[i] <= 100.0);
    }
}

test "AgentSystem: initHeap/deinit lifecycle and stepRange chunked bit-identity" {
    const SmallAgents = AgentSystemSized(1024);
    var full = try SmallAgents.initHeap();
    defer full.deinit();
    var chunked = try SmallAgents.initHeap();
    defer chunked.deinit();

    const r_full = full.step(0.82, 1.4e-5, 2.2);
    const r_a = chunked.stepRange(0, 256, 0.82, 1.4e-5, 2.2);
    const r_b = chunked.stepRange(256, 256, 0.82, 1.4e-5, 2.2);
    const r_c = chunked.stepRange(512, 512, 0.82, 1.4e-5, 2.2);
    const r_empty = chunked.stepRange(1024, 64, 0.82, 1.4e-5, 2.2);

    try std.testing.expectEqual(@as(f64, 0.0), r_empty.total_energy);
    try std.testing.expectEqual(@as(f64, 0.0), r_empty.total_savings);
    try std.testing.expectApproxEqRel(r_full.total_energy, r_a.total_energy + r_b.total_energy + r_c.total_energy, 1.0e-12);
    try std.testing.expectApproxEqRel(r_full.total_savings, r_a.total_savings + r_b.total_savings + r_c.total_savings, 1.0e-12);

    for (0..SmallAgents.COUNT) |i| {
        try std.testing.expectEqual(full.x_pos[i], chunked.x_pos[i]);
        try std.testing.expectEqual(full.y_pos[i], chunked.y_pos[i]);
        try std.testing.expectEqual(full.employed[i], chunked.employed[i]);
        try std.testing.expectEqual(full.energy_consumed[i], chunked.energy_consumed[i]);
        try std.testing.expectEqual(full.savings[i], chunked.savings[i]);
        try std.testing.expectEqual(full.age[i], chunked.age[i]);
    }
}

test "AgentSystem: unaligned stepRange partitions bit-match step() and never mutate outside range" {
    const SmallAgents = AgentSystemSized(1024);
    var full = try SmallAgents.initHeap();
    defer full.deinit();
    var unaligned = try SmallAgents.initHeap();
    defer unaligned.deinit();
    var partial = try SmallAgents.initHeap();
    defer partial.deinit();
    var untouched_ref = try SmallAgents.initHeap();
    defer untouched_ref.deinit();

    // 1. Stepping only [10 .. 30) must leave [0 .. 10) and [30 .. 1024) bit-identical to reset()
    const r_part = partial.stepRange(10, 20, 0.85, 1.5e-5, 2.5);
    try std.testing.expect(r_part.total_energy > 0.0 and r_part.total_savings > 0.0);
    for (0..10) |i| {
        try std.testing.expectEqual(untouched_ref.age[i], partial.age[i]);
        try std.testing.expectEqual(untouched_ref.savings[i], partial.savings[i]);
        try std.testing.expectEqual(untouched_ref.x_pos[i], partial.x_pos[i]);
        try std.testing.expectEqual(untouched_ref.y_pos[i], partial.y_pos[i]);
    }
    for (30..SmallAgents.COUNT) |i| {
        try std.testing.expectEqual(untouched_ref.age[i], partial.age[i]);
        try std.testing.expectEqual(untouched_ref.savings[i], partial.savings[i]);
        try std.testing.expectEqual(untouched_ref.x_pos[i], partial.x_pos[i]);
        try std.testing.expectEqual(untouched_ref.y_pos[i], partial.y_pos[i]);
    }
    for (10..30) |i| {
        try std.testing.expect(partial.age[i] != untouched_ref.age[i]);
    }

    // 2. Arbitrary unaligned partition covering [0 .. 1024) bit-matches full step()
    const r_full = full.step(0.82, 1.4e-5, 2.2);
    const p0 = unaligned.stepRange(0, 7, 0.82, 1.4e-5, 2.2);
    const p1 = unaligned.stepRange(7, 18, 0.82, 1.4e-5, 2.2);
    const p2 = unaligned.stepRange(25, 75, 0.82, 1.4e-5, 2.2);
    const p3 = unaligned.stepRange(100, 924, 0.82, 1.4e-5, 2.2);

    try std.testing.expectApproxEqRel(r_full.total_energy, p0.total_energy + p1.total_energy + p2.total_energy + p3.total_energy, 1.0e-5);
    try std.testing.expectApproxEqRel(r_full.total_savings, p0.total_savings + p1.total_savings + p2.total_savings + p3.total_savings, 1.0e-5);
    for (0..SmallAgents.COUNT) |i| {
        try std.testing.expectEqual(full.x_pos[i], unaligned.x_pos[i]);
        try std.testing.expectEqual(full.y_pos[i], unaligned.y_pos[i]);
        try std.testing.expectEqual(full.employed[i], unaligned.employed[i]);
        try std.testing.expectEqual(full.energy_consumed[i], unaligned.energy_consumed[i]);
        try std.testing.expectEqual(full.savings[i], unaligned.savings[i]);
        try std.testing.expectEqual(full.age[i], unaligned.age[i]);
    }
}
