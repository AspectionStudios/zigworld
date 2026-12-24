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

        /// Cross-platform SIMD spatial climate migration kernel matching `src/agents.metal`.
        pub fn stepSpatialMigrationCpu(self: *Self, temp_anomaly: f32) void {
            const zero: Vec = @splat(0.0);
            const half: Vec = @splat(0.5);
            const one: Vec = @splat(1.0);
            const neg_one: Vec = @splat(-1.0);
            const fifty: Vec = @splat(50.0);
            const hundred: Vec = @splat(100.0);
            const mig_rate: Vec = @splat(2.0);
            const temp_splat: Vec = @splat(temp_anomaly);

            var i: usize = 0;
            while (i < count) : (i += V_LEN) {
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

        pub inline fn step(
            self: *Self,
            unemployment_multiplier: f64,
            base_energy_per_capita: f64,
            temperature_anomaly: f64,
        ) struct { total_energy: f64, total_savings: f64 } {
            const safe_u = if (std.math.isNan(unemployment_multiplier) or std.math.isInf(unemployment_multiplier))
                1.0
            else
                @max(0.0, unemployment_multiplier);
            const safe_e = if (std.math.isNan(base_energy_per_capita) or std.math.isInf(base_energy_per_capita))
                0.0
            else
                @max(0.0, base_energy_per_capita);
            const safe_t = if (std.math.isNan(temperature_anomaly) or std.math.isInf(temperature_anomaly))
                0.0
            else
                temperature_anomaly;

            const temp_f32: f32 = @floatCast(safe_t);
            if (comptime use_metal_gpu) {
                MetalBridge.run_agents_metal(
                    @ptrCast(&self.x_pos),
                    @ptrCast(&self.y_pos),
                    @ptrCast(&self.vulnerability),
                    temp_f32,
                    @intCast(count),
                );
            } else {
                self.stepSpatialMigrationCpu(temp_f32);
            }

            const u_mult_splat: Vec = @splat(@as(f32, @floatCast(safe_u)));
            const emp_e: Vec = @splat(@as(f32, @floatCast(safe_e * 1.2)));
            const unemp_e: Vec = @splat(@as(f32, @floatCast(safe_e * 0.8)));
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

            var total_energy_sum: f64 = 0.0;
            var total_savings_sum: f64 = 0.0;

            var i: usize = 0;
            while (i < count) : (i += V_LEN) {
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

            return .{
                .total_energy = total_energy_sum,
                .total_savings = total_savings_sum,
            };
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
