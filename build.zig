const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Core library module exposed cleanly to tests and downstream consumers (no Unix symlinks needed)
    const zigworld_mod = b.addModule("zigworld", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    const lib = b.addStaticLibrary(.{
        .name = "zigworld",
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    b.installArtifact(lib);

    // Primary unified 5-sector simulation & benchmark executable
    const exe = b.addExecutable(.{
        .name = "zigworld",
        .root_source_file = b.path("src/main_padded.zig"),
        .target = target,
        .optimize = optimize,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }
    const run_step = b.step("run", "Run the unified 5-sector benchmark (pass -- --agents for 10M ECS)");
    run_step.dependOn(&run_cmd.step);

    // Multi-core Monte Carlo executable
    const mc_exe = b.addExecutable(.{
        .name = "monte_carlo",
        .root_source_file = b.path("src/monte_carlo.zig"),
        .target = target,
        .optimize = optimize,
    });
    b.installArtifact(mc_exe);

    const run_mc_cmd = b.addRunArtifact(mc_exe);
    run_mc_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| {
        run_mc_cmd.addArgs(args);
    }
    const run_mc_step = b.step("run-mc", "Run the multi-core Monte Carlo ensemble");
    run_mc_step.dependOn(&run_mc_cmd.step);

    // Tier 2 Empirical Backtest executable (apples-to-apples vs PyWorld4 on UN WPP2024)
    const bt_exe = b.addExecutable(.{
        .name = "backtest",
        .root_source_file = b.path("src/backtest.zig"),
        .target = target,
        .optimize = optimize,
    });
    b.installArtifact(bt_exe);

    const run_bt_cmd = b.addRunArtifact(bt_exe);
    run_bt_cmd.step.dependOn(b.getInstallStep());
    const run_bt_step = b.step("run-backtest", "Run empirical UN WPP2024 held-out backtest vs PyWorld4");
    run_bt_step.dependOn(&run_bt_cmd.step);

    // Unit tests (all live modules via src/root.zig + src/monte_carlo.zig)
    const lib_unit_tests = b.addTest(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_lib_unit_tests = b.addRunArtifact(lib_unit_tests);

    const mc_unit_tests = b.addTest(.{
        .root_source_file = b.path("src/monte_carlo.zig"),
        .target = target,
        .optimize = optimize,
    });
    const run_mc_unit_tests = b.addRunArtifact(mc_unit_tests);

    // E2E Test Suite (Tiers 1-4) linked against live src/ via `zigworld` module
    const e2e_tests = b.addTest(.{
        .root_source_file = b.path("tests/test_all_e2e.zig"),
        .target = target,
        .optimize = optimize,
    });
    e2e_tests.root_module.addImport("zigworld", zigworld_mod);
    const run_e2e_tests = b.addRunArtifact(e2e_tests);

    // PR1 & PR2 Regression Suites
    const pr1_tests = b.addTest(.{
        .root_source_file = b.path("tests/test_regression_pr1.zig"),
        .target = target,
        .optimize = optimize,
    });
    pr1_tests.root_module.addImport("zigworld", zigworld_mod);
    const run_pr1_tests = b.addRunArtifact(pr1_tests);

    const pr2_tests = b.addTest(.{
        .root_source_file = b.path("tests/test_regression_pr2.zig"),
        .target = target,
        .optimize = optimize,
    });
    pr2_tests.root_module.addImport("zigworld", zigworld_mod);
    const run_pr2_tests = b.addRunArtifact(pr2_tests);

    const empirical_tests = b.addTest(.{
        .root_source_file = b.path("tests/test_tier2_empirical.zig"),
        .target = target,
        .optimize = optimize,
    });
    empirical_tests.root_module.addImport("zigworld", zigworld_mod);
    const run_empirical_tests = b.addRunArtifact(empirical_tests);

    // Tier 5 Adversarial Suite
    const tier5_tests = b.addTest(.{
        .root_source_file = b.path("tests/test_tier5_adversarial.zig"),
        .target = target,
        .optimize = optimize,
    });
    tier5_tests.root_module.addImport("zigworld", zigworld_mod);
    const run_tier5_tests = b.addRunArtifact(tier5_tests);

    const test_step = b.step("test", "Run all unit, E2E (Tiers 1-4), empirical, regression, and Tier 5 tests");
    test_step.dependOn(&run_lib_unit_tests.step);
    test_step.dependOn(&run_mc_unit_tests.step);
    test_step.dependOn(&run_e2e_tests.step);
    test_step.dependOn(&run_pr1_tests.step);
    test_step.dependOn(&run_pr2_tests.step);
    test_step.dependOn(&run_empirical_tests.step);
    test_step.dependOn(&run_tier5_tests.step);
}
