//! PyWorld5 (Zigworld) library root — exports all live simulation sectors, unit contracts,
//! embedded UN WPP2024 empirical datasets, causal assimilation, and held-out backtesting.

pub const units = @import("units.zig");
pub const population = @import("population_padded.zig");
pub const economy = @import("economy.zig");
pub const resources = @import("resources.zig");
pub const pollution = @import("pollution.zig");
pub const agriculture = @import("agriculture.zig");
pub const finance = @import("finance.zig");
pub const climate = @import("climate.zig");
pub const agents = @import("agents.zig");
pub const calibration = @import("calibration.zig");
pub const empirical_data = @import("empirical_data.zig");
pub const assimilation = @import("assimilation.zig");
pub const backtest = @import("backtest.zig");

test {
    _ = units;
    _ = population;
    _ = economy;
    _ = resources;
    _ = pollution;
    _ = agriculture;
    _ = finance;
    _ = climate;
    _ = agents;
    _ = empirical_data;
    _ = assimilation;
}
