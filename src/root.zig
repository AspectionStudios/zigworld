//! PyWorld5 (Zigworld) library root — exports all live simulation sectors and unit contracts.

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
}
