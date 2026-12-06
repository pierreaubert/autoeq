//! One immutable, independently executable cell from the controlled matrix.


pub use benchmark::benchmark_cell_spec_inventory;
pub use benchmark::benchmark_cell_specs;
pub use benchmark_cell_spec::BenchmarkCellSpec;
pub use cell_purpose::CellPurpose;
pub use controlled_cell_outcome::summarize_controlled_results;
pub use rate::rate_canary_cell_spec_inventory;
pub use rate::rate_canary_cell_specs;
pub use run::run_benchmark_cell_spec;
pub use run::run_benchmark_cell_spec_file;
pub use run::run_rate_canary_cell_spec;
pub use run::run_rate_canary_cell_spec_file;
pub use types::CellSpecInventory;
pub use types::ControlledCellOutcome;
pub use types::ControlledCellResult;
pub use types::ControlledDistribution;
pub use types::RateCanaryCellSpecInventory;
pub use write::write_cell_specs;
pub use write::write_controlled_cell_result;
pub use write::write_rate_canary_cell_specs;

#[path = "controlled_cell/benchmark.rs"]
mod benchmark;
#[path = "controlled_cell/benchmark_cell_spec.rs"]
mod benchmark_cell_spec;
#[path = "controlled_cell/cell_purpose.rs"]
mod cell_purpose;
#[path = "controlled_cell/consts.rs"]
mod consts;
#[path = "controlled_cell/controlled_cell_outcome.rs"]
mod controlled_cell_outcome;
#[path = "controlled_cell/counter_record.rs"]
mod counter_record;
#[path = "controlled_cell/helpers.rs"]
mod helpers;
#[path = "controlled_cell/rate.rs"]
mod rate;
#[path = "controlled_cell/run.rs"]
mod run;
#[path = "controlled_cell/stage_dispatch_record.rs"]
mod stage_dispatch_record;
#[cfg(test)]
#[path = "controlled_cell/tests.rs"]
mod tests;
#[path = "controlled_cell/types.rs"]
mod types;
#[path = "controlled_cell/write.rs"]
mod write;
