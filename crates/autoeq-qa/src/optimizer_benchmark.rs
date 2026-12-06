//! Fixed, provenance-bearing optimizer benchmark matrix.
//!
//! This runner reports measured outcomes. It does not map algorithms to user
//! presets or infer quality tiers from one run.


use crate::optimizer_benchmark_sources::snapshot_declared_sources;
use autoeq_optim::optim::run_control::OptimizerRunControl;
use autoeq_optim::optim::setup::{initial_guess, setup_bounds};
use autoeq_optim::{OptimParams, PeqModel};
pub use controlled_cell::{
    BenchmarkCellSpec, CellPurpose, CellSpecInventory, ControlledCellOutcome, ControlledCellResult,
    ControlledDistribution, RateCanaryCellSpecInventory, benchmark_cell_spec_inventory,
    benchmark_cell_specs, rate_canary_cell_spec_inventory, rate_canary_cell_specs,
    run_benchmark_cell_spec, run_benchmark_cell_spec_file, run_rate_canary_cell_spec,
    run_rate_canary_cell_spec_file, summarize_controlled_results, write_cell_specs,
    write_controlled_cell_result, write_rate_canary_cell_specs,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

mod controlled_cell;

#[path = "optimizer_benchmark/benchmark_cancellation.rs"]
mod benchmark_cancellation;
#[path = "optimizer_benchmark/benchmark_manifest.rs"]
mod benchmark_manifest;
#[path = "optimizer_benchmark/budget_profile_record.rs"]
mod budget_profile_record;
#[path = "optimizer_benchmark/ensure.rs"]
mod ensure;
#[cfg(test)]
use ensure::{ensure_unique_case_ids, ensure_unique_seeds};
#[cfg(test)]
use load::load_analytic_case;
#[cfg(test)]
use validate::validate_sample_rate_support;
#[path = "optimizer_benchmark/load.rs"]
mod load;
#[path = "optimizer_benchmark/loaded_case.rs"]
mod loaded_case;
#[path = "optimizer_benchmark/measurement_objective.rs"]
mod measurement_objective;
#[path = "optimizer_benchmark/helpers.rs"]
mod helpers;
#[path = "optimizer_benchmark/read.rs"]
mod read;
#[path = "optimizer_benchmark/run.rs"]
mod run;
#[cfg(test)]
#[path = "optimizer_benchmark/tests.rs"]
mod tests;
#[path = "optimizer_benchmark/types.rs"]
mod types;
#[path = "optimizer_benchmark/validate.rs"]
mod validate;

pub use benchmark_cancellation::*;
pub use benchmark_manifest::*;
pub use budget_profile_record::*;
pub use run::*;
pub use types::*;

#[cfg(test)]
use types::delivered_decision;
use types::worst_metric;
