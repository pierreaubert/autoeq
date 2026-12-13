//! Reusable RoomEQ QA scenario matrices, runners, and reports.

#[cfg(test)]
use qa::finish_selected_seed;
#[cfg(test)]
use roomeq_engine::room_result::RoomOptimizationResult;
#[cfg(test)]
use select::select_median_seed_recording;
pub mod acoustic;
pub mod analytic;
pub mod corpus;
pub mod coverage;
pub mod features;
pub mod field;
pub mod fuzzer;
pub mod matrix;
pub mod parameter_matrix;
#[cfg(test)]
mod psycho_fast;
pub mod quality;
pub mod registry;
pub mod release_gates;
pub mod stage_contracts;
pub mod synthetic;

#[path = "lib/append.rs"]
mod append;
#[path = "lib/helpers.rs"]
mod helpers;
#[path = "lib/optimize.rs"]
mod optimize;
#[path = "lib/qa.rs"]
mod qa;
#[path = "lib/select.rs"]
mod select;
#[cfg(test)]
#[path = "lib/tests.rs"]
mod tests;

pub(crate) use helpers::QA_SEED_OFFSETS;
pub(crate) use qa::qa_seed_values;

pub(crate) use optimize::{
    optimize_room, optimize_room_single_seed, optimize_room_with_selected_seed,
};
#[cfg(test)]
pub(crate) use qa::qa_evidence_dir;
