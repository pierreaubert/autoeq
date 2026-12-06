//! RoomEQ Synthetic QA: Tests optimization against synthetic speaker scenarios.
//!
//! Uses deterministic synthetic curves with known room modes and noise to validate
//! that optimization consistently improves the response across all processing modes,
//! targets, and option combinations.
//!
//! Usage:
//!   cargo run --bin roomeq-qa-synthetic --no-default-features --release
//!   cargo run --bin roomeq-qa-synthetic --no-default-features --release -- --list
//!   cargo run --bin roomeq-qa-synthetic --no-default-features --release -- --difficulty easy
//!   cargo run --bin roomeq-qa-synthetic --no-default-features --release -- --multiseat-guards-only


mod build;
mod channel_layout;
mod consts;
mod decision;
mod generate;
mod helpers;
mod option;
#[cfg(test)]
mod roundtrip;
mod run;
mod types;

#[path = "synthetic/misc_mod.rs"]
mod misc_mod;
#[path = "synthetic/parameter.rs"]
mod parameter;
#[path = "synthetic/qa_run_outcome.rs"]
mod qa_run_outcome;
#[path = "synthetic/run_mod.rs"]
mod run_mod;
#[cfg(test)]
#[path = "synthetic/tests.rs"]
mod tests;
#[path = "synthetic/types_mod.rs"]
mod types_mod;

#[cfg(test)]
use crate::roomeq_qa::parameter_matrix::generate_pr_matrix;
#[cfg(test)]
use consts::SEED;
pub use qa_run_outcome::*;
#[cfg(test)]
use roomeq_model::synthetic::generate_flat_curve;
pub use run_mod::*;
