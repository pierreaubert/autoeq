//! EQ optimization for individual channels
//!
//! Provides per-channel PEQ optimization using autoeq's workflow.

pub mod audibility_veto;
mod consts;
pub mod exact_recovery;
mod helpers;
mod multi_eq_auto_optimizer_context;
mod optimize;
mod prepared_single_channel_eq;
mod representative;
pub mod resources;
mod run_control;
mod schroeder;
mod search_checkpoint;
#[cfg(test)]
mod tests;
mod types;

pub use multi_eq_auto_optimizer_context::*;
pub use optimize::*;
pub use resources::{EqResources, PreparedEqTarget, PreparedImpulseResponse};
#[doc(inline)]
pub use run_control::{
    ControlledEqError, ControlledEqOptimizationResult, EqOptimizerSearchProfile,
    EqOptimizerStageRecord,
};
pub use schroeder::{SchroederOptimizationResult, optimize_with_schroeder_split_detailed};
pub use search_checkpoint::{
    BindingConstraint, SearchCheckpoint, WouldStopPolicy, WouldStopReport, candidate_fingerprint,
    replay_would_stop,
};
