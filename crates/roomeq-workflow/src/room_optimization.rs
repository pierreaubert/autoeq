//! Main optimization entry points for room EQ.
//!
//! This module provides the primary public API for room optimization.


use crate::fir;
use log::{debug, info, warn};
use math_audio_iir_fir::Biquad;
use helpers::is_subwoofer_channel;
#[cfg(test)]
pub(crate) use misc_mod::publish_structural_baseline_for_test;
#[cfg(test)]
pub(crate) use misc_mod::rebuild_routed_pruning_test_candidate;
#[cfg(test)]
pub(crate) use misc_mod::run_full_strength_output_attenuation_trial_for_test;
use num_complex::Complex64;
pub(super) use optimize::optimize_room_pipeline_impl_with_frequency_samples;
pub(super) use optimize::optimize_room_pipeline_impl_with_recovery;
pub use optimize::optimize_speaker;
use phase::*;
use reports::*;
pub(crate) use room_optimization_callback_observer::callback_pipeline_observer;
pub use room_optimization_progress::*;
use room_optimization_result::sanity_check_result;
pub use room_optimization_result::*;
use roomeq_engine::{PipelineEvent, PipelineObserver, output};
use roomeq_model::{
    AutoeqError, ChannelDspChain, Curve, MeasurementSource, OptimizationMetadata,
    PerceptualMetrics, ProcessingMode, Result, RoomConfig, SpeakerConfig, StageCheck,
    StageCheckKind, StageOutcome, StageStatus,
};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
pub use types::*;
pub use types::{FinalizationDiagnosticSink, FinalizationDiagnosticTrial, WorkflowContext};

mod finalization;
mod gd;
#[cfg(test)]
use assemble::assemble_generic_result_with_frequency_samples;
#[cfg(test)]
use prepare::prepare_room_optimization_with_frequency_samples;

mod hybrid_parts;
pub(crate) mod input_snapshot;
mod helpers;
mod parallel_timing;
mod per_driver_fir;
mod phase;
mod process;
mod reports;
mod room_optimization_callback_observer;
mod room_optimization_progress;
mod room_optimization_result;
mod routed_pruning;
pub mod seat_replay;
#[cfg(test)]
mod tests;
mod types;
mod validation_scorecard;

#[path = "room_optimization/apply.rs"]
mod apply;
#[path = "room_optimization/assemble.rs"]
mod assemble;
#[path = "room_optimization/assemble_generic.rs"]
mod assemble_generic;
#[path = "room_optimization/assemble_workflow.rs"]
mod assemble_workflow;
#[path = "room_optimization/broadband.rs"]
mod broadband;
#[path = "room_optimization/consts.rs"]
mod consts;
#[path = "room_optimization/execute.rs"]
mod execute;
#[path = "room_optimization/insert.rs"]
mod insert;
#[path = "room_optimization/misc_mod.rs"]
mod misc_mod;
#[path = "room_optimization/optimize.rs"]
mod optimize;
#[path = "room_optimization/prepare.rs"]
mod prepare;
#[path = "room_optimization/refresh.rs"]
mod refresh;
#[path = "room_optimization/routed.rs"]
mod routed;
#[path = "room_optimization/tests_mod.rs"]
mod tests_mod;
#[path = "room_optimization/types_mod.rs"]
mod types_mod;

#[cfg(test)]
use execute::execute_generic_channels_with_frequency_samples;
#[cfg(test)]
use execute::execute_topology_workflow;
use misc_mod::group_delay_budget_ms;
use misc_mod::reported_curve_with_user_preferences;
use misc_mod::retained_fir_coeffs_by_channel;
#[cfg(test)]
use tests_mod::optimize_room_impl_with_frequency_samples;
