//! Transactional selection of a complete delivered correction.
//!
//! Every trial starts from the same serialized graph. Electrical attenuation
//! participates in acoustic replay; it is never normalized into the baseline.


#[cfg(test)]
use super::room_optimization_result::configured_acceptance_graph;
use super::*;
#[cfg(test)]
pub(super) use correction_safety_gate_context::rebuild;
#[cfg(test)]
pub(super) use correction_safety_gate_context::run_full_strength_output_attenuation_trial_for_test;
#[cfg(test)]
pub(super) use failed::initialize_pending_native_acceptance;
#[cfg(test)]
use install::install_output_attenuation_requirements;
#[cfg(test)]
pub(super) use helpers::assess_delivered_epa;
pub(super) use helpers::same_correction_kernels;
#[cfg(test)]
use helpers::{dedup_trial_parameters, is_identity_correction, training_seats_show_benefit};
pub(super) use publish::publish_baseline;
use roomeq_model::PluginConfigWrapper;

pub(super) use select::select;
pub(super) use select::select_with_diagnostic_sink;
pub(super) use verify::verify_declared_physical_drive;

mod attenuation_budget;
mod epa;
mod joint_drive;
mod kautz;
mod physical_drive;
mod sub_output_limiter;

#[path = "finalization/apply.rs"]
mod apply;
#[path = "finalization/baseline.rs"]
mod baseline;
#[path = "finalization/configured.rs"]
mod configured;
#[path = "finalization/correction_safety_gate_context.rs"]
mod correction_safety_gate_context;
#[path = "finalization/diagnostic.rs"]
mod diagnostic;
#[path = "finalization/evaluate.rs"]
mod evaluate;
#[path = "finalization/failed.rs"]
mod failed;
#[path = "finalization/finalization_diagnostic_capture.rs"]
mod finalization_diagnostic_capture;
#[path = "finalization/install.rs"]
mod install;
#[path = "finalization/helpers.rs"]
mod helpers;
#[path = "finalization/output_mod.rs"]
mod output_mod;
#[path = "finalization/publish.rs"]
mod publish;
#[path = "finalization/record.rs"]
mod record;
#[path = "finalization/scale.rs"]
mod scale;
#[path = "finalization/select.rs"]
mod select;
#[cfg(test)]
#[path = "finalization/tests.rs"]
mod tests;
#[path = "finalization/types.rs"]
mod types;
#[path = "finalization/verify.rs"]
mod verify;

use failed::failed;
