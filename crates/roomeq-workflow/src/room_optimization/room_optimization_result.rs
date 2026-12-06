
#[cfg(test)]
pub(super) use crate::chain_realization::{
    CorrectionStage, correction_stage, remove_correction_stage, remove_routing_transfer,
};
pub(super) use apply::apply_ctc_if_enabled;
pub(super) use apply::apply_final_correction_safety_gate;
#[cfg(test)]
use captured_branch_latency::{capture_branch_latency, reinstall_orphaned_latency_alignment};
pub(super) use is::is_baseline_correction;
pub(super) use is::is_plugin_free_identity;
pub(super) use is::policy_for_delivered_graph;
#[cfg(test)]
use is::{branch_fir_bulk_ms, is_latency_alignment_plugin, release_masking_without_fir_bulk};
pub(super) use helpers::aggregate_runtime_quality;
#[cfg(test)]
pub(super) use helpers::configured_acceptance_graph;
pub(super) use helpers::record_peq_candidates;
pub(super) use helpers::sanity_check_result;
pub(super) use helpers::supporting_source_output_names;
pub(super) use refresh::refresh_configured_native_acceptance;
pub(super) use refresh::refresh_optimizer_evidence;
pub use roomeq_engine::room_result::RoomOptimizationResult;
pub(super) use runtime::runtime_acceptance_evidence;
pub(super) use runtime::runtime_temporal_quality_evidence;

#[path = "room_optimization_result/apply.rs"]
mod apply;
#[path = "room_optimization_result/captured_branch_latency.rs"]
mod captured_branch_latency;
#[path = "room_optimization_result/is.rs"]
mod is;
#[path = "room_optimization_result/helpers.rs"]
mod helpers;
#[path = "room_optimization_result/refresh.rs"]
mod refresh;
#[path = "room_optimization_result/revert.rs"]
mod revert;
#[path = "room_optimization_result/runtime.rs"]
mod runtime;
#[cfg(test)]
#[path = "room_optimization_result/tests.rs"]
mod tests;
#[path = "room_optimization_result/types.rs"]
mod types;
