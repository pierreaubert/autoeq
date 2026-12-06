//! Whole-playback scores use configured controls, never optimized baseline controls.


pub(super) use configured::configured_bass_graph;
pub(in super::super) use configured::configured_selection_metrics;
pub(in super::super) use configured_comparison::ConfiguredComparison;
pub(in super::super) use configured_comparison::attach_configured_comparison;
pub(super) use lfe_target::LfeTargetReference;
pub(super) use restore::restore_physical_sub_crossovers;

mod lfe_target;

#[path = "configured_reference/configured.rs"]
mod configured;
#[path = "configured_reference/configured_comparison.rs"]
mod configured_comparison;
#[path = "configured_reference/helpers.rs"]
mod helpers;
#[path = "configured_reference/restore.rs"]
mod restore;
#[cfg(test)]
#[path = "configured_reference/tests.rs"]
mod tests;
#[path = "configured_reference/types.rs"]
mod types;
