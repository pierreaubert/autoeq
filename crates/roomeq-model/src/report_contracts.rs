//! Neutral serialized result and diagnostic contracts.


pub use crate::config::UpperBandAcousticBound;
pub use crate::output::assess_realized_processing;
pub use autoeq_core::optim_types::{
    InputNormalizationEvidence, MultiInputNormalizationEvidence, NormalizationPopulation,
    NormalizationReferencePolicy, ParetoCandidateEvidence, ParetoCrowdingDistance,
    ParetoDispatchReport, ParetoSelectionEvidence, SelectionSensitivity,
};

#[path = "report_contracts/correction_acceptance_report.rs"]
mod correction_acceptance_report;
#[path = "report_contracts/group_delay_opt_summary.rs"]
mod group_delay_opt_summary;
#[path = "report_contracts/helpers.rs"]
mod helpers;
#[path = "report_contracts/mixed_phase_correction_report.rs"]
mod mixed_phase_correction_report;
#[path = "report_contracts/optimizer_run_evidence.rs"]
mod optimizer_run_evidence;
#[path = "report_contracts/runtime_acceptance_policy.rs"]
mod runtime_acceptance_policy;
#[path = "report_contracts/stage_check.rs"]
mod stage_check;
#[cfg(test)]
#[path = "report_contracts/tests.rs"]
mod tests;
#[path = "report_contracts/types.rs"]
mod types;

pub use correction_acceptance_report::*;
pub use group_delay_opt_summary::*;
pub use helpers::*;
pub use mixed_phase_correction_report::*;
pub use optimizer_run_evidence::*;
pub use runtime_acceptance_policy::*;
pub use stage_check::*;
pub use types::*;
