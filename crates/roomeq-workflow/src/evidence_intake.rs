//! W1 — evidence intake: from measurement loading to processing paths.
//!
//! This module keeps the complete source-by-seat/take matrix intact from
//! intake to every processing path:
//!
//! - [`WorkflowIntake`] retains immutable [`RawCaptureRef`] records (raw
//!   acquisition facts) separately from the [`ConditioningLedger`] (gain
//!   normalization, alignment/recenter offsets) and the conditioned curves
//!   handed to the engine.
//! - Per-take storage uses the measurements-lane [`TakeMatrix`](autoeq_measurements::TakeMatrix):
//!   accepted, rejected, and zero-weight takes stay present with explicit
//!   reasons, and a magnitude average never collapses that storage.
//! - [`apply_operation_boundary`] applies K2 eligibility at the actual
//!   operation boundary for one operation and one evidence band. It consumes
//!   the model-lane K2 vocabulary (`CorrectionOperation`, `EligibilityVerdict`,
//!   `EligibilityRecord`, `EvidencePolicy`) without re-implementing the
//!   analysis kernel: missing evidence stays [`EligibilityVerdict::Unknown`],
//!   spatial-magnitude captures without a stationary timing reference rule
//!   out coherent/excess-phase work, and an absent policy preserves legacy
//!   behavior (no new ceiling is imposed).
//! - [`supported_overlap`] computes the outer-grid overlap; intake additionally
//!   checks per-bin validity so an internal coverage gap is not treated as
//!   measured support.
//!
//! Direct calls into the analysis eligibility kernel
//! (`roomeq_engine::analysis::eligibility::evaluate_operation_eligibility`) are a
//! handoff: `roomeq-workflow` must not gain a new workspace dependency, so
//! the engine lane (or the coordinator) has to re-export that kernel through
//! `roomeq_engine::analysis` before workflow can call it per take. Until
//! then this module is the boundary owner and mirrors its verdict semantics.


pub(crate) use conditioning_report::{
    attach_measurement_conditioning, attach_optimizer_conditioning,
};

mod conditioning_report;
pub(crate) mod receipt;

#[path = "evidence_intake/band_evidence.rs"]
mod band_evidence;
#[path = "evidence_intake/boundary_budgets.rs"]
mod boundary_budgets;
#[path = "evidence_intake/capture.rs"]
mod capture;
#[path = "evidence_intake/conditioning_ledger.rs"]
mod conditioning_ledger;
#[path = "evidence_intake/crossover.rs"]
mod crossover;
#[path = "evidence_intake/gate.rs"]
mod gate;
#[path = "evidence_intake/helpers.rs"]
mod helpers;
#[path = "evidence_intake/raw_capture_ref.rs"]
mod raw_capture_ref;
#[path = "evidence_intake/source.rs"]
mod source;
#[cfg(test)]
#[path = "evidence_intake/tests.rs"]
mod tests;
#[path = "evidence_intake/training.rs"]
mod training;
#[path = "evidence_intake/types.rs"]
mod types;
#[path = "evidence_intake/workflow_intake.rs"]
mod workflow_intake;
#[path = "evidence_intake/workflow_outcome.rs"]
mod workflow_outcome;

pub use band_evidence::*;
pub use boundary_budgets::*;
pub use capture::*;
pub use conditioning_ledger::*;
pub(crate) use crossover::*;
pub use gate::*;
pub use helpers::*;
pub use raw_capture_ref::*;
pub use source::*;
pub use training::*;
pub use types::*;
pub use workflow_intake::*;
pub use workflow_outcome::*;

use capture::capture_invalid;
