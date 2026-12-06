//! Operator capture verification against immutable result identities.
//!
//! Pure argument/file validation for the verification workflow: an operator
//! supplies a capture manifest, the CLI checks it against the expected graph
//! and stimulus identities before any result is reported. No audio playback
//! or recording starts here; stimulus creation and hardware execution stay
//! outside this module.
//!
//! The `--verification-bundle <DIR>` and `--verify-captures <MANIFEST>`
//! spellings are frozen CLI flags (see the `roomeq` binary help): bundle
//! generation and capture import run in the binary, never in these
//! helpers. Diagnostics name the flags the operator must pass.


pub mod convert_ir;
pub mod ir;
pub mod ir_compare;
pub mod ir_views;
mod prediction;
pub mod session;

#[path = "verification/capture_manifest.rs"]
mod capture_manifest;
#[path = "verification/capture_source.rs"]
mod capture_source;
#[path = "verification/consts.rs"]
mod consts;
#[path = "verification/generate.rs"]
mod generate;
#[path = "verification/helpers.rs"]
mod helpers;
#[path = "verification/processing_state.rs"]
mod processing_state;
#[path = "verification/sha256.rs"]
mod sha256;
#[cfg(test)]
#[path = "verification/tests.rs"]
mod tests;
#[path = "verification/types.rs"]
mod types;
#[path = "verification/write.rs"]
mod write;

pub use capture_manifest::*;
pub use capture_source::*;
pub use consts::*;
pub use generate::*;
pub use helpers::*;
pub use processing_state::*;
pub use sha256::*;
pub use types::*;
pub use write::*;

use capture_source::evaluate_operator_captures;
use sha256::sha256_bytes_hex;

/// Machine-readable verification status using the same vocabulary as the
/// JSON acceptance reports (`accepted`, `unchanged`, `rejected`,
/// `insufficient_evidence`). A missing outcome is an evidence gap, never a
/// passing claim.
pub fn verification_status_for_outcome(
    outcome: Option<roomeq_model::RoomEqOutcome>,
) -> &'static str {
    match outcome {
        Some(roomeq_model::RoomEqOutcome::Accepted) => "accepted",
        Some(roomeq_model::RoomEqOutcome::Unchanged) => "unchanged",
        Some(roomeq_model::RoomEqOutcome::SafeFallback) => "safe_fallback",
        Some(roomeq_model::RoomEqOutcome::Rejected) => "rejected",
        Some(roomeq_model::RoomEqOutcome::InsufficientEvidence) | None => "insufficient_evidence",
    }
}

fn verification_summary(
    manifest: &ValidatedManifest,
    outcome: Option<roomeq_model::RoomEqOutcome>,
    detail: Option<String>,
) -> VerificationReport {
    let status = verification_status_for_outcome(outcome).to_string();
    VerificationReport {
        coverage_plan_sha256: None,
        comparisons: Vec::new(),
        exit_code: exit_code_for_verification_status(&status),
        status,
        graph_id: manifest.graph_id.clone(),
        verified_captures: manifest.entries.len(),
        detail,
    }
}
