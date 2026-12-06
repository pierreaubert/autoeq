//! W3 — playback verification bundles and operator-capture comparison.
//!
//! Verification binds later measurement to immutable identities:
//!
//! - [`VerificationBundle`] packages baseline/candidate graph identities,
//!   the exact exported DSP snapshot, calibration and source/seat manifest,
//!   stimulus settings, analysis policy, and expected outputs. Bundles are
//!   built from frozen graphs only.
//! - [`plan_routes`] generates every required test route separately:
//!   isolated sources, main/sub overlap, coherent L+R bass, LFE, and
//!   held-out seats. LFE gain is owned exactly once: [`count_lfe_gain_stages`]
//!   proves no double LFE gain across the route set.
//! - Operator-provided captures enter only through
//!   [`assess_imported_capture`] (measurements APIs plus quality V2
//!   [`compare_prediction_capture`](roomeq_engine::quality::compare_prediction_capture)).
//!   This module never opens a hardware recording session implicitly.
//! - Predicted, backend-rendered, and actually recorded results stay
//!   separately labelled ([`PlaybackEvidenceKind`](roomeq_engine::quality::PlaybackEvidenceKind)).
//!   Small-signal and dynamic/limiter trials are distinct evidence
//!   ([`TrialLevel`]). Missing captures and mismatched hashes stay
//!   unassessed and never promote a playback claim.
//! - [`verify_fir_tails_and_delays`] keeps exact FIR tails and the delay
//!   ledger intact from stimulus packaging to the exported chain.


#[path = "verification/capture_assessment.rs"]
mod capture_assessment;
#[path = "verification/helpers.rs"]
mod helpers;
#[path = "verification/planned_route.rs"]
mod planned_route;
#[cfg(test)]
#[path = "verification/tests.rs"]
mod tests;
#[path = "verification/trial_level.rs"]
mod trial_level;
#[path = "verification/types.rs"]
mod types;
#[path = "verification/verification_bundle.rs"]
mod verification_bundle;

pub use capture_assessment::*;
pub use helpers::*;
pub use planned_route::*;
pub use trial_level::*;
pub use types::*;
pub use verification_bundle::*;
