//! Per-filter audibility veto (Phase A of the audibility plan).
//!
//! Each emitted biquad is priced in perceptual units on the ERB-rate axis:
//! peak with/without level difference, affected ERB width, and an
//! approximate masked-loudness delta at calibrated SPL. Verdicts carry
//! machine-readable reason codes; removal is logged, never silent.
//!
//! The masked-loudness model here is deliberately simplified and
//! report-first: per-band excitation with upward masking spread, compressive
//! specific loudness, integrated over ERB-rate measure. It is grounded to
//! order-of-magnitude sones (a flat 75-phon spectrum yields ~11 sones) but
//! is NOT a reference-grade ISO 532 implementation — that arrives with the
//! Phase D objective. Threshold numerics are starting calibrations and must
//! be re-verified against primary publications before any default flip.
//!
//! Loudness background convention: bands are anchored at the calibrated
//! level with the *filter-composed* shape around it, i.e. the veto prices
//! the filters' own audible contribution on a flat-phon background rather
//! than depending on seat-dependent measurement shape.


use autoeq_core::auditory_frequency::erb_rate;

pub mod conditions;
pub mod workflow;

#[path = "audibility_veto/adjudicate.rs"]
mod adjudicate;
#[path = "audibility_veto/consts.rs"]
mod consts;
#[path = "audibility_veto/erb.rs"]
mod erb;
#[path = "audibility_veto/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "audibility_veto/tests.rs"]
mod tests;
#[path = "audibility_veto/types.rs"]
mod types;
#[path = "audibility_veto/veto_adjudication.rs"]
mod veto_adjudication;
#[path = "audibility_veto/veto_adjudication_summary.rs"]
mod veto_adjudication_summary;

pub use adjudicate::*;
pub use erb::*;
pub use helpers::*;
pub use types::*;
pub use veto_adjudication::*;
pub use veto_adjudication_summary::*;

use consts::approximate_level_matched_loudness_sones;
use erb::erb_positions;
use erb::erb_weights;
