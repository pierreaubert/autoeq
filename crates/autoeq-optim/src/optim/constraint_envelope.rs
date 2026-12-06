//! Frequency-dependent optimizer constraint envelopes and neutral diagnostics.
//!
//! O1 applies local-Q and composite-gain limits through initial guesses,
//! candidate evaluation, refinement, extraction, and Pareto selection.
//! O2 exposes neutral per-candidate diagnostics and outcome classes without
//! depending on RoomEQ types.
//!
//! Envelope knots reuse the established `(frequency_hz, bound_db)` convention
//! already carried by `ObjectiveData::max_boost_envelope`: linear
//! interpolation in log frequency with endpoint hold. The frozen K3 value
//! types from `autoeq-core` (G1) are not yet available at this HEAD, so this
//! module evaluates caller-supplied knots in that same convention instead of
//! defining a rival envelope type; see the handoff note in the lane report.
//! Absent envelopes keep legacy results: every entry point below is an exact
//! no-op (bit-identical parameters, no diagnostics) when no envelope is
//! configured.


/// Whether a loss uses the PEQ parameter layout.
///
/// Driver and multi-sub layouts carry gains/delays/crossovers rather than
/// frequency/Q/gain triplets, so per-filter and composite PEQ envelope rules
pub use crate::loss::is_peq_layout_loss;
pub use autoeq_core::optim_types::QAdjustment;

#[path = "constraint_envelope/check.rs"]
mod check;
#[path = "constraint_envelope/composite_breach.rs"]
mod composite_breach;
#[path = "constraint_envelope/constrained_candidate.rs"]
mod constrained_candidate;
#[path = "constraint_envelope/constraint_diagnostic.rs"]
mod constraint_diagnostic;
#[path = "constraint_envelope/constraint_spec.rs"]
mod constraint_spec;
#[path = "constraint_envelope/enforce.rs"]
mod enforce;
#[path = "constraint_envelope/error.rs"]
mod error;
#[path = "constraint_envelope/gain_adjustment.rs"]
mod gain_adjustment;
#[path = "constraint_envelope/judge.rs"]
mod judge;
#[path = "constraint_envelope/helpers.rs"]
mod helpers;
#[path = "constraint_envelope/owned_constraint_spec.rs"]
mod owned_constraint_spec;
#[cfg(test)]
#[path = "constraint_envelope/tests.rs"]
mod tests;
#[path = "constraint_envelope/types.rs"]
mod types;

pub use check::*;
pub use composite_breach::*;
pub use constrained_candidate::*;
pub use constraint_diagnostic::*;
pub use constraint_spec::*;
pub use enforce::*;
pub use error::*;
pub use gain_adjustment::*;
pub use judge::*;
pub use helpers::*;
pub use owned_constraint_spec::*;
pub use types::*;
