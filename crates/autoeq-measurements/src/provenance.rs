//! Versioned provenance sidecars for measurement curves.
//!
//! Numerical DSP continues to operate on [`Curve`].  These wrappers carry the
//! evidence required to trace a curve across ingestion and workflow boundaries.


/// How the underlying acoustic data was captured.
///
/// Reuses core contract K1 [`autoeq_core::evidence::CaptureKind`] verbatim:
/// stationary IR (full impulse-response timing), spatial magnitude (no
/// stationary timing reference), direct sound, or unknown. Unknown is the
/// default and means no temporal/coherent claim may be derived. Shared
/// (not duplicated) per the G2 mapping record in
/// `reviews/plan-20260921.md` §4; the serialized form is unchanged.
pub use autoeq_core::evidence::CaptureKind;

#[path = "provenance/consts.rs"]
mod consts;
#[path = "provenance/error.rs"]
mod error;
#[path = "provenance/measurement_evidence.rs"]
mod measurement_evidence;
#[path = "provenance/measurement_provenance.rs"]
mod measurement_provenance;
#[path = "provenance/measurement_record.rs"]
mod measurement_record;
#[path = "provenance/measurement_rig_identity.rs"]
mod measurement_rig_identity;
#[path = "provenance/measurement_set.rs"]
mod measurement_set;
#[path = "provenance/helpers.rs"]
mod helpers;
#[path = "provenance/read.rs"]
mod read;
#[path = "provenance/schema.rs"]
mod schema;
#[cfg(test)]
#[path = "provenance/tests.rs"]
mod tests;
#[path = "provenance/types.rs"]
mod types;
#[path = "provenance/validation_report.rs"]
mod validation_report;

pub use consts::*;
pub use error::*;
pub use measurement_evidence::*;
pub use measurement_provenance::*;
pub use measurement_record::*;
pub use measurement_rig_identity::*;
pub use measurement_set::*;
pub use helpers::*;
pub use read::*;
pub use types::*;
pub use validation_report::*;
