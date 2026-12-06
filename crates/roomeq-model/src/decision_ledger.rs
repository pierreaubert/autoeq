//! K4 correction decision ledger and K5 playback/model-reference/listening
//! descriptors: additive versioned types only.
//!
//! Engine stages record [`DecisionStage::Provisional`] entries; only workflow
//! reconciliation binds [`DecisionStage::Final`] records to the delivered
//! graph. [`crate::CorrectionAcceptanceReport`] stays the authoritative
//! acceptance record: this ledger never renames or replaces its states.
//! A filter-center frequency is not a frequency interval
//! ([`DecisionRecord::effective_band`]).
//!
//! These types must not import `roomeq-quality`; that would create a
//! dependency cycle. Quality owns evaluation, this crate owns the record.


pub use crate::output::{canonical_graph_identity, graph_identity_binds};

#[path = "decision_ledger/channel_operational_summary.rs"]
mod channel_operational_summary;
#[path = "decision_ledger/correction_decision_ledger.rs"]
mod correction_decision_ledger;
#[path = "decision_ledger/decision_record.rs"]
mod decision_record;
#[path = "decision_ledger/decision_status.rs"]
mod decision_status;
#[path = "decision_ledger/helpers.rs"]
mod helpers;
#[path = "decision_ledger/model_reference_descriptor.rs"]
mod model_reference_descriptor;
#[path = "decision_ledger/observed_quantity.rs"]
mod observed_quantity;
#[path = "decision_ledger/playback_comparison.rs"]
mod playback_comparison;
#[cfg(test)]
#[path = "decision_ledger/tests.rs"]
mod tests;
#[path = "decision_ledger/types.rs"]
mod types;

pub use channel_operational_summary::*;
pub use correction_decision_ledger::*;
pub use decision_record::*;
pub use decision_status::*;
pub use helpers::*;
pub use model_reference_descriptor::*;
pub use observed_quantity::*;
pub use playback_comparison::*;
pub use types::*;
