//! W2 — final decision reconciliation against the delivered graph.
//!
//! The engine records provisional K4 decisions; only workflow reconciliation
//! binds final records to the delivered graph:
//!
//! - [`canonical_graph_identity`] computes an immutable, key-order-stable
//!   identity for a [`DspGraph`](roomeq_model::DspGraph). Until the export
//!   lane publishes the canonical X1 graph hash, this workflow-local
//!   identity is the binding target; the handoff names the swap.
//! - [`reconcile_ledger`] gathers provisional records and, after rollback,
//!   structural/identity fallback, level trims, and final resource
//!   resolution, reconciles each record: retained, superseded, reverted, or
//!   unverified. Failed attempts stay in the ledger as history and can never
//!   read as delivered EQ.
//! - [`verify_final_binding`] re-checks every final delivery claim against
//!   the delivered graph. An export or package change affecting DSP
//!   invalidates the binding until verification is repeated.
//! - [`group_decision_rows`] merges adjacent rows only under the K4-exact
//!   identity/reason/evidence rules. Gaps and seat boundaries are never
//!   merged away.
//! - [`assess_output_regression`] keeps unnormalized useful-output loss
//!   visible when post-EQ display gain would hide it (F11), per measured
//!   band so unrelated-band damage is still caught (F14).
//!
//! The top-level final acceptance
//! ([`CorrectionAcceptanceReport`](roomeq_model::CorrectionAcceptanceReport))
//! stays authoritative: rejected or unchanged outputs cannot advertise
//! attempted EQ.


use roomeq_model::decision_ledger::{
    DECISION_LEDGER_VERSION, DecisionAction, DecisionRecord, DecisionStage, DecisionStatus,
};
/// Canonical delivered-payload identity lives with the ledger contract in
/// the model so the export lane can rebind carried ledgers after
/// reference rewriting without depending on workflow.
pub use roomeq_model::decision_ledger::{
    GraphIdentity, canonical_graph_identity, canonical_value_identity, graph_identity_binds,
};

mod delivered_gains;

#[path = "final_ledger/finalize.rs"]
mod finalize;
#[path = "final_ledger/group.rs"]
mod group;
#[path = "final_ledger/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "final_ledger/tests.rs"]
mod tests;
#[path = "final_ledger/types.rs"]
mod types;
#[path = "final_ledger/workflow_result_document.rs"]
mod workflow_result_document;

pub use finalize::*;
pub use group::*;
pub use helpers::*;
pub use types::*;
pub use workflow_result_document::*;

use helpers::observed;
