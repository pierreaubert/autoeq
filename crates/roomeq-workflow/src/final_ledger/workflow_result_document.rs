
use super::helpers::RECONCILIATION_POLICY_VERSION;
use crate::evidence_intake::WorkflowOutcome;
use roomeq_model::CorrectionAcceptanceReport;
#[doc = " Canonical delivered-payload identity lives with the ledger contract in"]
#[doc = " the model so the export lane can rebind carried ledgers after"]
#[doc = " reference rewriting without depending on workflow."]
pub use roomeq_model::decision_ledger::GraphIdentity;
use roomeq_model::decision_ledger::{CorrectionDecisionLedger, DecisionStatus};
use serde::{Deserialize, Serialize};

/// Final result document handed to root R3 and the CLI.
///
/// `outcome` uses the stable states (accepted/unchanged/safe_fallback/rejected/
/// unknown). Unknown covers insufficient evidence; failures stay in the
/// ledger as history but never read as delivered EQ.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkflowResultDocument {
    /// R3 vocabulary: accepted, unchanged, safe_fallback, rejected, unknown.
    pub outcome: WorkflowOutcome,
    /// Fingerprint of the delivered graph this result describes.
    pub graph_fingerprint: String,
    /// Reconciliation policy version.
    pub reconciliation_policy: String,
    /// Final delivery-claim records (bound to the graph).
    pub applied_final_ids: Vec<String>,
    /// Historical records (provisional attempts, reversions, trims).
    pub history_ids: Vec<String>,
    /// Unassessed items with reasons (missing/mismatched evidence).
    pub unassessed: Vec<String>,
}

impl WorkflowResultDocument {
    /// Build the result from a reconciled ledger and its final acceptance.
    /// Rejected or unchanged acceptance can never yield an accepted result,
    /// no matter how many provisional records claim a benefit.
    pub fn from_ledger(
        ledger: &CorrectionDecisionLedger,
        graph: &GraphIdentity,
        acceptance: &CorrectionAcceptanceReport,
    ) -> Self {
        let mut report = acceptance.clone();
        report.refresh_outcome();
        let mut outcome = WorkflowOutcome::from_room_outcome(report.derived_outcome());
        let mut applied_final_ids = Vec::new();
        let mut history_ids = Vec::new();
        let mut unassessed = Vec::new();
        for record in &ledger.decisions {
            if record.is_final_claim()
                && matches!(
                    record.status,
                    DecisionStatus::Applied
                        | DecisionStatus::AlreadyAcceptable
                        | DecisionStatus::Constrained
                )
            {
                applied_final_ids.push(record.decision_id.clone());
            } else {
                history_ids.push(record.decision_id.clone());
            }
            if record.status == DecisionStatus::Unresolved
                || record.status == DecisionStatus::InsufficientEvidence
            {
                unassessed.push(format!(
                    "{}: {}",
                    record.decision_id,
                    record
                        .reason_codes
                        .first()
                        .cloned()
                        .unwrap_or_else(|| String::from("unassessed"))
                ));
            }
        }
        // The acceptance record is authoritative: without an accepted
        // decision, attempted EQ is history, never delivery.
        if outcome == WorkflowOutcome::Accepted && applied_final_ids.is_empty() {
            outcome = WorkflowOutcome::Unknown;
            unassessed.push(String::from(
                "acceptance claims delivery but no final record is bound to the graph",
            ));
        }
        WorkflowResultDocument {
            outcome,
            graph_fingerprint: graph.fingerprint.clone(),
            reconciliation_policy: RECONCILIATION_POLICY_VERSION.to_string(),
            applied_final_ids,
            history_ids,
            unassessed,
        }
    }
}
