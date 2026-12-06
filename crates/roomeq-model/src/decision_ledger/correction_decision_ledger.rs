
use super::channel_operational_summary::ChannelOperationalSummary;
use super::decision_record::DecisionRecord;
use super::helpers::DECISION_LEDGER_VERSION;
use super::helpers::decision_ledger_version_default;
use super::types::GraphIdentity;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Ordered set of decision records with a pinned ledger version.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CorrectionDecisionLedger {
    /// Supplemental quality views, independently bound to this ledger's graph.
    /// Absent in legacy outputs; never promotes a correction or playback verdict.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acceptance_evidence: Option<crate::acceptance_evidence::AcceptanceEvidence>,
    /// Recomputable payload binding for report consumers; absent in legacy files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload_binding: Option<crate::payload_binding::PayloadBinding>,
    /// Ledger version; must equal [`DECISION_LEDGER_VERSION`].
    #[serde(default = "decision_ledger_version_default")]
    pub ledger_version: String,
    /// Decision records in insertion order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decisions: Vec<DecisionRecord>,
    /// Per-channel delivered-scope shares (req R6 `operational_room_response_pct`).
    /// Derived from the final records above at reconciliation time; absent in
    /// legacy outputs. A channel with no decided final equalization scope has
    /// no entry here, which viewers render as pending, never as 100%.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channel_summaries: Vec<ChannelOperationalSummary>,
}

impl CorrectionDecisionLedger {
    /// Check version, per-record validity, and decision-ID uniqueness.
    ///
    /// # Errors
    ///
    /// Returns a reason for unknown versions, invalid records, or duplicate
    /// decision IDs. Seat/channel gaps stay visible: rows are never merged.
    pub fn validate(&self) -> Result<(), String> {
        if self.ledger_version != DECISION_LEDGER_VERSION {
            return Err(format!(
                "unsupported decision ledger version '{}'; expected '{}'",
                self.ledger_version, DECISION_LEDGER_VERSION
            ));
        }
        if let Some(evidence) = &self.acceptance_evidence {
            let graph = self
                .payload_binding
                .as_ref()
                .map_or(evidence.binding.graph_identity.as_str(), |binding| {
                    binding.graph_identity.as_str()
                });
            if !evidence.matches(graph) {
                return Err("acceptance evidence payload or graph binding is stale".into());
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for decision in &self.decisions {
            decision.validate()?;
            if !seen.insert(decision.decision_id.clone()) {
                return Err(format!("duplicate decision_id '{}'", decision.decision_id));
            }
        }
        let mut channels = std::collections::BTreeSet::new();
        for summary in &self.channel_summaries {
            summary.validate()?;
            if !channels.insert(summary.channel.clone()) {
                return Err(format!("duplicate channel summary '{}'", summary.channel));
            }
        }
        Ok(())
    }
}

/// Rebind a carried ledger to repackaged bytes.
///
/// Reference rewriting (package-local sidecar names) changes the shipped
/// JSON without changing the processing the ledger accepted. Carried
/// Final rows are rebound to the repackaged payload instead of shipping
/// a stale fingerprint; rows without a binding (provisional history)
/// are untouched.
///
/// # Errors
///
/// Returns a reason when the rebound ledger does not validate.
pub fn rebind_ledger_to_repackaged_graph(
    ledger: &mut CorrectionDecisionLedger,
    repackaged_identity: &GraphIdentity,
) -> Result<(), String> {
    // The packaging caller must bind its exact rewritten payload again.
    ledger.payload_binding = None;
    for record in &mut ledger.decisions {
        if record.is_final_claim() {
            record.final_graph_identity = Some(repackaged_identity.fingerprint.clone());
        }
    }
    ledger.validate()
}
