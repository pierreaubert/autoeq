
use super::decision_status::DecisionStatus;
use super::helpers::DECISION_LEDGER_VERSION;
use super::helpers::decision_ledger_version_default;
use super::observed_quantity::ObservedQuantity;
use super::types::DecisionAction;
use super::types::DecisionStage;
use crate::AssessmentConfidence;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One versioned correction decision record (global K4 contract).
///
/// A constrained solution that still contains an applied partial correction
/// is represented as linked records via `related_decision_ids`, and a
/// rollback as a superseding record via `supersedes_ids`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DecisionRecord {
    /// Stable decision identifier; must be nonempty to validate.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub decision_id: String,
    /// Ledger version; must equal [`DECISION_LEDGER_VERSION`].
    #[serde(default = "decision_ledger_version_default")]
    pub ledger_version: String,
    /// Provisional (engine) or final (workflow-reconciled).
    #[serde(default)]
    pub stage: DecisionStage,
    /// Logical input identity, for example `"stereo"`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub logical_input: String,
    /// Physical output identity, for example `"sub-1"`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub physical_output: String,
    /// Stable measurement reference IDs behind the decision.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measurement_refs: Vec<String>,
    /// Seat reference IDs behind the decision.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seat_refs: Vec<String>,
    /// Explicit overlapping frequency interval in Hz, when the decision is
    /// band-scoped. Never inferred from `filter_center_hz`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_band_hz: Option<[f64; 2]>,
    /// Filter center frequency in Hz, when the decision concerns one filter.
    /// This is a point, not an interval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_center_hz: Option<f64>,
    /// What the decision acts on.
    #[serde(default)]
    pub action: DecisionAction,
    /// Pinned status vocabulary.
    #[serde(default)]
    pub status: DecisionStatus,
    /// Machine-readable reason codes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reason_codes: Vec<String>,
    /// Observed quantities with units; a numerical observation, not a diagnosis.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub observed: Vec<ObservedQuantity>,
    /// Applied limits with units.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub limits: Vec<ObservedQuantity>,
    /// Stable evidence reference IDs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_refs: Vec<String>,
    /// Confidence in the acoustic diagnosis, if any.
    #[serde(default)]
    pub confidence: AssessmentConfidence,
    /// Linked record IDs (for example an applied partial linked to its
    /// constrained remainder).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub related_decision_ids: Vec<String>,
    /// Superseded record IDs (for example a candidate superseded by rollback).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supersedes_ids: Vec<String>,
    /// Immutable delivered-graph identity. Required for final delivery
    /// claims; provisional records leave it absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_graph_identity: Option<String>,
}

impl DecisionRecord {
    /// Minimal example record for one status, used by tests and documentation.
    pub fn example(status: DecisionStatus) -> Self {
        Self {
            decision_id: format!("example-{}", serde_json::to_value(status).unwrap()),
            ledger_version: decision_ledger_version_default(),
            stage: DecisionStage::Provisional,
            logical_input: String::from("stereo"),
            physical_output: String::from("main-l"),
            measurement_refs: vec![String::from("meas-1")],
            seat_refs: vec![String::from("seat-a")],
            frequency_band_hz: Some([40.0, 400.0]),
            filter_center_hz: None,
            action: DecisionAction::Equalize,
            status,
            reason_codes: vec![String::from("example")],
            observed: vec![ObservedQuantity {
                name: String::from("post_p95_abs_residual_db"),
                value: 3.0,
                unit: String::from("db"),
            }],
            limits: vec![ObservedQuantity {
                name: String::from("max_post_p95_abs_residual_db"),
                value: 6.0,
                unit: String::from("db"),
            }],
            evidence_refs: vec![String::from("ev-1")],
            confidence: AssessmentConfidence::Unknown,
            related_decision_ids: Vec::new(),
            supersedes_ids: Vec::new(),
            final_graph_identity: None,
        }
    }

    /// The explicitly declared band only. A filter center never manufactures
    /// an interval: records with a center but no band return `None`.
    pub fn effective_band(&self) -> Option<[f64; 2]> {
        self.frequency_band_hz
    }

    /// Whether this record is a verified final delivery claim: final stage
    /// bound to a stated delivered-graph identity.
    pub fn is_final_claim(&self) -> bool {
        self.stage == DecisionStage::Final
            && self
                .final_graph_identity
                .as_ref()
                .is_some_and(|identity| !identity.trim().is_empty())
    }

    /// Structural check: version, IDs, bands, finiteness, and finality
    /// binding. Rejected runs keep attempted records; only final delivery
    /// claims require a graph identity.
    ///
    /// # Errors
    ///
    /// Returns a reason for unknown versions, empty IDs, nonfinite or
    /// unordered bands, nonfinite quantities, or a final stage without a
    /// delivered-graph identity.
    pub fn validate(&self) -> Result<(), String> {
        if self.ledger_version != DECISION_LEDGER_VERSION {
            return Err(format!(
                "unsupported decision ledger version '{}'; expected '{}'",
                self.ledger_version, DECISION_LEDGER_VERSION
            ));
        }
        if self.decision_id.trim().is_empty() {
            return Err(String::from("decision_id must not be empty"));
        }
        if self.logical_input.trim().is_empty() {
            return Err(String::from("decision logical_input must not be empty"));
        }
        if self.physical_output.trim().is_empty() {
            return Err(String::from("decision physical_output must not be empty"));
        }
        if let Some(band_hz) = self.frequency_band_hz
            && (!band_hz[0].is_finite()
                || !band_hz[1].is_finite()
                || band_hz[0] <= 0.0
                || band_hz[1] <= band_hz[0])
        {
            return Err(format!(
                "frequency_band_hz must satisfy 0 < lo < hi with finite bounds (got [{}, {}])",
                band_hz[0], band_hz[1]
            ));
        }
        if let Some(center_hz) = self.filter_center_hz
            && (!center_hz.is_finite() || center_hz <= 0.0)
        {
            return Err(format!(
                "filter_center_hz must be finite and positive (got {center_hz})"
            ));
        }
        for quantity in self.observed.iter().chain(self.limits.iter()) {
            quantity.validate()?;
        }
        if self.stage == DecisionStage::Final && !self.is_final_claim() {
            return Err(String::from(
                "final-stage decisions require a delivered-graph identity; provisional records cannot stand as final claims",
            ));
        }
        Ok(())
    }
}
