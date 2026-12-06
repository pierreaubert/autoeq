
use super::helpers::fnv1a_hex;
use super::helpers::sort_canonical;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Lifecycle stage of a decision record.
///
/// There are no aliases: a provisional record can never deserialize as a
/// final delivery claim merely because a stage field was present.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionStage {
    /// Recorded by the engine before reconciliation; not a delivery claim.
    #[default]
    Provisional,
    /// Bound to the delivered graph by workflow reconciliation.
    Final,
}

/// What the decision acts on: EQ, phase, gain, routing, or pruning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DecisionAction {
    /// Magnitude equalization.
    #[default]
    Equalize,
    /// Phase correction.
    PhaseCorrect,
    /// Gain trim or level adjustment.
    GainAdjust,
    /// Input/output routing change.
    Reroute,
    /// Filter removal or retention under a pruning budget.
    Prune,
}

/// What kind of capture backs a playback comparison (global K5 contract).
///
/// Acoustic recordings and simulated/backend renderings are distinct kinds:
/// no backend self-comparison or synthetic capture counts as real playback
/// validation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CaptureKind {
    /// Stationary impulse-response capture with a timing reference.
    StationaryIr,
    /// Spatial magnitude capture without a timing reference.
    SpatialMagnitude,
    /// Direct-sound capture.
    DirectSound,
    /// Exported-backend simulation or rendering; not an acoustic recording.
    SimulatedBackend,
    /// Capture kind not stated.
    #[default]
    Unknown,
}

/// Outcome vocabulary for listening evidence; inconclusive is not success.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ListeningResult {
    /// No trial ran or no result was recorded.
    #[default]
    Unassessed,
    /// Trials ran without meeting the preregistered benefit criteria.
    Inconclusive,
    /// Trials met the preregistered benefit criteria.
    BenefitDemonstrated,
    /// Trials met the preregistered no-benefit outcome.
    NoBenefit,
}

/// Reference to a listening-evidence protocol artifact, by identity.
///
/// No modeled perceptual score counts as a listener result here.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ListeningEvidenceDescriptor {
    /// Listening protocol identifier.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub protocol_id: String,
    /// Stimulus content hash the trials used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stimulus_hash: Option<String>,
    /// Number of completed trials, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trial_count: Option<usize>,
    /// Recorded outcome; defaults to unassessed.
    #[serde(default)]
    pub result: ListeningResult,
}

/// Immutable delivered-payload identity: canonical JSON plus a compact
/// fingerprint.
///
/// Object keys are sorted before serialization, so two payloads with
/// identical content share one identity regardless of insertion order.
/// This is the workflow-local binding target until the export lane
/// publishes the canonical X1 graph hash (handoff); the comparison
/// semantics (exact canonical equality) already match that contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GraphIdentity {
    /// Canonical (key-order-stable) JSON of the delivered payload.
    pub canonical_json: String,
    /// FNV-1a 64-bit fingerprint of the canonical JSON, hex-encoded.
    pub fingerprint: String,
}

/// Compute the immutable identity of any delivered JSON value.
///
/// The caller binds the DSP content, never the ledger itself: compute
/// over the payload with its ledger attachment cleared. Volatile
/// wall-clock fields are normalized out before hashing (see
/// [`crate::payload_binding::strip_volatile_identity_fields`]) so the
/// fingerprint binds content, not the emission moment.
pub fn canonical_value_identity(value: &serde_json::Value) -> GraphIdentity {
    let mut normalized = value.clone();
    crate::payload_binding::strip_volatile_identity_fields(&mut normalized);
    let canonical_json =
        serde_json::to_string(&sort_canonical(normalized)).expect("canonical JSON");
    let fingerprint = fnv1a_hex(&canonical_json);
    GraphIdentity {
        canonical_json,
        fingerprint,
    }
}
