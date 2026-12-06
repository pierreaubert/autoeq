
use super::helpers::PLAYBACK_POLICY_VERSION;
use super::helpers::playback_policy_version_default;
use super::types::CaptureKind;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Playback comparison descriptor binding a comparison to immutable graph,
/// stimulus, calibration, routing, and policy identities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlaybackComparison {
    /// Descriptor policy version; must equal [`PLAYBACK_POLICY_VERSION`].
    #[serde(default = "playback_policy_version_default")]
    pub policy_version: String,
    /// Immutable baseline graph identity; absent means unassessed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_graph_identity: Option<String>,
    /// Immutable candidate graph identity; absent means unassessed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_graph_identity: Option<String>,
    /// Sample rate in Hz the comparison was evaluated at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate_hz: Option<u32>,
    /// Calibration reference identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_ref: Option<String>,
    /// Source identifier the stimulus was rendered for.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source_id: String,
    /// Seat identifiers the comparison covers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seat_ids: Vec<String>,
    /// Stimulus content hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stimulus_hash: Option<String>,
    /// Processing-state label, for example `"small_signal"`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub processing_state: String,
    /// Comparison policy version.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub comparison_policy_version: String,
    /// Capture kind; acoustic and simulated kinds never interchange.
    #[serde(default)]
    pub capture_kind: CaptureKind,
}

impl Default for PlaybackComparison {
    fn default() -> Self {
        Self {
            policy_version: playback_policy_version_default(),
            baseline_graph_identity: None,
            candidate_graph_identity: None,
            sample_rate_hz: None,
            calibration_ref: None,
            source_id: String::new(),
            seat_ids: Vec::new(),
            stimulus_hash: None,
            processing_state: String::new(),
            comparison_policy_version: String::new(),
            capture_kind: CaptureKind::default(),
        }
    }
}

impl PlaybackComparison {
    /// Reason the comparison is unassessed, or `None` when the identities
    /// required for assessment are present. Missing or mismatched graph,
    /// stimulus, or calibration identities yield insufficient evidence,
    /// never a promotion.
    pub fn unassessed_reason(&self) -> Option<String> {
        if self.policy_version != PLAYBACK_POLICY_VERSION {
            return Some(format!(
                "unsupported playback policy version '{}'",
                self.policy_version
            ));
        }
        let baseline_missing = self
            .baseline_graph_identity
            .as_ref()
            .is_none_or(|identity| identity.trim().is_empty());
        let candidate_missing = self
            .candidate_graph_identity
            .as_ref()
            .is_none_or(|identity| identity.trim().is_empty());
        if baseline_missing || candidate_missing {
            return Some(String::from(
                "baseline/candidate graph identities are missing; playback evidence is unassessed",
            ));
        }
        if self.baseline_graph_identity == self.candidate_graph_identity {
            return Some(String::from(
                "baseline and candidate share one graph identity; no backend self-comparison counts as validation",
            ));
        }
        if self
            .stimulus_hash
            .as_ref()
            .is_none_or(|hash| hash.trim().is_empty())
        {
            return Some(String::from(
                "stimulus hash is missing; playback evidence is unassessed",
            ));
        }
        None
    }

    /// Whether the comparison carries the identities needed for assessment.
    pub fn is_assessed(&self) -> bool {
        self.unassessed_reason().is_none()
    }
}
