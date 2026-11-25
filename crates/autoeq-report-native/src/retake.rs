//! Resolves a field retake to one explicitly registered acquisition.

// Rust guideline compliant 2026-10-09
use autoeq_report_wasm::field_verification::{FieldRetakeRequest, RetakeRole};
use serde::{Deserialize, Serialize};

/// A capture route explicitly registered for one rig, source and seat.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisteredAcquisition {
    pub source_id: String,
    pub seat_id: String,
    pub acquisition_id: String,
    pub output_device_id: String,
    pub input_device_id: String,
    pub output_channel: u16,
    pub input_channel: u16,
}

/// The current capture session and its explicitly registered routes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetakeContext {
    pub rig_id: String,
    pub capture_session_id: String,
    /// Confirmed active preset identity; `None` cannot authorize a retake.
    #[serde(default)]
    pub active_preset_id: Option<String>,
    /// True while capture is already active.
    #[serde(default)]
    pub capture_active: bool,
    pub acquisitions: Vec<RegisteredAcquisition>,
}

/// A resolved acquisition, ready for user review before starting capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRetake {
    pub rig_id: String,
    pub capture_session_id: String,
    pub role: RetakeRole,
    pub preset_id: String,
    pub candidate_id: String,
    pub acquisition: RegisteredAcquisition,
}

/// Bind a registered capture session to its inputs and imported source addresses.
#[must_use]
pub fn capture_session_identity(snapshot: &serde_json::Value) -> String {
    autoeq_core::payload_binding::PayloadBinding::new(snapshot, "sotf.retake.capture-session/v1")
        .sha256
}

/// Resolve one request without mutating capture or starting playback.
///
/// # Errors
/// Rejects an active recording, unknown identities, ambiguous routes, and stale presets.
pub fn resolve_retake(
    request: &FieldRetakeRequest,
    context: &RetakeContext,
) -> Result<ResolvedRetake, String> {
    if context.capture_active {
        return Err("A capture is already active".into());
    }
    if request.rig_id.trim().is_empty()
        || request.source_id.trim().is_empty()
        || request.seat_id.trim().is_empty()
        || request.preset_id.trim().is_empty()
        || request.candidate_id.trim().is_empty()
        || context.capture_session_id.trim().is_empty()
    {
        return Err("Retake identities must be known".into());
    }
    if context.rig_id != request.rig_id {
        return Err("The active capture session belongs to another rig".into());
    }
    if request.reason.trim().is_empty() {
        return Err("The retake request has no recorded reason".into());
    }
    if (request.role == RetakeRole::Candidate && request.preset_id != request.candidate_id)
        || (matches!(
            request.role,
            RetakeRole::Baseline | RetakeRole::BaselineRepeat
        ) && request.preset_id == request.candidate_id)
    {
        return Err("The requested preset does not match the comparison arm".into());
    }
    if context.active_preset_id.as_deref() != Some(&request.preset_id) {
        return Err("The active preset is unknown or differs from the requested arm".into());
    }
    let mut matches = context
        .acquisitions
        .iter()
        .filter(|route| route.source_id == request.source_id && route.seat_id == request.seat_id);
    let route = matches.next().ok_or_else(|| {
        format!(
            "No registered acquisition for source {} at seat {}",
            request.source_id, request.seat_id
        )
    })?;
    if matches.next().is_some() {
        return Err("The registered acquisition is ambiguous".into());
    }
    if route.acquisition_id.trim().is_empty()
        || route.output_device_id.trim().is_empty()
        || route.input_device_id.trim().is_empty()
    {
        return Err("The registered acquisition has incomplete device identities".into());
    }
    Ok(ResolvedRetake {
        rig_id: request.rig_id.clone(),
        capture_session_id: context.capture_session_id.clone(),
        role: request.role,
        preset_id: request.preset_id.clone(),
        candidate_id: request.candidate_id.clone(),
        acquisition: route.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> FieldRetakeRequest {
        FieldRetakeRequest {
            rig_id: "rig-a".into(),
            source_id: "left".into(),
            seat_id: "seat-a".into(),
            role: RetakeRole::Candidate,
            preset_id: "candidate".into(),
            candidate_id: "candidate".into(),
            reason: "candidate take missing".into(),
        }
    }
    fn context() -> RetakeContext {
        RetakeContext {
            rig_id: "rig-a".into(),
            capture_session_id: "session-a".into(),
            active_preset_id: Some("candidate".into()),
            capture_active: false,
            acquisitions: vec![RegisteredAcquisition {
                source_id: "left".into(),
                seat_id: "seat-a".into(),
                acquisition_id: "take-a".into(),
                output_device_id: "out".into(),
                input_device_id: "in".into(),
                output_channel: 0,
                input_channel: 1,
            }],
        }
    }
    #[test]
    fn resolves_only_the_registered_acquisition_without_starting_capture() {
        let c = context();
        let found = resolve_retake(&request(), &c).unwrap();
        assert_eq!(found.acquisition.acquisition_id, "take-a");
        assert!(!c.capture_active);
        let mut wrong = c.clone();
        wrong.rig_id = "rig-b".into();
        assert!(resolve_retake(&request(), &wrong).is_err());
        let mut wrong = c.clone();
        wrong.active_preset_id = Some("old".into());
        assert!(resolve_retake(&request(), &wrong).is_err());
        let mut wrong = c.clone();
        wrong.capture_active = true;
        assert!(resolve_retake(&request(), &wrong).is_err());
        let mut wrong = c.clone();
        wrong.acquisitions[0].seat_id = "unknown".into();
        assert!(resolve_retake(&request(), &wrong).is_err());
        let mut wrong = c.clone();
        wrong.acquisitions[0].source_id = "right".into();
        assert!(resolve_retake(&request(), &wrong).is_err());
        let mut wrong_request = request();
        wrong_request.role = RetakeRole::Baseline;
        assert!(resolve_retake(&wrong_request, &c).is_err());
        let mut wrong = c;
        wrong.acquisitions.push(wrong.acquisitions[0].clone());
        assert!(resolve_retake(&request(), &wrong).is_err());
    }
}
