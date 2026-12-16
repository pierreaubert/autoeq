use super::capture::coherent_capture_clock_reason;
use super::evidence::evidence_section;
use serde_json::json;

#[test]
fn playback_does_not_infer_binding_from_acceptance_flags() {
    assert!(evidence_section(&json!({"builder":"playback_status","metadata":{"correction_acceptance":{"outcome":"accepted","accepted":true,"decision":"accepted"}}})).is_err());
    let html = evidence_section(&json!({"builder":"playback_status","metadata":{"correction_acceptance":{"outcome":"accepted","accepted":true,"decision":"accepted"}},"binding_verified":false,"binding_reason":"member hash mismatch"})).unwrap();
    assert!(
        html.as_str()
            .unwrap()
            .contains("Not approved for playback.")
    );
}

#[test]
fn coherent_clock_gate_resolves_saved_sources_and_fails_closed() {
    let data = json!({
        "system":{"speakers":{"L":"left_source","R":"right_source"}},
        "speakers":{"left_source":{},"right_source":{}}
    });
    assert_eq!(
        coherent_capture_clock_reason(&data, ["L", "R"]).as_deref(),
        Some("left_source: per-microphone clock bounds are unavailable")
    );
    assert_eq!(
        coherent_capture_clock_reason(&data, ["L", "L"]).as_deref(),
        Some("two distinct output channels are required")
    );
    let missing_source = json!({"speakers":{}});
    assert_eq!(
        coherent_capture_clock_reason(&missing_source, ["L", "R"]).as_deref(),
        Some("capture provenance is unavailable for L")
    );
}
