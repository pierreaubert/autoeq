//! Property-based tests for `roomeq-cli` outcome mapping, legacy conversion, and validation.

use proptest::prelude::*;
use roomeq_cli::convert_recording::convert_legacy_str_to_room_config;
use roomeq_cli::roomeq::{
    exit_code_for_outcome, playback_approved, summarize_final_decision,
    validate_config_file_with_context,
};
use roomeq_cli::verification::verification_status_for_outcome;
use roomeq_model::RoomEqOutcome;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

fn outcome_strategy() -> impl Strategy<Value = Option<RoomEqOutcome>> {
    prop_oneof![
        Just(None),
        Just(Some(RoomEqOutcome::Accepted)),
        Just(Some(RoomEqOutcome::Unchanged)),
        Just(Some(RoomEqOutcome::SafeFallback)),
        Just(Some(RoomEqOutcome::Rejected)),
        Just(Some(RoomEqOutcome::InsufficientEvidence)),
    ]
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn outcome_exit_code_and_playback_approval_are_consistent(outcome in outcome_strategy()) {
        let code = exit_code_for_outcome(outcome);
        let approved = playback_approved(outcome);
        let status = verification_status_for_outcome(outcome);
        prop_assert!(!status.is_empty());
        if matches!(outcome, Some(RoomEqOutcome::Rejected)) {
            prop_assert!(!approved);
            prop_assert_ne!(code, 0);
        }
        if matches!(outcome, Some(RoomEqOutcome::Accepted)) {
            prop_assert!(approved);
            prop_assert_eq!(code, 0);
        }
    }

    #[test]
    fn convert_legacy_rejects_arbitrary_non_json_strings(raw in "[^\\{\\}]{0,128}") {
        prop_assert!(convert_legacy_str_to_room_config(&raw).is_err());
    }

    #[test]
    fn validate_config_file_rejects_missing_paths(name in "[a-z0-9_]{1,24}") {
        let missing = std::path::PathBuf::from(format!("/nonexistent_roomeq_dir/{name}.json"));
        prop_assert!(validate_config_file_with_context(&missing, None).is_err());
    }
}

#[test]
fn summarize_final_decision_handles_none_cleanly() {
    let summary = summarize_final_decision(None, None);
    assert!(!format!("{summary:?}").is_empty());
}
