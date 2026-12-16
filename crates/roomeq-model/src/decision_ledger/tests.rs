use super::correction_decision_ledger::CorrectionDecisionLedger;
use super::decision_record::DecisionRecord;
use super::decision_status::DecisionStatus;
use super::helpers::DECISION_LEDGER_VERSION;
use super::playback_comparison::PlaybackComparison;
use super::types::CaptureKind;
use super::types::DecisionStage;

fn final_record(status: DecisionStatus) -> DecisionRecord {
    DecisionRecord {
        stage: DecisionStage::Final,
        final_graph_identity: Some(String::from("graph-final-1")),
        ..DecisionRecord::example(status)
    }
}

#[test]
fn model_decision_ledger_all_states_roundtrip() {
    // Rust and JSON example per status; every status round-trips.
    for status in DecisionStatus::ALL {
        let record = final_record(status);
        assert!(record.validate().is_ok(), "validate {status:?}");
        let json = serde_json::to_value(&record).unwrap();
        let status_wire = serde_json::to_value(status).unwrap();
        assert_eq!(json["status"], status_wire, "JSON example {status:?}");
        let back: DecisionRecord = serde_json::from_value(json).unwrap();
        assert_eq!(back, record, "round-trip {status:?}");
        assert!(back.is_final_claim(), "final claim {status:?}");
    }
    let ledger = CorrectionDecisionLedger {
        acceptance_evidence: None,
        payload_binding: None,
        ledger_version: DECISION_LEDGER_VERSION.to_string(),
        decisions: DecisionStatus::ALL.map(final_record).into_iter().collect(),
        channel_summaries: Vec::new(),
    };
    assert!(ledger.validate().is_ok());
    let back: CorrectionDecisionLedger =
        serde_json::from_value(serde_json::to_value(&ledger).unwrap()).unwrap();
    assert_eq!(back, ledger);
}

#[test]
fn model_decision_center_is_not_band() {
    // A filter center is a point: it never manufactures an interval.
    let record = DecisionRecord {
        frequency_band_hz: None,
        filter_center_hz: Some(120.0),
        ..DecisionRecord::example(DecisionStatus::Applied)
    };
    assert!(record.validate().is_ok());
    assert_eq!(record.effective_band(), None);

    let banded = DecisionRecord {
        frequency_band_hz: Some([80.0, 200.0]),
        filter_center_hz: Some(120.0),
        ..DecisionRecord::example(DecisionStatus::Applied)
    };
    assert_eq!(banded.effective_band(), Some([80.0, 200.0]));

    let bad_center = DecisionRecord {
        frequency_band_hz: None,
        filter_center_hz: Some(f64::NAN),
        ..DecisionRecord::example(DecisionStatus::Applied)
    };
    assert!(bad_center.validate().is_err());
}

#[test]
fn model_decision_missing_final_identity_unverified() {
    // Provisional records stay provisional through serde: applying a
    // stage label elsewhere cannot promote them.
    let provisional = DecisionRecord::example(DecisionStatus::Applied);
    assert_eq!(provisional.stage, DecisionStage::Provisional);
    let back: DecisionRecord =
        serde_json::from_value(serde_json::to_value(&provisional).unwrap()).unwrap();
    assert_eq!(back.stage, DecisionStage::Provisional);
    assert!(!back.is_final_claim());

    // A final stage without a delivered-graph identity is unverified.
    let unbound = DecisionRecord {
        stage: DecisionStage::Final,
        final_graph_identity: None,
        ..DecisionRecord::example(DecisionStatus::Applied)
    };
    assert!(!unbound.is_final_claim());
    assert!(unbound.validate().is_err());
}

#[test]
fn model_playback_capture_kind_preserved() {
    // Acoustic and simulated capture kinds round-trip distinctly.
    for kind in [
        CaptureKind::StationaryIr,
        CaptureKind::SpatialMagnitude,
        CaptureKind::DirectSound,
        CaptureKind::SimulatedBackend,
        CaptureKind::Unknown,
    ] {
        let comparison = PlaybackComparison {
            baseline_graph_identity: Some(String::from("graph-base")),
            candidate_graph_identity: Some(String::from("graph-cand")),
            stimulus_hash: Some(String::from("stim-1")),
            capture_kind: kind,
            ..PlaybackComparison::default()
        };
        let json = serde_json::to_value(&comparison).unwrap();
        let back: PlaybackComparison = serde_json::from_value(json).unwrap();
        assert_eq!(back.capture_kind, kind, "capture kind {kind:?}");
    }

    // Missing or mismatched identities stay unassessed, never promoted.
    let missing = PlaybackComparison::default();
    assert!(!missing.is_assessed());
    assert!(missing.unassessed_reason().is_some());

    let self_comparison = PlaybackComparison {
        baseline_graph_identity: Some(String::from("graph-same")),
        candidate_graph_identity: Some(String::from("graph-same")),
        stimulus_hash: Some(String::from("stim-1")),
        capture_kind: CaptureKind::SimulatedBackend,
        ..PlaybackComparison::default()
    };
    assert!(!self_comparison.is_assessed());
}

fn fixture_ledger(name: &str) -> CorrectionDecisionLedger {
    let path = format!("../test-data/decision_ledger/{name}");
    let contents = match name {
        "accepted.json" => include_str!("../../test-data/decision_ledger/accepted.json"),
        "unchanged.json" => include_str!("../../test-data/decision_ledger/unchanged.json"),
        "rejected_with_reversion.json" => {
            include_str!("../../test-data/decision_ledger/rejected_with_reversion.json")
        }
        "insufficient_evidence.json" => {
            include_str!("../../test-data/decision_ledger/insufficient_evidence.json")
        }
        "per_seat_gap.json" => include_str!("../../test-data/decision_ledger/per_seat_gap.json"),
        "advisory.json" => include_str!("../../test-data/decision_ledger/advisory.json"),
        "constrained_partial.json" => {
            include_str!("../../test-data/decision_ledger/constrained_partial.json")
        }
        _ => panic!("unknown fixture {path}"),
    };
    let ledger: CorrectionDecisionLedger = serde_json::from_str(contents).unwrap();
    assert!(ledger.validate().is_ok(), "fixture {name} validates");
    let back: CorrectionDecisionLedger =
        serde_json::from_value(serde_json::to_value(&ledger).unwrap()).unwrap();
    assert_eq!(back, ledger, "fixture {name} round-trips");
    ledger
}

#[test]
fn decision_ledger_canonical_fixtures_roundtrip() {
    // M3 canonical fixtures are specifications: they parse through the
    // actual Rust types, validate, and round-trip losslessly.
    let accepted = fixture_ledger("accepted.json");
    assert_eq!(accepted.decisions[0].status, DecisionStatus::Applied);
    assert!(accepted.decisions[0].is_final_claim());

    let unchanged = fixture_ledger("unchanged.json");
    assert_eq!(
        unchanged.decisions[0].status,
        DecisionStatus::AlreadyAcceptable
    );

    let reverted = fixture_ledger("rejected_with_reversion.json");
    assert_eq!(reverted.decisions.len(), 2);
    assert_eq!(reverted.decisions[0].stage, DecisionStage::Provisional);
    assert_eq!(reverted.decisions[1].status, DecisionStatus::Reverted);
    assert!(
        reverted.decisions[1]
            .supersedes_ids
            .contains(&reverted.decisions[0].decision_id.clone())
    );

    let gap = fixture_ledger("per_seat_gap.json");
    assert_eq!(gap.decisions.len(), 2);
    assert_ne!(
        gap.decisions[0].status, gap.decisions[1].status,
        "per-seat gap rows stay distinct, never merged"
    );

    let advisory = fixture_ledger("advisory.json");
    assert_eq!(advisory.decisions[0].status, DecisionStatus::Advisory);
    assert_eq!(advisory.decisions[0].effective_band(), None);

    // Constrained partial correction links to its remainder record.
    let partial = fixture_ledger("constrained_partial.json");
    assert_eq!(partial.decisions.len(), 2);
    let applied = &partial.decisions[0];
    let remainder = &partial.decisions[1];
    assert_eq!(applied.status, DecisionStatus::Applied);
    assert_eq!(remainder.status, DecisionStatus::Constrained);
    assert!(
        applied
            .related_decision_ids
            .contains(&remainder.decision_id)
    );
    assert!(
        remainder
            .related_decision_ids
            .contains(&applied.decision_id)
    );

    let _ = fixture_ledger("insufficient_evidence.json");
}

