
use super::channel_operational_summary::ChannelOperationalSummary;
use super::channel_operational_summary::operational_summaries;
use super::correction_decision_ledger::CorrectionDecisionLedger;
use super::correction_decision_ledger::rebind_ledger_to_repackaged_graph;
use super::decision_record::DecisionRecord;
use super::decision_status::DecisionStatus;
use super::helpers::DECISION_LEDGER_VERSION;
use super::playback_comparison::PlaybackComparison;
use super::types::CaptureKind;
use super::types::DecisionAction;
use super::types::DecisionStage;
use super::types::GraphIdentity;
use super::types::canonical_value_identity;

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

#[test]
fn decision_ledger_malformed_fixtures_rejected() {
    for (name, contents) in [
        (
            "missing_ids",
            include_str!("../../test-data/decision_ledger/malformed/missing_ids.json"),
        ),
        (
            "invalid_bounds",
            include_str!("../../test-data/decision_ledger/malformed/invalid_bounds.json"),
        ),
        (
            "contradictory_final",
            include_str!("../../test-data/decision_ledger/malformed/contradictory_final.json"),
        ),
    ] {
        let ledger: CorrectionDecisionLedger = serde_json::from_str(contents).unwrap();
        assert!(ledger.validate().is_err(), "malformed fixture {name} fails");
    }
}

#[test]
fn canonical_identity_is_key_order_stable() {
    let left = serde_json::json!({"b": 1, "a": {"y": 2, "x": 1}});
    let right = serde_json::json!({"a": {"x": 1, "y": 2}, "b": 1});
    assert_eq!(
        canonical_value_identity(&left),
        canonical_value_identity(&right)
    );
    let changed = serde_json::json!({"a": {"x": 1, "y": 2}, "b": 2});
    assert_ne!(
        canonical_value_identity(&changed).fingerprint,
        canonical_value_identity(&left).fingerprint
    );
}

/// Rebinding refreshes Final rows to the repackaged fingerprint and
/// leaves provisional history untouched.
#[test]
fn rebind_refreshes_final_rows_only() {
    let mut ledger = fixture_ledger("accepted.json");
    let flown: Vec<(String, DecisionStage, Option<String>)> = ledger
        .decisions
        .iter()
        .map(|record| {
            (
                record.decision_id.clone(),
                record.stage,
                record.final_graph_identity.clone(),
            )
        })
        .collect();
    assert!(
        flown
            .iter()
            .any(|(_, stage, _)| *stage == DecisionStage::Final),
        "fixture needs a Final row"
    );
    let repackaged = GraphIdentity {
        canonical_json: String::from("{}"),
        fingerprint: String::from("abc123abc123abc1"),
    };
    rebind_ledger_to_repackaged_graph(&mut ledger, &repackaged).unwrap();
    assert!(ledger.validate().is_ok());
    for (id, stage, _) in &flown {
        let record = ledger
            .decisions
            .iter()
            .find(|record| &record.decision_id == id)
            .unwrap();
        assert_eq!(&record.stage, stage);
        if record.is_final_claim() {
            assert_eq!(
                record.final_graph_identity.as_deref(),
                Some("abc123abc123abc1")
            );
        }
    }
}

fn summary_record(
    id: &str,
    channel: &str,
    status: DecisionStatus,
    action: DecisionAction,
    stage: DecisionStage,
) -> DecisionRecord {
    let mut record = DecisionRecord::example(status);
    record.decision_id = id.to_owned();
    record.logical_input = channel.to_owned();
    record.physical_output = channel.to_owned();
    record.action = action;
    record.stage = stage;
    record.final_graph_identity = if stage == DecisionStage::Final {
        Some(String::from("graph-final-1"))
    } else {
        None
    };
    record
}

#[test]
fn model_operational_summary_counts_only_final_equalize_scope() {
    // Delivered: Applied + AlreadyAcceptable + Constrained. Reverted,
    // InsufficientEvidence, OutsideScope, and Unresolved scope lower the
    // share; provisional history and non-EQ actions never enter it.
    let decisions = vec![
        summary_record(
            "applied",
            "L",
            DecisionStatus::Applied,
            DecisionAction::Equalize,
            DecisionStage::Final,
        ),
        summary_record(
            "acceptable",
            "L",
            DecisionStatus::AlreadyAcceptable,
            DecisionAction::Equalize,
            DecisionStage::Final,
        ),
        summary_record(
            "constrained",
            "L",
            DecisionStatus::Constrained,
            DecisionAction::Equalize,
            DecisionStage::Final,
        ),
        summary_record(
            "reverted",
            "L",
            DecisionStatus::Reverted,
            DecisionAction::Equalize,
            DecisionStage::Final,
        ),
        summary_record(
            "weak",
            "L",
            DecisionStatus::InsufficientEvidence,
            DecisionAction::Equalize,
            DecisionStage::Final,
        ),
        summary_record(
            "out",
            "L",
            DecisionStatus::OutsideScope,
            DecisionAction::Equalize,
            DecisionStage::Final,
        ),
        summary_record(
            "open",
            "L",
            DecisionStatus::Unresolved,
            DecisionAction::Equalize,
            DecisionStage::Final,
        ),
        summary_record(
            "provisional",
            "L",
            DecisionStatus::Applied,
            DecisionAction::Equalize,
            DecisionStage::Provisional,
        ),
        summary_record(
            "gain",
            "L",
            DecisionStatus::Applied,
            DecisionAction::GainAdjust,
            DecisionStage::Final,
        ),
        summary_record(
            "phase",
            "L",
            DecisionStatus::Applied,
            DecisionAction::PhaseCorrect,
            DecisionStage::Final,
        ),
        summary_record(
            "r-other",
            "R",
            DecisionStatus::Applied,
            DecisionAction::Equalize,
            DecisionStage::Final,
        ),
    ];
    let summaries = operational_summaries(&decisions);
    assert_eq!(summaries.len(), 2);
    assert_eq!(summaries[0].channel, "L");
    assert_eq!(summaries[0].decided_equalize, 7);
    assert_eq!(summaries[0].delivered_equalize, 3);
    assert!((summaries[0].operational_response_pct.unwrap() - 100.0 * 3.0 / 7.0).abs() < 1e-12);
    assert_eq!(summaries[1].channel, "R");
    assert!((summaries[1].operational_response_pct.unwrap() - 100.0).abs() < 1e-12);
    for summary in &summaries {
        assert!(summary.validate().is_ok());
    }
}

#[test]
fn model_operational_summary_excludes_superseded_scope() {
    // A rolled-back candidate stays provisional history; its final
    // Reverted successor supersedes it and counts as undecided scope.
    let mut candidate = summary_record(
        "candidate",
        "L",
        DecisionStatus::Applied,
        DecisionAction::Equalize,
        DecisionStage::Provisional,
    );
    candidate.final_graph_identity = None;
    let mut reverted = summary_record(
        "candidate-reverted",
        "L",
        DecisionStatus::Reverted,
        DecisionAction::Equalize,
        DecisionStage::Final,
    );
    reverted.supersedes_ids = vec![String::from("candidate")];
    let summaries = operational_summaries(&[candidate, reverted]);
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].decided_equalize, 1);
    assert_eq!(summaries[0].delivered_equalize, 0);
    assert_eq!(summaries[0].operational_response_pct, Some(0.0));
}

#[test]
fn model_operational_summary_empty_scope_has_no_entry() {
    // No decided final equalization scope: no entry, so viewers render
    // pending instead of inventing 100%.
    let decisions = vec![
        summary_record(
            "gain",
            "L",
            DecisionStatus::Applied,
            DecisionAction::GainAdjust,
            DecisionStage::Final,
        ),
        summary_record(
            "provisional",
            "L",
            DecisionStatus::Applied,
            DecisionAction::Equalize,
            DecisionStage::Provisional,
        ),
    ];
    assert!(operational_summaries(&decisions).is_empty());
    assert!(operational_summaries(&[]).is_empty());
}

#[test]
fn model_channel_summary_validation_rejects_incoherent_shares() {
    let mut summary = ChannelOperationalSummary {
        channel: String::from("L"),
        operational_response_pct: Some(50.0),
        decided_equalize: 2,
        delivered_equalize: 1,
    };
    assert!(summary.validate().is_ok());
    summary.channel = String::from("  ");
    assert!(summary.validate().is_err());
    summary.channel = String::from("L");
    summary.delivered_equalize = 3;
    assert!(summary.validate().is_err());
    summary.delivered_equalize = 1;
    summary.decided_equalize = 0;
    assert!(summary.validate().is_err());
    summary.operational_response_pct = None;
    summary.delivered_equalize = 0;
    assert!(summary.validate().is_ok());
    summary.decided_equalize = 2;
    assert!(summary.validate().is_err());
    summary.operational_response_pct = Some(f64::NAN);
    assert!(summary.validate().is_err());
}

#[test]
fn model_ledger_with_summaries_roundtrips_and_validates() {
    let decisions = vec![summary_record(
        "applied",
        "L",
        DecisionStatus::Applied,
        DecisionAction::Equalize,
        DecisionStage::Final,
    )];
    let ledger = CorrectionDecisionLedger {
        acceptance_evidence: None,
        payload_binding: None,
        ledger_version: DECISION_LEDGER_VERSION.to_string(),
        decisions,
        channel_summaries: operational_summaries(&[]),
    };
    assert!(ledger.validate().is_ok());
    let mut with_summary = ledger.clone();
    with_summary.channel_summaries = operational_summaries(&ledger.decisions);
    assert!(with_summary.validate().is_ok());
    let back: CorrectionDecisionLedger =
        serde_json::from_value(serde_json::to_value(&with_summary).unwrap()).unwrap();
    assert_eq!(back, with_summary);
    assert_eq!(back.channel_summaries.len(), 1);
    // Legacy JSON without the additive field stays readable.
    let legacy = serde_json::to_value(&ledger).unwrap();
    assert!(
        legacy.get("channel_summaries").is_none()
            || legacy["channel_summaries"]
                .as_array()
                .is_some_and(Vec::is_empty)
    );
    let reread: CorrectionDecisionLedger = serde_json::from_value(legacy).unwrap();
    assert!(reread.channel_summaries.is_empty());
    // Duplicate channel entries fail closed.
    let mut dup = with_summary.clone();
    dup.channel_summaries.push(dup.channel_summaries[0].clone());
    assert!(dup.validate().is_err());
}
