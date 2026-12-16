use roomeq_model::DspGraph;

use super::finalize::finalize_result_ledger;
use super::helpers::observed;
use super::helpers::processing_snapshot;
use super::helpers::verify_final_binding;
use super::types::ReconciliationEvents;
use super::types::reconcile_ledger;

use super::*;
use roomeq_model::decision_ledger::{DecisionRecord, DecisionStatus};

#[test]
fn roadmap_correction_joint_phase_requires_every_resource() {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    let mut candidate = provisional_applied("joint-phase", "left", None);
    candidate.action = DecisionAction::PhaseCorrect;
    candidate.evidence_refs.extend([
        "phase-fir:first.wav".to_owned(),
        "phase-fir:second.wav".to_owned(),
    ]);
    result.metadata.provisional_decisions.push(candidate);
    result.channels.get_mut("left").unwrap().plugins =
        vec![roomeq_engine::output::create_convolution_plugin(
            "first.wav",
        )];
    let processing = processing_snapshot(&result).unwrap();
    finalize_result_ledger(&mut result, &processing, 48000.0).unwrap();
    let output = result.to_dsp_chain_output();
    let ledger = output.correction_decisions.as_ref().unwrap();
    assert!(
        !ledger.decisions.iter().any(|record| {
            record.action == DecisionAction::PhaseCorrect
                && record.stage == DecisionStage::Final
                && record.status == DecisionStatus::Applied
        }),
        "one surviving FIR cannot prove a joint phase operation survived"
    );
}

#[test]
fn amendment4_final_ledger_refuses_negative_shipped_delay() {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .push(roomeq_engine::output::create_delay_plugin(-1.5));
    let processing = processing_snapshot(&result).unwrap();
    let error = finalize_result_ledger(&mut result, &processing, 48_000.0)
        .expect_err("negative shipped delay must fail closed");
    assert!(
        error.contains("unresolved causal delay"),
        "unexpected refusal: {error}"
    );
}

#[test]
fn roadmap_correction_phase_resource_replacement_is_not_delivery() {
    for replacement in [None, Some("replacement.wav")] {
        let mut result = crate::test_fixtures::single_channel_room_result("left");
        let mut candidate = provisional_applied("phase-candidate", "left", None);
        candidate.action = DecisionAction::PhaseCorrect;
        candidate
            .evidence_refs
            .push("phase-fir:original.wav".to_owned());
        result.metadata.provisional_decisions.push(candidate);
        let channel = result.channels.get_mut("left").unwrap();
        channel.plugins.clear();
        if let Some(reference) = replacement {
            channel
                .plugins
                .push(roomeq_engine::output::create_convolution_plugin(reference));
        }
        // The removal/replacement predates the outer finalization snapshot.
        let processing = processing_snapshot(&result).unwrap();
        finalize_result_ledger(&mut result, &processing, 48_000.0).unwrap();
        let output = result.to_dsp_chain_output();
        let ledger = output.correction_decisions.as_ref().unwrap();
        assert!(!ledger.decisions.iter().any(|record| {
            record.stage == DecisionStage::Final && record.status == DecisionStatus::Applied
        }));
        if replacement.is_some() {
            assert_eq!(ledger.decisions.len(), 1);
            assert_eq!(ledger.decisions[0].status, DecisionStatus::Unresolved);
        } else {
            let reversion = ledger
                .decisions
                .iter()
                .find(|record| record.status == DecisionStatus::Reverted)
                .unwrap();
            assert_eq!(reversion.action, DecisionAction::PhaseCorrect);
            assert_eq!(reversion.supersedes_ids, ["phase-candidate"]);
            assert_eq!(reversion.stage, DecisionStage::Final);
            assert!(reversion.final_graph_identity.is_some());
        }
        ledger.validate().unwrap();
    }
}

#[test]
fn roadmap_correction_stale_reversion_binding_is_refused() {
    let (_, identity) = delivered_graph();
    let ledger = reconcile_ledger(
        &[provisional_applied("candidate", "left", None)],
        &identity,
        &ReconciliationEvents {
            rolled_back_ids: vec!["candidate".to_owned()],
            ..Default::default()
        },
    );
    assert!(verify_final_binding(&ledger, &identity).is_ok());
    let changed = canonical_value_identity(&serde_json::json!({"different": "processing"}));
    assert!(verify_final_binding(&ledger, &changed).is_err());
}

#[test]
fn roadmap_correction_reconciled_ledger_carries_operational_summaries() {
    // Req R6: the reconciled ledger derives per-channel delivered-scope
    // shares from its own final records, inheriting the delivery binding.
    // The rolled-back band contributes a final Reverted successor (F10:
    // attempted benefit never delivered), which counts as undecided scope.
    let (_, identity) = delivered_graph();
    let mut gain = provisional_applied("trim", "left", None);
    gain.action = DecisionAction::GainAdjust;
    gain.decision_id = String::from("trim-left");
    let ledger = reconcile_ledger(
        &[
            provisional_applied("eq-band", "left", Some([40.0, 400.0])),
            provisional_applied("weak-band", "left", Some([100.0, 400.0])),
            gain.clone(),
        ],
        &identity,
        &ReconciliationEvents {
            rolled_back_ids: vec![String::from("weak-band")],
            ..Default::default()
        },
    );
    assert!(verify_final_binding(&ledger, &identity).is_ok());
    assert!(ledger.validate().is_ok());
    assert_eq!(ledger.channel_summaries.len(), 1);
    let summary = &ledger.channel_summaries[0];
    assert_eq!(summary.channel, "left");
    assert_eq!(summary.decided_equalize, 2);
    assert_eq!(summary.delivered_equalize, 1);
    assert_eq!(summary.operational_response_pct, Some(50.0));
    // A channel without decided equalization scope has no entry: the
    // viewer renders pending instead of inventing 100%.
    let scoped = reconcile_ledger(&[gain], &identity, &ReconciliationEvents::default());
    assert!(scoped.validate().is_ok());
    assert!(scoped.channel_summaries.is_empty());
}

fn provisional_applied(id: &str, output: &str, band: Option<[f64; 2]>) -> DecisionRecord {
    DecisionRecord {
        decision_id: id.to_string(),
        ledger_version: DECISION_LEDGER_VERSION.to_string(),
        stage: DecisionStage::Provisional,
        logical_input: String::from("stereo"),
        physical_output: output.to_string(),
        measurement_refs: vec![String::from("meas-1")],
        seat_refs: vec![String::from("seat-a")],
        frequency_band_hz: band,
        filter_center_hz: None,
        action: DecisionAction::Equalize,
        status: DecisionStatus::Applied,
        reason_codes: vec![String::from("target_fit")],
        observed: vec![observed("improvement_db", 4.0, "db")],
        limits: Vec::new(),
        evidence_refs: vec![String::from("ev-1")],
        confidence: roomeq_model::AssessmentConfidence::Moderate,
        related_decision_ids: Vec::new(),
        supersedes_ids: Vec::new(),
        final_graph_identity: None,
    }
}

fn delivered_graph() -> (DspGraph, GraphIdentity) {
    let mut graph = DspGraph::new("test");
    graph.add_channel(
        "left",
        vec![roomeq_model::contracts::Plugin {
            kind: String::from("eq"),
            parameters: serde_json::json!({}),
        }],
    );
    let identity = canonical_graph_identity(&graph);
    (graph, identity)
}

