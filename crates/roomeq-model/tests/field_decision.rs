use roomeq_model::quality::field_decision::{
    FIELD_DECISION_VERSION, FieldDecisionV1, FieldEvidenceClass, FieldProtocolV1, FieldSeatInputV1,
    FieldSeatPolicyV1, FieldTakeV1, evaluate_field_decision,
};

fn protocol() -> FieldProtocolV1 {
    FieldProtocolV1 {
        version: FIELD_DECISION_VERSION.into(),
        rig_id: "rig".into(),
        source_id: "L".into(),
        calibration_id: "cal".into(),
        level_reference_id: "level".into(),
        baseline_graph_id: "base".into(),
        candidate_graph_id: "candidate".into(),
        candidate_frozen_before_held_out: true,
        frequencies_hz: vec![20.0, 30.0, 40.0, 80.0, 120.0, 200.0],
        target_db: vec![80.0; 6],
        band_hz: [40.0, 80.0],
        training_seat_ids: vec!["protected".into()],
        seats: vec![
            FieldSeatPolicyV1 {
                seat_id: "holdout".into(),
                held_out: true,
                protected: true,
                max_regression_db: 0.5,
            },
            FieldSeatPolicyV1 {
                seat_id: "protected".into(),
                held_out: false,
                protected: true,
                max_regression_db: 0.5,
            },
        ],
        minimum_improvement_db: 0.1,
        repeat_multiplier: 1.0,
        calibration_uncertainty_db: 0.1,
        max_output_dbfs: -1.0,
        max_out_of_band_change_db: None,
    }
}

fn take(seat: &str, arm: &str, offset: f64) -> FieldTakeV1 {
    FieldTakeV1 {
        take_id: format!("{seat}-{arm}"),
        content_digest: format!("digest-{seat}-{arm}"),
        evidence_class: FieldEvidenceClass::IndependentMeasured,
        rig_id: "rig".into(),
        source_id: "L".into(),
        seat_id: seat.into(),
        calibration_id: "cal".into(),
        level_reference_id: "level".into(),
        graph_id: if arm == "candidate" {
            "candidate"
        } else {
            "base"
        }
        .into(),
        frequencies_hz: protocol().frequencies_hz,
        spl_db: vec![80.0 + offset; 6],
    }
}

fn seat(id: &str, baseline: f64, candidate: f64) -> FieldSeatInputV1 {
    FieldSeatInputV1 {
        seat_id: id.into(),
        baseline: Some(take(id, "base", baseline)),
        candidate: Some(take(id, "candidate", candidate)),
        baseline_repeat: Some(take(id, "repeat", baseline)),
    }
}

#[test]
fn protected_regression_blocks_large_held_out_improvement() {
    let inputs = vec![seat("holdout", 8.0, 1.0), seat("protected", 1.0, 3.0)];
    let report = evaluate_field_decision(&protocol(), &inputs, Some(-3.0));
    assert_eq!(report.decision, FieldDecisionV1::RetainBaseline);
    assert!((report.seats[0].improvement_db.unwrap() - 7.0).abs() < 1e-10);
    assert_eq!(report.worst_protected_seat.as_deref(), Some("protected"));
    assert!((report.worst_protected_improvement_db.unwrap() + 2.0).abs() < 1e-10);
    assert!(report.reasons.iter().any(|r| r.contains("regression")));
}

#[test]
fn offset_is_not_recentered_and_good_pair_can_pass() {
    let inputs = vec![seat("holdout", 4.0, 1.0), seat("protected", 4.0, 2.0)];
    let report = evaluate_field_decision(&protocol(), &inputs, Some(-3.0));
    assert_eq!(report.decision, FieldDecisionV1::Accept);
    assert!((report.seats[0].baseline_residual_db.unwrap() - 4.0).abs() < 1e-10);
    assert!((report.seats[0].candidate_residual_db.unwrap() - 1.0).abs() < 1e-10);
    assert_eq!(report.seats[0].out_of_band.len(), 2);
}

#[test]
fn missing_mismatched_synthetic_and_copied_takes_cannot_pass() {
    let good = vec![seat("holdout", 4.0, 1.0), seat("protected", 4.0, 2.0)];
    for mutation in 0..4 {
        let mut inputs = good.clone();
        match mutation {
            0 => inputs[0].candidate = None,
            1 => inputs[0].candidate.as_mut().unwrap().calibration_id = "other".into(),
            2 => {
                inputs[0].candidate.as_mut().unwrap().evidence_class =
                    FieldEvidenceClass::SyntheticOrDerived
            }
            _ => {
                let digest = inputs[0].baseline.as_ref().unwrap().content_digest.clone();
                inputs[0].baseline_repeat.as_mut().unwrap().content_digest = digest;
            }
        }
        let report = evaluate_field_decision(&protocol(), &inputs, Some(-3.0));
        assert_eq!(report.decision, FieldDecisionV1::InsufficientEvidence);
        assert!(report.seats[0].baseline_residual_db.is_some());
    }
}

#[test]
fn declared_limits_and_repeats_control_the_decision() {
    let inputs = vec![seat("holdout", 4.0, 1.0), seat("protected", 4.0, 2.0)];
    assert_eq!(
        evaluate_field_decision(&protocol(), &inputs, Some(0.0)).decision,
        FieldDecisionV1::RetainBaseline
    );
    assert_eq!(
        evaluate_field_decision(&protocol(), &inputs, None).decision,
        FieldDecisionV1::InsufficientEvidence
    );
    let mut p = protocol();
    p.max_out_of_band_change_db = Some(0.5);
    assert_eq!(
        evaluate_field_decision(&p, &inputs, Some(-3.0)).decision,
        FieldDecisionV1::RetainBaseline
    );
    let mut noisy = inputs.clone();
    noisy[0].baseline_repeat.as_mut().unwrap().spl_db = vec![90.0; 6];
    assert_eq!(
        evaluate_field_decision(&protocol(), &noisy, Some(-3.0)).decision,
        FieldDecisionV1::RetainBaseline
    );
    let mut zero_threshold = protocol();
    zero_threshold.minimum_improvement_db = 0.0;
    zero_threshold.calibration_uncertainty_db = 0.0;
    let unchanged = vec![seat("holdout", 4.0, 4.0), seat("protected", 4.0, 4.0)];
    assert_eq!(
        evaluate_field_decision(&zero_threshold, &unchanged, Some(-3.0)).decision,
        FieldDecisionV1::RetainBaseline
    );
}

#[test]
fn frozen_protocol_and_grid_are_part_of_the_evidence() {
    let inputs = vec![seat("holdout", 4.0, 1.0), seat("protected", 4.0, 2.0)];
    let mut leaked = protocol();
    leaked.training_seat_ids.push("holdout".into());
    assert_eq!(
        evaluate_field_decision(&leaked, &inputs, Some(-3.0)).decision,
        FieldDecisionV1::InsufficientEvidence
    );
    let mut mismatched = inputs.clone();
    mismatched[0].candidate.as_mut().unwrap().frequencies_hz[2] = 41.0;
    assert_eq!(
        evaluate_field_decision(&protocol(), &mismatched, Some(-3.0)).decision,
        FieldDecisionV1::InsufficientEvidence
    );
    let encoded = serde_json::to_string(&protocol()).unwrap();
    let decoded: FieldProtocolV1 = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, protocol());
    let report = evaluate_field_decision(&decoded, &inputs, Some(-3.0));
    let serialized = serde_json::to_string(&report).unwrap();
    assert_eq!(
        serde_json::from_str::<roomeq_model::quality::field_decision::FieldDecisionReportV1>(
            &serialized
        )
        .unwrap(),
        report
    );
}

mod retake_needs {
    use super::*;
    use roomeq_model::quality::field_decision::{FieldRetakeRoleV1, field_retake_needs};

    #[test]
    fn conclusive_accept_needs_no_retake() {
        let inputs = vec![seat("holdout", 8.0, 1.0), seat("protected", 4.0, 1.0)];
        let report = evaluate_field_decision(&protocol(), &inputs, Some(-3.0));
        assert_eq!(report.decision, FieldDecisionV1::Accept);
        assert!(field_retake_needs(&protocol(), &inputs, &report).is_empty());
    }

    #[test]
    fn missing_candidate_take_requests_only_that_arm_with_reason() {
        let mut inputs = vec![seat("holdout", 8.0, 1.0), seat("protected", 4.0, 1.0)];
        inputs[1].candidate = None;
        let report = evaluate_field_decision(&protocol(), &inputs, Some(-3.0));
        let needs = field_retake_needs(&protocol(), &inputs, &report);
        assert_eq!(needs.len(), 1, "{needs:?}");
        assert_eq!(needs[0].seat_id, "protected");
        assert_eq!(needs[0].role, FieldRetakeRoleV1::Candidate);
        assert!(
            needs[0].reason.contains("candidate take missing"),
            "{needs:?}"
        );
    }

    #[test]
    fn worst_protected_regression_requests_a_confirming_candidate_retake() {
        let inputs = vec![seat("holdout", 8.0, 1.0), seat("protected", 1.0, 3.0)];
        let report = evaluate_field_decision(&protocol(), &inputs, Some(-3.0));
        assert_eq!(report.decision, FieldDecisionV1::RetainBaseline);
        let needs = field_retake_needs(&protocol(), &inputs, &report);
        assert_eq!(needs.len(), 1, "{needs:?}");
        assert_eq!(needs[0].seat_id, "protected");
        assert_eq!(needs[0].role, FieldRetakeRoleV1::Candidate);
        assert!(
            needs[0].reason.contains("worst protected seat regressed"),
            "{needs:?}"
        );
    }

    #[test]
    fn inconclusive_held_out_requests_another_baseline_repeat() {
        // Improvement 0.2 dB against a required 0.1 + repeat + 0.2 dB bound.
        let mut holdout = seat("holdout", 2.2, 2.0);
        holdout.baseline_repeat = Some(take("holdout", "repeat", 2.0));
        let inputs = vec![holdout, seat("protected", 4.0, 1.0)];
        let report = evaluate_field_decision(&protocol(), &inputs, Some(-3.0));
        let needs = field_retake_needs(&protocol(), &inputs, &report);
        assert!(
            needs.iter().any(|need| need.seat_id == "holdout"
                && need.role == FieldRetakeRoleV1::BaselineRepeat
                && need.reason.contains("repeatability bound")),
            "{needs:?}"
        );
    }
}
