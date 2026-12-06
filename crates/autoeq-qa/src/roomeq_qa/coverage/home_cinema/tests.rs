
use super::super::test_case::load_config_for_test;
use super::{
    build::build_home_cinema_matrix, build::build_quick_home_cinema_matrix,
    helpers::route_reconstructs_optimizer_metadata, validate::validate_bass_management,
    validate::validate_stage_outcomes,
};
use crate::roomeq_qa::registry::QaTier;
use roomeq_model::home_cinema::logical_channel_names;
use roomeq_model::{SpeakerConfig, StageOutcome, StageStatus};

#[test]
fn candidate_diagnostics_require_verified_fallback_safety() {
    let outcomes = vec![
            StageOutcome {
                stage: "correction_candidate_requires_final_refinement".into(),
                status: StageStatus::Degraded,
                advisories: vec!["optimization failed: final routed crossover underfill for 'R' is 3.483 dB at 80.0 Hz (limit 3.0 dB)".into()],
                checks: vec![],
            },
            StageOutcome {
                stage: "measurement_input_conditioning".into(),
                status: StageStatus::Degraded,
                advisories: vec![
                    "partial_conditioning_coverage;_absence_is_not_evidence_of_unchanged_input".into(),
                    "channels_without_loading_receipts:[\"L\",\"R\"]".into(),
                ],
                checks: vec![],
            },
            StageOutcome {
                stage: "optimizer_confidence".into(),
                status: StageStatus::Degraded,
                advisories: vec!["optimizer_no_selected_run".into()],
                checks: vec![],
            },
            StageOutcome {
                stage: "final_correction_selection".into(),
                status: StageStatus::Degraded,
                advisories: vec![
                    "no_candidate_with_meaningful_improvement".into(),
                    "structural_baseline_published".into(),
                    "baseline_safety_attenuation_db=3.500000".into(),
                    "fallback_controls=optimized_structural".into(),
                    "crossover_residual:L:underfill_db=0.500:limit_db=3.000:worst_hz=80.0:reason=within_limit:baseline_db=0.500:improvement_db=0.000:branches=L->L|L->Sub1".into(),
                ],
                checks: vec![],
            },
            StageOutcome {
                stage: "post_eq_main_target_preservation_R".into(),
                status: StageStatus::Degraded,
                advisories: vec!["historical_common_peq_candidate_screen; final_native_graph_validation_required".into()],
                checks: vec![roomeq_model::StageCheck::fail(
                    "preserved_main_target_weighted_rms_db",
                    roomeq_model::StageCheckKind::Quality,
                    "unselected candidate",
                )],
            },
            StageOutcome {
                stage: "routed_splice_final_replay".into(),
                status: StageStatus::Degraded,
                advisories: vec!["splice_cancellation_reverted_TFL:improved_residual_cancellation".into()],
                checks: vec![],
            },
        ];
    assert_eq!(
        validate_stage_outcomes(&outcomes, false, true, false).len(),
        outcomes.len()
    );
    assert!(validate_stage_outcomes(&outcomes, false, true, true).is_empty());
    for mut outcome in outcomes {
        for extra in [
            "unrecognized_final_graph_failure",
            "baseline_exceeds_output_safety_attenuation_budget",
            "baseline_safety_attenuation_db=NaN",
            "baseline_safety_attenuation_db=-1.0",
            "fallback_controls=unknown",
        ] {
            let mut mixed = outcome.clone();
            mixed.advisories.push(extra.into());
            assert!(
                !validate_stage_outcomes(&[mixed], false, true, true).is_empty(),
                "a known diagnostic must not hide {extra} in {}",
                outcome.stage,
            );
        }
        for kind in [
            roomeq_model::StageCheckKind::Safety,
            roomeq_model::StageCheckKind::Structural,
        ] {
            let mut unsafe_diagnostic = outcome.clone();
            unsafe_diagnostic
                .checks
                .push(roomeq_model::StageCheck::fail(
                    "delivered-output-check",
                    kind,
                    "unsafe delivered graph",
                ));
            assert!(!validate_stage_outcomes(&[unsafe_diagnostic], false, true, true).is_empty());
        }
        outcome.status = StageStatus::Failed;
        assert!(!validate_stage_outcomes(&[outcome.clone()], false, true, true).is_empty());
        outcome.status = StageStatus::Degraded;
        outcome.advisories = vec!["unrecognized_final_graph_failure".into()];
        assert!(!validate_stage_outcomes(&[outcome], false, true, true).is_empty());
    }
}

#[test]
fn verified_fallback_cannot_hide_failed_safety_or_unknown_stages() {
    let mut outcome = StageOutcome {
        stage: "final_correction_selection".into(),
        status: StageStatus::Degraded,
        advisories: vec!["structural_baseline_published".into()],
        checks: vec![roomeq_model::StageCheck::fail(
            "unsafe-output",
            roomeq_model::StageCheckKind::Safety,
            "overload",
        )],
    };
    assert!(!validate_stage_outcomes(&[outcome.clone()], false, true, true).is_empty());
    outcome.checks.clear();
    outcome.stage = "routed_common_eq_timing_L".into();
    assert!(!validate_stage_outcomes(&[outcome], false, true, true).is_empty());
}

#[test]
fn fallback_diagnostics_never_hide_a_failed_operation() {
    let outcome = StageOutcome {
        stage: "optimizer_confidence".into(),
        status: StageStatus::Failed,
        advisories: vec!["optimizer_no_selected_run".into()],
        checks: vec![],
    };
    assert!(!validate_stage_outcomes(&[outcome], false, true, true).is_empty());
}

#[test]
fn safe_fallback_needs_no_stage_reversion_but_keeps_required_stage_failures() {
    let curve = roomeq_model::Curve {
        freq: ndarray::array![20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0],
        spl: ndarray::Array1::zeros(8),
        ..Default::default()
    };
    let mut acceptance = roomeq_engine::quality::evaluate_correction_acceptance(
        &curve,
        &curve,
        &curve,
        None,
        roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety,
    )
    .unwrap();
    acceptance.accepted = false;
    acceptance.decision = roomeq_model::CorrectionDecision::SafeFallback;
    acceptance.reverted_stages.clear();
    acceptance.refresh_outcome();
    let mut result = roomeq_engine::room_result::RoomOptimizationResult {
        finalized_decisions: None,
        channels: Default::default(),
        channel_results: Default::default(),
        deployed_source_curves: Default::default(),
        combined_pre_score: 0.0,
        combined_post_score: 0.0,
        metadata: serde_json::from_value(serde_json::json!({
            "pre_score": 0.0,
            "post_score": 0.0,
            "algorithm": "qa-fixture",
            "iterations": 0,
            "timestamp": "2026-10-20T00:00:00Z"
        }))
        .unwrap(),
    };
    result.metadata.correction_acceptance = Some(acceptance);
    let config = roomeq_model::RoomConfig::default();
    let expectations = super::HomeCinemaExpectations {
        allow_safe_revert: true,
        ..Default::default()
    };
    let validate = |result: &roomeq_engine::room_result::RoomOptimizationResult| {
        super::validate_home_cinema_result(
            result,
            &config,
            crate::roomeq_qa::coverage::ProcessingMethod::Iir,
            expectations.clone(),
            48_000.0,
            std::path::Path::new("."),
        )
    };
    assert!(validate(&result).is_empty());
    let strict = super::validate_home_cinema_result(
        &result,
        &config,
        crate::roomeq_qa::coverage::ProcessingMethod::Iir,
        super::HomeCinemaExpectations::default(),
        48_000.0,
        std::path::Path::new("."),
    );
    assert!(
        strict
            .iter()
            .any(|failure| failure.contains("acceptance rejected"))
    );
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "routed_common_eq_timing_L".into(),
        status: StageStatus::Degraded,
        advisories: vec!["unverified timing".into()],
        checks: vec![],
    });
    let failures = validate(&result);
    assert!(
        failures
            .iter()
            .any(|failure| failure.contains("ended Degraded"))
    );
    assert!(
        !failures
            .iter()
            .any(|failure| failure.contains("without reverting"))
    );
}

#[test]
fn qa_rejects_lfe_route_using_the_speaker_crossover() {
    let test_case = build_home_cinema_matrix(QaTier::Pr, Some("fem"), Some("iir"))
        .into_iter()
        .find(|case| case.registry_id == "home_cinema/iir_redirected_bass")
        .unwrap();
    let expectation = test_case
        .home_cinema_expectations
        .as_ref()
        .unwrap()
        .bass_routing
        .unwrap();
    let (config, _) = load_config_for_test(&test_case).unwrap();
    let mut report =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false).unwrap();
    for route in report
        .routing_graph
        .as_mut()
        .unwrap()
        .routes
        .iter_mut()
        .filter(|route| route.route_kind == "lfe_lowpass_to_sub")
    {
        route.low_pass_hz = report.crossover_frequency_hz;
    }

    let failures = validate_bass_management(Some(&report), &config, expectation, true);
    assert!(
        failures
            .iter()
            .any(|failure| failure.contains("instead of the configured")),
        "expected an LFE programme-cutoff failure, got {failures:?}"
    );
}

#[test]
fn quick_home_cinema_matrix_exercises_redirected_bass_export() {
    let cases = build_quick_home_cinema_matrix(QaTier::Weekly, None, None);
    assert_eq!(cases.len(), 2);
    assert_eq!(cases[0].registry_id, "home_cinema/iir_redirected_bass");
    assert_eq!(
        cases[1].registry_id,
        "home_cinema/hybrid_redirected_bass_quick"
    );
    assert!(
        cases
            .iter()
            .all(|case| case.home_cinema_expectations.is_some())
    );
    assert!(cases.iter().all(|case| case.expect.accepts_safe_revert()));
    assert!(cases.iter().all(|case| {
        case.home_cinema_expectations
            .as_ref()
            .is_some_and(|expectations| expectations.allow_safe_revert)
    }));
}

#[test]
fn optimizer_route_metadata_keeps_post_dsp_input_trim_separate() {
    assert!(route_reconstructs_optimizer_metadata(
        3.0, 5.0, true, 1.0, 2.0, false, 2.0, 3.0, true, -4.5,
    ));
    assert!(!route_reconstructs_optimizer_metadata(
        -1.5, 5.0, true, 1.0, 2.0, false, 2.0, 3.0, true, -4.5,
    ));
}

#[test]
fn degraded_or_failed_stage_is_a_correctness_failure() {
    let outcomes = vec![StageOutcome {
        checks: Vec::new(),
        stage: "height_channel_alignment".to_string(),
        status: StageStatus::Degraded,
        advisories: vec!["height_objective_acceptance_failed".to_string()],
    }];
    let failures = validate_stage_outcomes(&outcomes, true, false, false);
    assert!(
        failures
            .iter()
            .any(|failure| failure.contains("ended Degraded"))
    );
    assert!(
        failures
            .iter()
            .any(|failure| failure.contains("was not applied"))
    );
}

#[test]
fn applied_height_alignment_passes_stage_gate() {
    let outcomes = vec![StageOutcome {
        checks: Vec::new(),
        stage: "height_channel_alignment".to_string(),
        status: StageStatus::Applied,
        advisories: Vec::new(),
    }];
    assert!(validate_stage_outcomes(&outcomes, true, false, false).is_empty());
}

#[test]
fn sonium_cinema_matrix_configs_load_with_expected_topologies() {
    let cases = build_home_cinema_matrix(QaTier::Weekly, Some("fast-hybrid"), Some("all"));
    assert_eq!(cases.len(), 6);
    for test_case in cases {
        let (config, _) = load_config_for_test(&test_case)
            .unwrap_or_else(|error| panic!("{} failed to load: {error:#}", test_case.name()));
        let expectations = test_case.home_cinema_expectations.unwrap();
        assert_eq!(
            logical_channel_names(&config).len(),
            expectations.channel_count.unwrap()
        );
    }
}

#[test]
#[ignore = "weekly Sonium phase check; run explicitly with the weekly QA tier"]
fn sonium_cinema_phase_supports_arrival_estimation() {
    let test_case = build_home_cinema_matrix(QaTier::Weekly, Some("fast-hybrid"), Some("iir"))
        .into_iter()
        .find(|case| case.scenario == "medium_surround_5_1_2_multi_seat")
        .unwrap();
    let (config, _) = load_config_for_test(&test_case).unwrap();
    for (name, speaker) in &config.speakers {
        let SpeakerConfig::Single(source) = speaker else {
            continue;
        };
        let curves = roomeq_workflow::load_source_individual(source).unwrap();
        let curve = &curves[0];
        let band = roomeq_engine::analysis::time_align::phase_arrival_regression_band(
            curve, 200.0, 2_000.0,
        )
        .unwrap_or_else(|| panic!("Sonium channel {name} has no arrival-regression band"));
        roomeq_engine::analysis::time_align::estimate_arrival_from_phase_detailed(
            curve, band.0, band.1,
        )
        .unwrap_or_else(|error| {
            panic!("Sonium channel {name} phase arrival estimation failed: {error:?}")
        });
    }
}
