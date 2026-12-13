use super::helpers::valid_sha256;
use super::qa_tier::QaTier;
use super::scenario_expect::ScenarioExpect;
use super::scenario_registry::load_registry;
use super::types::PublicWorkflowControls;
use super::types::QaGatePurpose;
use super::types::WorkflowEvidenceClass;
use super::verify::verify_result_claims;
use roomeq_engine::room_result::RoomOptimizationResult;

#[test]
fn safe_revert_acceptance_requires_both_safety_purpose_and_opt_in() {
    let expect = |gate_purpose, allow_safe_revert| ScenarioExpect {
        improvement_min_pct: 0.0,
        max_post_score: 0.0,
        max_boost_db: 0.0,
        allow_safe_revert,
        gate_purpose,
    };

    assert!(expect(QaGatePurpose::Safety, true).accepts_safe_revert());
    assert!(!expect(QaGatePurpose::Safety, false).accepts_safe_revert());
    assert!(!expect(QaGatePurpose::Functional, true).accepts_safe_revert());
    assert!(!expect(QaGatePurpose::Quality, true).accepts_safe_revert());
}

#[test]
fn registry_is_valid_and_has_all_execution_tiers() {
    let registry = load_registry().unwrap();
    assert_eq!(registry.families.len(), 19);
    assert_eq!(registry.home_cinema.len(), 15);
    assert!(
        registry
            .families
            .iter()
            .any(|entry| entry.tier == QaTier::Pr)
    );
    assert!(
        registry
            .families
            .iter()
            .any(|entry| entry.tier == QaTier::Nightly)
    );
    assert!(
        registry
            .families
            .iter()
            .any(|entry| entry.tier == QaTier::Weekly)
    );
    let all_expectations = registry
        .families
        .iter()
        .map(|entry| (entry.id.as_str(), entry.expect))
        .chain(
            registry
                .home_cinema
                .iter()
                .map(|entry| (entry.id.as_str(), entry.expect)),
        )
        .chain(
            registry
                .quality_cases
                .iter()
                .map(|entry| (entry.id.as_str(), entry.expect)),
        )
        .collect::<Vec<_>>();
    assert!(
        all_expectations
            .iter()
            .all(|(_, expect)| expect.improvement_min_pct > 0.0),
        "all quality-bearing registry entries must require strict improvement"
    );
    let safe_reverts = all_expectations
        .iter()
        .filter(|(_, expect)| expect.allow_safe_revert)
        .collect::<Vec<_>>();
    assert!(
        !safe_reverts.is_empty(),
        "safety registry coverage must be present"
    );
    assert!(
        safe_reverts
            .iter()
            .all(|(_, expect)| expect.gate_purpose == QaGatePurpose::Safety),
        "only explicit safety gates may accept safe reversion"
    );
    for runner in [
        "synthetic",
        "features",
        "acoustic",
        "integration",
        "quality",
        "fuzzer",
        "public_workflows",
    ] {
        assert!(
            registry.suite_for_runner(runner).is_some(),
            "missing {runner}"
        );
    }
}

#[test]
fn public_workflow_registry_is_complete_and_distinguishes_outcomes() {
    let registry = load_registry().unwrap();
    assert_eq!(registry.public_workflow_cases.len(), 4);
    let suite = registry.suite_for_runner("public_workflows").unwrap();
    assert_eq!(suite.cases.len(), 4);
    for case in &registry.public_workflow_cases {
        assert_eq!(
            case.evidence_class,
            WorkflowEvidenceClass::SyntheticAnalytic
        );
        assert_ne!(case.expected_positive_artifact, case.expected_refusal);
        assert!(valid_sha256(&case.input_sha256));
        assert!(valid_sha256(&case.refusal_input_sha256));
    }
}

#[test]
fn public_workflow_registry_rejects_missing_or_duplicate_rows() {
    let mut registry = load_registry().unwrap();
    registry.public_workflow_cases.pop();
    let error = registry.validate().unwrap_err().to_string();
    assert!(
        error.contains("exactly 4 public workflow contract cases"),
        "{error}"
    );

    let mut registry = load_registry().unwrap();
    registry.public_workflow_cases[1].kind = registry.public_workflow_cases[0].kind;
    let error = registry.validate().unwrap_err().to_string();
    assert!(
        error.contains("duplicate public workflow contract kind"),
        "{error}"
    );
}

#[test]
fn public_workflow_controls_reject_unknown_keys() {
    let error = serde_json::from_value::<PublicWorkflowControls>(serde_json::json!({
        "optimizer": null,
        "ctc": null,
        "dba": { "frequency_samples": 64 },
        "supporting_source": null,
        "multiway": null,
        "frequncy_samples": 64
    }))
    .unwrap_err();
    assert!(error.to_string().contains("unknown field"), "{error}");
}

#[test]
fn quality_case_claims_must_match_the_executed_kind_or_option() {
    let mut registry = load_registry().unwrap();
    registry.quality_cases[0].claims = vec!["spatial_robustness".to_string()];
    let error = registry.validate().unwrap_err().to_string();
    assert!(error.contains("not activated"), "{error}");
}

#[test]
fn quality_option_cases_reject_schroeder_split_with_multi_measurement() {
    for incompatible_option in ["multi_measurement_variance", "gd_adaptive_allpass"] {
        let mut registry = load_registry().unwrap();
        let case = registry
            .quality_cases
            .iter_mut()
            .find(|case| case.id == "quality/option/schroeder_split")
            .unwrap();
        case.options.push(incompatible_option.to_string());

        let error = registry.validate().unwrap_err().to_string();
        assert!(
            error.contains("combines schroeder_split with multi-measurement optimization"),
            "{incompatible_option}: {error}"
        );
    }
}

#[test]
fn unknown_runtime_claims_fail_closed() {
    let result = RoomOptimizationResult {
        finalized_decisions: None,
        channels: Default::default(),
        channel_results: Default::default(),
        deployed_source_curves: Default::default(),
        combined_pre_score: 0.0,
        combined_post_score: 0.0,
        metadata: roomeq_model::OptimizationMetadata {
            pre_score: 0.0,
            post_score: 0.0,
            algorithm: "test".to_string(),
            loss_type: None,
            iterations: 0,
            timestamp: String::new(),
            inter_channel_deviation: None,
            epa_per_channel: None,
            epa_multichannel: None,
            group_delay: None,
            mixed_phase_per_channel: None,
            perceptual_metrics: None,
            home_cinema_layout: None,
            multi_seat_coverage: None,
            multi_seat_correction: None,
            bass_management: None,
            timing_diagnostics: None,
            ctc: None,
            perceptual_policy: None,
            bootstrap_uncertainty: None,
            validation_bundle: None,
            final_convolution_sha256: None,
            supporting_source: None,
            correction_acceptance: None,
            audibility_veto: None,
            veto_adjudication: None,
            optimizer_evidence: None,
            stage_outcomes: Vec::new(),
            qa_seed_distribution: None,
            effective_config: None,
            t60_flatness_tolerance_s: None,
            operation_gates: None,

            provisional_decisions: Vec::new(),
            epa_provenance: None,
            playback_summary: None,
            ..Default::default()
        },
    };
    assert_eq!(
        verify_result_claims(&result, &["future_claim".to_string()]),
        ["unsupported runtime claim 'future_claim'"]
    );
}
