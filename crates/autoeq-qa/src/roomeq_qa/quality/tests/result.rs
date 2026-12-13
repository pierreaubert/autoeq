use super::super::types::TestResult;
use super::helpers::channel_chain_with_slopes;
use super::helpers::curve_with_slope;
use crate::roomeq_qa::quality::validate::validate_phase_alignment;
use roomeq_engine::room_result::{ChannelOptimizationResult, RoomOptimizationResult};
use roomeq_model::OptimizationMetadata;
use std::collections::HashMap;

pub(super) fn result_with_channel_slopes(
    initial_slope_db_per_octave: f64,
    final_slope_db_per_octave: f64,
    target_slope_db_per_octave: f64,
) -> RoomOptimizationResult {
    let initial_curve = curve_with_slope(initial_slope_db_per_octave);
    let final_curve = curve_with_slope(final_slope_db_per_octave);
    let channel = ChannelOptimizationResult {
        measurement_conditioning: None,
        name: "L".to_string(),
        pre_score: 0.0,
        post_score: 0.0,
        initial_curve,
        final_curve,
        biquads: Vec::new(),
        fir_coeffs: None,
        optimizer_evidence: Vec::new(),
        audibility_veto: Vec::new(),
        veto_adjudication: None,
    };
    RoomOptimizationResult {
        finalized_decisions: None,
        channels: HashMap::from([(
            "L".to_string(),
            channel_chain_with_slopes(
                initial_slope_db_per_octave,
                final_slope_db_per_octave,
                target_slope_db_per_octave,
            ),
        )]),
        channel_results: HashMap::from([("L".to_string(), channel)]),
        deployed_source_curves: HashMap::new(),
        combined_pre_score: 0.0,
        combined_post_score: 0.0,
        metadata: OptimizationMetadata {
            pre_score: 0.0,
            post_score: 0.0,
            algorithm: "test".to_string(),
            loss_type: None,
            iterations: 0,
            timestamp: "test".to_string(),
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
    }
}

pub(super) fn result_with_inter_channel_slope(
    channel_slope_db_per_octave: f64,
) -> RoomOptimizationResult {
    let mut result = result_with_channel_slopes(0.0, 0.0, 0.0);
    let reference_curve = curve_with_slope(0.0);
    let channel_curve = curve_with_slope(channel_slope_db_per_octave);
    result.channel_results = HashMap::from([
        (
            "C".to_string(),
            ChannelOptimizationResult {
                measurement_conditioning: None,
                name: "C".to_string(),
                pre_score: 0.0,
                post_score: 0.0,
                initial_curve: reference_curve.clone(),
                final_curve: reference_curve,
                biquads: Vec::new(),
                fir_coeffs: None,
                optimizer_evidence: Vec::new(),
                audibility_veto: Vec::new(),
                veto_adjudication: None,
            },
        ),
        (
            "L".to_string(),
            ChannelOptimizationResult {
                measurement_conditioning: None,
                name: "L".to_string(),
                pre_score: 0.0,
                post_score: 0.0,
                initial_curve: channel_curve.clone(),
                final_curve: channel_curve,
                biquads: Vec::new(),
                fir_coeffs: None,
                optimizer_evidence: Vec::new(),
                audibility_veto: Vec::new(),
                veto_adjudication: None,
            },
        ),
    ]);
    result.combined_post_score = 1.0;
    result
}

#[test]
pub(super) fn electrical_scorecard_gates_cascade_and_retains_sidecar_evidence() {
    for sample_rate in [44100.0, 48000.0, 96000.0] {
        let directory = tempfile::tempdir().unwrap();
        let mut result = result_with_channel_slopes(0.0, 0.0, 0.0);
        result.combined_pre_score = 10.0;
        result.combined_post_score = 5.0;
        let filter = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            sample_rate,
            2.0,
            3.0,
        );
        result.channel_results.get_mut("L").unwrap().biquads = vec![filter.clone(); 6];
        result.channels.get_mut("L").unwrap().plugins = vec![
            roomeq_engine::output::create_eq_plugin(&vec![filter; 6]),
            roomeq_engine::output::create_convolution_plugin("gain.wav"),
        ];
        let mut writer = hound::WavWriter::create(
            directory.path().join("gain.wav"),
            hound::WavSpec {
                channels: 1,
                sample_rate: sample_rate as u32,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )
        .unwrap();
        writer.write_sample(2.0_f32).unwrap();
        writer.finalize().unwrap();
        let assessment = super::super::electrical::assess(&result, sample_rate, directory.path());
        let scorecard =
            super::super::metric_scorecard::compute_result_scorecard(&result, assessment);
        assert!((scorecard.max_section_gain_db - 3.0).abs() < 1e-9);
        assert!(
            (scorecard.max_boost_db - 24.020599913).abs() < 1e-5,
            "{scorecard:?}"
        );
        let missing_directory = directory.path().to_path_buf();
        let retained = tempfile::tempdir().unwrap();
        let bundle = retained.path().join("replay");
        super::super::electrical::retain_replay_bundle(
            &result,
            sample_rate,
            directory.path(),
            &bundle,
        )
        .unwrap();
        assert!(
            super::super::electrical::retain_replay_bundle(
                &result,
                sample_rate,
                directory.path(),
                &bundle
            )
            .is_err()
        );
        directory.close().unwrap();
        let graph: roomeq_model::DspGraph =
            serde_json::from_slice(&std::fs::read(bundle.join("graph.json")).unwrap()).unwrap();
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(bundle.join("assessment.json")).unwrap())
                .unwrap();
        assert_eq!(manifest["sample_rate_hz"], sample_rate);
        assert!(
            manifest["frequencies_hz"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!(80.0))
        );
        let mut packaged_result = result.clone();
        packaged_result.channels = graph.channels;
        packaged_result.metadata = graph.metadata.unwrap();
        let packaged_peaks =
            super::super::electrical::assess(&packaged_result, sample_rate, &bundle).unwrap();
        assert_eq!(
            &packaged_peaks,
            scorecard.electrical.as_ref().unwrap().as_ref().unwrap()
        );
        // Retained evidence remains usable after the same cleanup boundary as
        // the runner; a fresh replay must fail, not substitute a PEQ statistic.
        let peaks = scorecard.electrical.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(peaks[0].sample_rate_hz, sample_rate);
        assert_eq!(peaks[0].input_peak_limits["L"], 1.0);
        assert_eq!(
            peaks[0].output,
            serde_json::json!(["channel", "L"]).to_string()
        );
        let missing = super::super::metric_scorecard::compute_result_scorecard(
            &result,
            super::super::electrical::assess(&result, sample_rate, &missing_directory),
        );
        assert!(missing.max_boost_db.is_infinite());
        assert!(missing.electrical.as_ref().unwrap().is_err());
        for reverted in [false, true] {
            let mut row = TestResult {
                label: "cascade +50% max_db".into(),
                pre_score: 10.0,
                scorecard: scorecard.clone(),
                pass: true,
                reason: "shape passed".into(),
            };
            row.scorecard.correction_reverted = reverted;
            super::super::enforce_registry_expectations(
                "electrical/cascade",
                &[],
                crate::roomeq_qa::registry::ScenarioExpect {
                    improvement_min_pct: 0.0,
                    max_post_score: 20.0,
                    max_boost_db: 12.0,
                    allow_safe_revert: true,
                    gate_purpose: crate::roomeq_qa::registry::QaGatePurpose::Safety,
                },
                std::slice::from_mut(&mut row),
            );
            assert!(
                !row.pass,
                "electrical clipping cannot pass via rollback or wider section bounds"
            );
            assert!(row.reason.contains("sampled electrical max boost"));
        }
    }
}

#[test]
pub(super) fn electrical_artifact_retains_assessed_and_unassessed_rows() {
    let file = tempfile::NamedTempFile::new().unwrap();
    let result = result_with_channel_slopes(0.0, 0.0, 0.0);
    let scorecard = super::super::metric_scorecard::compute_result_scorecard(
        &result,
        super::super::electrical::assess(&result, 48000.0, std::path::Path::new(".")),
    );
    let mut row = TestResult {
        label: "identity".into(),
        pre_score: 10.0,
        scorecard,
        pass: true,
        reason: "registry passed".into(),
    };
    super::super::electrical::append_evidence(
        file.path(),
        "quality/example",
        std::slice::from_ref(&row),
    )
    .unwrap();
    row.scorecard.electrical = Some(Err("missing required FIR".into()));
    row.pass = false;
    super::super::electrical::append_evidence(file.path(), "quality/example", &[row]).unwrap();
    let records: Vec<serde_json::Value> = std::fs::read_to_string(file.path())
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["registry_id"], "quality/example");
    assert_eq!(records[0]["status"], "assessed");
    assert_eq!(
        records[0]["assessment_kind"],
        "sampled_steady_state_sinusoidal"
    );
    assert_eq!(records[0]["outputs"][0]["sample_rate_hz"], 48000.0);
    assert_eq!(records[0]["outputs"][0]["input_peak_limits"]["L"], 1.0);
    assert_eq!(records[0]["transient_peak_certified"], false);
    assert_eq!(records[1]["status"], "unassessed");
    assert_eq!(records[1]["error"], "missing required FIR");
    assert_eq!(records[1]["registry_pass"], false);
    assert!(records[1]["outputs"].is_null());
    super::super::electrical::append_execution_failure(
        file.path(),
        "quality/failed",
        "seat regressed",
    )
    .unwrap();
    let text = std::fs::read_to_string(file.path()).unwrap();
    let failure: serde_json::Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    assert_eq!(failure["status"], "execution_failed");
    assert_eq!(failure["registry_id"], "quality/failed");
    assert_eq!(failure["registry_pass"], false);
}

#[test]
pub(super) fn phase_alignment_validator_skips_flat_ratio_when_target_reshaped() {
    let mut baseline = result_with_channel_slopes(0.0, 0.0, 0.0);
    baseline.combined_post_score = 10.0;
    let mut option = result_with_channel_slopes(0.0, 0.0, 0.0);
    // Inflated by a companion tilt option; exceeds any flat-ratio limit.
    option.combined_post_score = 17.0;

    let (pass_without, _) = validate_phase_alignment(&baseline, &option, 1, false);
    assert!(
        !pass_without,
        "flat-ratio gate must reject 17.0 vs 10.0 without target reshaping"
    );

    let (pass_with, reason) = validate_phase_alignment(&baseline, &option, 3, true);
    assert!(
        pass_with,
        "target-reshaped combo should skip the flat-ratio gate: {reason}"
    );
    assert!(reason.contains("target reshaped"));

    // The exemption is not a blank cheque: non-finite scores still fail.
    option.combined_post_score = f64::NAN;
    let (pass_nan, _) = validate_phase_alignment(&baseline, &option, 3, true);
    assert!(!pass_nan, "non-finite scores must fail even when reshaped");
}

pub(super) fn accepted_cross_mode_result(plugin_types: &[&str]) -> RoomOptimizationResult {
    use roomeq_model::{
        CorrectionAcceptancePolicy, CorrectionAcceptanceReport, CorrectionDecision,
        CorrectionMetricSummary, RoomEqOutcome,
    };
    let mut result = result_with_channel_slopes(0.0, 0.0, 0.0);
    result.channels.get_mut("L").unwrap().plugins = plugin_types
        .iter()
        .map(|kind| {
            serde_json::from_value(serde_json::json!({
                "plugin_type": kind, "parameters": {}
            }))
            .unwrap()
        })
        .collect();
    result.metadata.correction_acceptance = Some(CorrectionAcceptanceReport {
        policy: CorrectionAcceptancePolicy::RuntimeSafety,
        runtime_policy: None,
        decision: CorrectionDecision::Accepted,
        accepted: true,
        outcome: RoomEqOutcome::Accepted,
        metrics: CorrectionMetricSummary {
            auditory_frequency_measure: "erb_rate".into(),
            pre_target_weighted_rms_db: 1.0,
            post_target_weighted_rms_db: 0.5,
            improvement_db: 0.5,
            improvement_ratio: 0.5,
            post_p95_abs_residual_db: 0.5,
            post_worst_abs_residual_db: 0.5,
            correction_rms_db: 0.5,
            max_abs_correction_db: 0.5,
        },
        violations: Vec::new(),
        realized_processing: None,
        processing_fallback: None,
        observations: Vec::new(),
        reverted_stages: Vec::new(),
        acoustic_quality: None,
        realization_quality: None,
    });
    result
}

#[test]
pub(super) fn strict_cross_mode_rejects_baselines_and_stale_acceptance() {
    use super::super::run::strict_cross_mode_correction;
    use roomeq_model::{CorrectionDecision, ProcessingMode, RoomEqOutcome};
    let mut result = accepted_cross_mode_result(&["eq"]);
    assert!(strict_cross_mode_correction(&result, &ProcessingMode::LowLatency).is_ok());
    for decision in [
        CorrectionDecision::IdentityFallback,
        CorrectionDecision::Rejected,
    ] {
        let report = result.metadata.correction_acceptance.as_mut().unwrap();
        report.decision = decision;
        report.accepted = false;
        report.outcome = RoomEqOutcome::Accepted; // Stale summary must not win.
        assert!(strict_cross_mode_correction(&result, &ProcessingMode::LowLatency).is_err());
    }
    result.metadata.correction_acceptance = None;
    assert!(
        strict_cross_mode_correction(&result, &ProcessingMode::LowLatency)
            .unwrap_err()
            .contains("missing")
    );
}

#[test]
pub(super) fn strict_cross_mode_checks_actual_family_and_acceptance_violations() {
    use super::super::run::strict_cross_mode_correction;
    use roomeq_model::{ProcessingMode, RealizedProcessing};
    for (mode, kinds) in [
        (ProcessingMode::LowLatency, vec!["eq"]),
        (ProcessingMode::PhaseLinear, vec!["convolution"]),
        (ProcessingMode::Hybrid, vec!["eq", "convolution"]),
        (ProcessingMode::MixedPhase, vec!["eq", "convolution"]),
    ] {
        assert!(strict_cross_mode_correction(&accepted_cross_mode_result(&kinds), &mode).is_ok());
    }
    let mut result = accepted_cross_mode_result(&["eq"]);
    result
        .metadata
        .correction_acceptance
        .as_mut()
        .unwrap()
        .realized_processing = Some(RealizedProcessing::Hybrid);
    assert!(
        strict_cross_mode_correction(&result, &ProcessingMode::MixedPhase)
            .unwrap_err()
            .contains("iir_only_realized")
    );
    for violation in ["evidence_missing", "worst_position_regressed"] {
        result
            .metadata
            .correction_acceptance
            .as_mut()
            .unwrap()
            .violations = vec![violation.into()];
        assert!(strict_cross_mode_correction(&result, &ProcessingMode::LowLatency).is_err());
    }
}

#[test]
pub(super) fn strict_cross_mode_failure_survives_functional_safe_revert_policy() {
    use roomeq_model::{CorrectionDecision, ProcessingMode};
    let mut result = accepted_cross_mode_result(&["eq"]);
    result
        .metadata
        .correction_acceptance
        .as_mut()
        .unwrap()
        .decision = CorrectionDecision::IdentityFallback;
    let reason =
        super::super::run::strict_cross_mode_correction(&result, &ProcessingMode::LowLatency)
            .unwrap_err();
    let mut scorecard = super::super::metric_scorecard::placeholder_scorecard(0.0);
    scorecard.correction_reverted = true;
    let mut row = TestResult {
        label: "mode correction".into(),
        pre_score: 1.0,
        scorecard,
        pass: false,
        reason,
    };
    super::super::enforce_registry_expectations(
        "cross_mode/test",
        &["functional_artifact".into()],
        crate::roomeq_qa::registry::ScenarioExpect {
            improvement_min_pct: 0.0,
            max_post_score: 20.0,
            max_boost_db: 12.0,
            allow_safe_revert: true,
            gate_purpose: crate::roomeq_qa::registry::QaGatePurpose::Safety,
        },
        std::slice::from_mut(&mut row),
    );
    assert!(!row.pass);
}
