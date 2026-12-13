use super::*;
use crate::roomeq_qa::acoustic::apply::apply_deterministic_measurement_noise;
use crate::roomeq_qa::acoustic::apply::apply_head_position_perturbation;
use crate::roomeq_qa::acoustic::collect::collect_room_config_file_references;
use crate::roomeq_qa::acoustic::evaluate::evaluate_robustness;
use crate::roomeq_qa::acoustic::evaluate::evaluate_variant;
use crate::roomeq_qa::acoustic::frozen_graph_receipt::freeze_graph;
use crate::roomeq_qa::acoustic::frozen_graph_receipt::score_frozen_variant;
use crate::roomeq_qa::acoustic::helpers::default_baseline_path_for;
use crate::roomeq_qa::acoustic::helpers::head_position_evidence_label;
use crate::roomeq_qa::acoustic::helpers::replay_qa_partition;
use crate::roomeq_qa::acoustic::helpers::workspace_root;
use crate::roomeq_qa::acoustic::preset_comparison::PresetComparison;
use autoeq_core::Curve;
use ndarray::Array1;
use roomeq_engine::output::{build_channel_dsp_chain, create_gain_plugin};
use roomeq_model::quality::AcousticBaselinePlatform;
use roomeq_model::quality::AcousticCorpusManifest;
use roomeq_model::quality::HeadPositionPerturbationConfig;
use roomeq_model::quality::{QualityEvaluationConfig, QualityGatePolicy};
use roomeq_model::quality::{
    QualityRegressionPolicy, TemporalQualityEvidence, compare_quality_to_baseline,
    evaluate_acoustic_quality, evaluate_quality_gate,
};
use roomeq_workflow::load_config;
use roomeq_workflow::load_curve_from_csv_with_frequency_samples;
use std::collections::BTreeSet;
use std::path::Path;
use std::path::PathBuf;

#[path = "tests/helpers.rs"]
mod helpers;

#[cfg(test)]
#[test]
fn capture_artifact_role_names_cover_all_variants() {
    use autoeq_core::capture_handoff::CaptureArtifactRole;
    let cases = [
        (CaptureArtifactRole::Configuration, "configuration"),
        (CaptureArtifactRole::RawAudio, "raw_audio"),
        (CaptureArtifactRole::ProcessedAudio, "processed_audio"),
        (CaptureArtifactRole::MagnitudeResponse, "magnitude_response"),
        (CaptureArtifactRole::ComplexResponse, "complex_response"),
        (CaptureArtifactRole::Calibration, "calibration"),
        (CaptureArtifactRole::ImpulseResponse, "impulse_response"),
        (CaptureArtifactRole::CtcMeasurement, "ctc_measurement"),
        (CaptureArtifactRole::Coherence, "coherence"),
        (
            CaptureArtifactRole::SupportingEvidence,
            "supporting_evidence",
        ),
    ];
    for (role, expected) in cases {
        assert_eq!(super::capture_artifact_role_name(role), expected);
    }
}

#[test]
fn variant_failures_retain_context_and_completed_results() {
    let scenario: super::AcousticCorpusScenario = serde_json::from_value(serde_json::json!({
        "id": "missing-sub", "tier": "pr", "provenance": "synthetic",
        "topology": "2.1", "sample_rate": 44100.0, "config": "original.json",
        "evaluation_band_hz": [20.0, 10000.0], "candidate_override_config": "candidate.json"
    }))
    .unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("nested/report.json");
    let completed =
        serde_json::json!({"completed_scenarios": [{"id": "earlier"}], "current": {"score": 1.25}});
    let error = super::record_variant_failure(
        Some(&path),
        &scenario,
        "candidate",
        anyhow::anyhow!("missing physical sub at seat rear"),
        completed.clone(),
    );
    assert!(error.to_string().contains("missing physical sub"));
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(record["passed"], false);
    assert_eq!(record["status"], "failed");
    assert_eq!(record["failed_variant"], "candidate");
    assert_eq!(record["failed_scenario"], "missing-sub");
    assert_eq!(record["sample_rate"], 44100.0);
    assert_eq!(record["candidate_override_config"], "candidate.json");
    assert_eq!(record["completed"], completed);
    let error = super::record_variant_failure(
        Some(directory.path()),
        &scenario,
        "current",
        anyhow::anyhow!("original failure"),
        serde_json::json!({}),
    );
    assert!(
        error
            .to_string()
            .contains("failed to write acoustic failure evidence")
    );
    assert!(format!("{error:#}").contains("original failure"));
}

#[test]
fn candidate_promotion_requires_absolute_gate_and_independent_evidence() {
    use roomeq_model::quality::{
        CandidateRecommendationStatus as Recommendation, HeldOutEvidenceStatus as Evidence,
    };

    let partition =
        |post_rms, post_p95, improvement| roomeq_model::quality::QualityPartitionMetrics {
            configured_baseline: None,
            frozen_grid_residual: Vec::new(),
            curve_count: 2,
            pre_weighted_rms_median_db: post_rms + improvement,
            post_weighted_rms_median_db: post_rms,
            improvement_median_db: improvement,
            worst_position_improvement_db: improvement,
            pre_p95_abs_residual_db: post_p95 + improvement,
            post_p95_abs_residual_db: post_p95,
            post_worst_abs_residual_db: post_p95,
            mean_normalized_seat_spread_db: 0.0,
            max_normalized_seat_spread_db: 0.0,
            bass_post_weighted_rms_db: None,
            upper_pre_weighted_rms_db: None,
            upper_post_weighted_rms_db: None,
            bass_pre_modal_roughness_db_per_octave2: None,
            bass_post_modal_roughness_db_per_octave2: None,
            bass_modal_roughness_improvement_db_per_octave2: None,
        };
    let scorecard = |post_rms, post_p95, improvement, max_boost_db| AcousticQualityScorecard {
        useful_output: vec![roomeq_model::UsefulOutputEvidence {
            logical_input: None,
            partition: "held_out".into(),
            seat_index: 0,
            permitted_gain_db: 0.0,
            evaluated_band_hz: [20.0, 500.0],
            mean_level_change_db: 0.0,
            unexplained_loss_rms_db: 0.0,
            worst_unexplained_loss_db: None,
            worst_loss_frequency_hz: None,
            loss_band_threshold_db: None,
            loss_bands: Vec::new(),
            bass_evaluated_band_hz: None,
            bass_unexplained_loss_rms_db: None,
            extension_band_hz: None,
            extension_loss_db: None,
            peak_demand_change_db: None,
            target_shortfall_rms_db: None,
        }],
        final_seats: Vec::new(),
        training: partition(post_rms, post_p95, improvement),
        held_out: Some(partition(post_rms, post_p95, improvement)),
        correction_rms_db: 1.0,
        max_boost_db,
        max_electrical_boost_db: None,
        max_cut_db: -1.0,
        induced_group_delay_rms_ms: Some(0.0),
        temporal: TemporalQualityEvidence {
            pre_ringing_audible_db: None,
            latency_ms: Some(0.0),
            available_headroom_db: None,
            phase_evidence_available: true,
            temporal_evidence_available: true,
            coherent_timing: roomeq_model::quality::CoherentTimingEvidence::Unassessed,
            alignment_delay_ms: None,
            total_latency_ms: None,
        },
        correction_band_hz: None,
        evaluated_band_hz: [20.0, 500.0],
        measurement_overlap_hz: Some([20.0, 500.0]),
        finite: true,
    };

    let current = scorecard(2.0, 3.0, 1.0, 12.9);
    let candidate = scorecard(1.0, 1.5, 2.0, 13.0);
    let deltas = super::candidate_deltas(&current, &candidate);
    let numeric_preference = super::candidate_numeric_preference(&candidate, &deltas);
    assert!(
        numeric_preference,
        "relative metrics should prefer this candidate"
    );

    let gate = super::evaluate_quality_gate(
        &candidate,
        roomeq_model::quality::QualityGatePolicy::default(),
        true,
    );
    assert!(!gate.passed);
    assert!(
        gate.violations
            .contains(&"maximum_boost_exceeded".to_string())
    );
    assert_eq!(
        roomeq_model::quality::QualityGatePolicy::default().max_boost_db,
        12.0
    );

    let failed_gate_status = super::candidate_recommendation_status(
        numeric_preference,
        gate.passed,
        Evidence::IndependentMeasuredSeatsEnforced,
        true,
    );
    assert_eq!(
        failed_gate_status,
        Recommendation::CandidateQualityGateFailed
    );
    let report = CandidateReport {
        fixed_level_output_loss: Default::default(),
        fixed_level_comparison: super::PresetComparison::Unavailable {
            reason: "no frozen presets in this test".into(),
        },
        frozen_graph: super::FrozenGraphReceipt {
            target_files: Default::default(),
            global_replay_limitation: None,
            dsp_identity_version: roomeq_model::DspIdentityVersion::CURRENT,
            dsp_sha256: "test-dsp".into(),
            bundle_json_sha256: "test-bundle".into(),
            bundle_path: None,
        },
        playback_evidence: Vec::new(),
        seed_distribution: None,
        config: "candidate.json".into(),
        scorecard: candidate,
        quality_gate: gate,
        robustness: None,
        deltas,
        numeric_preference,
        held_out_evidence_status: Evidence::IndependentMeasuredSeatsEnforced,
        recommendation_status: failed_gate_status,
        recommended: failed_gate_status.is_recommended(),
    };
    let serialized = serde_json::to_value(report).unwrap();
    assert_eq!(serialized["numeric_preference"], true);
    assert_eq!(serialized["recommended"], false);
    assert_eq!(serialized["quality_gate"]["passed"], false);
    assert_eq!(
        serialized["recommendation_status"],
        "candidate_quality_gate_failed"
    );

    let derived = super::candidate_recommendation_status(
        true,
        true,
        Evidence::DeterministicPerturbationRobustnessOnly,
        true,
    );
    assert_eq!(
        derived,
        Recommendation::DeterministicPerturbationsNotIndependentMeasuredEvidence
    );
    assert!(!derived.is_recommended());
    assert_eq!(
        derived.as_str(),
        "deterministic_perturbations_not_independent_measured_evidence"
    );

    let unknown = super::candidate_recommendation_status(
        true,
        true,
        Evidence::UnknownEvidenceNotAuthorizingGeneralization,
        true,
    );
    assert_eq!(unknown, Recommendation::UnknownEvidenceNotPromoted);
    assert!(!unknown.is_recommended());

    let fem = super::candidate_recommendation_status(
        true,
        true,
        Evidence::FemGeneratedModelSpaceOnly,
        true,
    );
    assert_eq!(fem, Recommendation::RecommendedForFemModelSpace);
    assert!(fem.is_recommended());
    assert_ne!(fem, Recommendation::RecommendedForMeasuredGeneralization);

    let synthetic_report_only =
        super::candidate_recommendation_status(true, true, Evidence::SyntheticControlOnly, false);
    assert_eq!(
        synthetic_report_only,
        Recommendation::SyntheticControlReportOnly
    );
    assert!(!synthetic_report_only.is_recommended());

    let independent = super::candidate_recommendation_status(
        true,
        true,
        Evidence::IndependentMeasuredSeatsEnforced,
        true,
    );
    assert_eq!(
        independent,
        Recommendation::RecommendedForMeasuredGeneralization
    );
    assert!(independent.is_recommended());
    let report_only_independent = super::candidate_recommendation_status(
        true,
        true,
        Evidence::IndependentMeasuredSeatsReportOnly,
        true,
    );
    assert_eq!(
        report_only_independent,
        Recommendation::IndependentMeasuredSeatsReportOnly
    );
    assert!(!report_only_independent.is_recommended());
}

#[test]
fn acoustic_input_identity_roundtrips_with_content_digest() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("capture.csv");
    std::fs::write(&path, b"frequency_hz,spl_db\n40,80\n").unwrap();

    let snapshot = snapshot_file("held_out_measurement", &path).unwrap();
    let encoded = serde_json::to_vec(&snapshot.identity).unwrap();
    let decoded: InputFileIdentity = serde_json::from_slice(&encoded).unwrap();

    assert_eq!(decoded, snapshot.identity);
    assert_eq!(decoded.size_bytes, 26);
    assert_eq!(decoded.sha256, sha256_hex(b"frequency_hz,spl_db\n40,80\n"));
    assert_eq!(decoded.role, "held_out_measurement");
}

#[test]
fn acoustic_input_mutation_is_detected_after_scoring() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("training.csv");
    std::fs::write(&path, b"original training bytes").unwrap();
    let snapshot = snapshot_file("training_measurement", &path).unwrap();

    assert!(changed_inputs(std::slice::from_ref(&snapshot)).is_empty());
    std::fs::write(&path, b"mutated training bytes").unwrap();
    let changed = changed_inputs(std::slice::from_ref(&snapshot));

    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].role, "training_measurement");
    assert_eq!(changed[0].path, snapshot.identity.path);
    assert_ne!(
        changed[0].observed_sha256.as_deref(),
        Some(snapshot.identity.sha256.as_str())
    );
    assert!(changed[0].error.is_none());
}

#[cfg(unix)]
#[test]
fn acoustic_input_symlink_retarget_is_detected_after_scoring() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().unwrap();
    let first_path = directory.path().join("first.csv");
    let second_path = directory.path().join("second.csv");
    let link_path = directory.path().join("measurement.csv");
    std::fs::write(&first_path, b"first measurement").unwrap();
    std::fs::write(&second_path, b"second measurement").unwrap();
    symlink(&first_path, &link_path).unwrap();
    let snapshot = snapshot_file("training_measurement", &link_path).unwrap();

    std::fs::remove_file(&link_path).unwrap();
    symlink(&second_path, &link_path).unwrap();
    let changed = changed_inputs(std::slice::from_ref(&snapshot));

    assert_eq!(changed.len(), 1);
    assert!(changed[0].error.as_deref().unwrap().contains("resolves to"));
    assert_eq!(changed[0].observed_sha256, None);
}

#[test]
fn typed_config_inventory_ignores_dotted_metadata_and_binds_handoff_artifacts() {
    use autoeq_core::measurement_contracts::MeasurementProvenance;
    use roomeq_model::{
        InlineMeasurement, MeasurementRef, MeasurementSingle, MeasurementSource, RoomConfig,
        SpeakerConfig,
    };

    let directory = tempfile::tempdir().unwrap();
    let config_path = directory.path().join("recording.json");
    std::fs::write(&config_path, b"{}").unwrap();
    std::fs::write(directory.path().join("response.csv"), b"response").unwrap();
    std::fs::write(directory.path().join("response.wav"), b"wav").unwrap();
    let calibration_sha = "a".repeat(64);
    let artifact_specs = [
        (
            "recording.json",
            autoeq_core::capture_handoff::CaptureArtifactRole::Configuration,
        ),
        (
            "raw.wav",
            autoeq_core::capture_handoff::CaptureArtifactRole::RawAudio,
        ),
        (
            "processed.wav",
            autoeq_core::capture_handoff::CaptureArtifactRole::ProcessedAudio,
        ),
        (
            "response.csv",
            autoeq_core::capture_handoff::CaptureArtifactRole::MagnitudeResponse,
        ),
        (
            "calibration.txt",
            autoeq_core::capture_handoff::CaptureArtifactRole::Calibration,
        ),
        (
            "capture.notes.txt",
            autoeq_core::capture_handoff::CaptureArtifactRole::SupportingEvidence,
        ),
    ];
    for (file, _) in artifact_specs {
        std::fs::write(directory.path().join(file), b"artifact").unwrap();
    }
    let handoff = autoeq_core::capture_handoff::CaptureHandoff {
        version: 1,
        producer: "fixture".into(),
        producer_version: "1".into(),
        session_id: "session-1".into(),
        completion: autoeq_core::capture_handoff::CaptureCompletion::Complete,
        sample_rate_hz: 48_000,
        source_ids: vec!["L".into()],
        microphone_ids: vec!["mic-1".into()],
        repeat_count: 1,
        selected_take_ids: None,
        parent_inventory_file: None,
        configuration_file: "recording.json".into(),
        artifacts: artifact_specs
            .into_iter()
            .map(
                |(file, role)| autoeq_core::capture_handoff::CaptureArtifactIdentity {
                    file: file.into(),
                    role,
                    bytes: 1,
                    sha256: calibration_sha.clone(),
                },
            )
            .collect(),
        takes: vec![autoeq_core::capture_handoff::CaptureTakeIdentity {
            take_id: "take-1".into(),
            source_id: "L".into(),
            repeat_index: 0,
            raw_audio_file: "raw.wav".into(),
            processed_audio_file: "processed.wav".into(),
            response_file: Some("response.csv".into()),
            calibration_file: "calibration.txt".into(),
            provenance: autoeq_core::capture_provenance::CaptureTakeProvenance {
                seat_id: None,
                microphone_id: "mic-1".into(),
                device_id: "input-1".into(),
                offset_samples: None,
                skew_ppm: None,
                residual_uncertainty_us: None,
                correction_applied: autoeq_core::capture_provenance::CaptureCorrection::None,
                timing_reference_id: None,
                calibration_id: calibration_sha,
                gain_db: 0.0,
                calibration_orientation: "on_axis".into(),
                position_m: [0.0; 3],
                position_uncertainty_mm: 1.0,
                preserves_acoustic_delay: false,
                quality_passed: true,
            },
        }],
    };
    let sidecar = directory
        .path()
        .join(autoeq_core::capture_handoff::CAPTURE_HANDOFF_FILENAME);
    std::fs::write(&sidecar, serde_json::to_vec(&handoff).unwrap()).unwrap();

    let mut config = RoomConfig::default();
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(MeasurementSource::Single(MeasurementSingle {
            measurement: MeasurementRef::Inline(InlineMeasurement {
                frequencies: Vec::new(),
                magnitude_db: Vec::new(),
                phase_deg: None,
                name: Some("seat.1".into()),
                wav_path: Some("response.wav".into()),
                csv_path: Some("response.csv".into()),
            }),
            speaker_name: None,
            provenance: MeasurementProvenance::default(),
        })),
    );
    config.recording_config = Some(roomeq_model::RecordingConfiguration {
        capture_handoff_file: Some(autoeq_core::capture_handoff::CAPTURE_HANDOFF_FILENAME.into()),
        ..Default::default()
    });

    let mut paths = Vec::new();
    collect_room_config_file_references(&config, &config_path, "current", &mut paths).unwrap();
    let identities: Vec<_> = paths
        .iter()
        .map(|(role, path)| snapshot_file(role.clone(), path).unwrap().identity)
        .collect();
    let inventory: Vec<_> = identities
        .iter()
        .map(|identity| {
            (
                identity.role.as_str(),
                Path::new(&identity.path)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned(),
            )
        })
        .collect();

    assert!(inventory.contains(&("current_inline_measurement_csv", "response.csv".into())));
    assert!(inventory.contains(&("current_inline_measurement_wav", "response.wav".into())));
    assert!(inventory.contains(&("current_capture_handoff", "capture-handoff.json".into())));
    assert!(inventory.contains(&(
        "current_capture_artifact:supporting_evidence",
        "capture.notes.txt".into()
    )));
    assert!(inventory.contains(&("current_capture_artifact:raw_audio", "raw.wav".into())));
    assert!(inventory.iter().all(|(_, file)| file.as_str() != "seat.1"));
}

#[test]
fn routed_simulation_fitting_seats_match_the_generator_indices_on_every_source() {
    let manifest = AcousticCorpusManifest::load(
        &workspace_root().join("data_tests/roomeq/acoustic_corpus/manifest.json"),
    )
    .unwrap();
    for (id, seats, sources) in [
        ("fem_small_stereo_22_mso", 5, 4),
        ("fem_large_multiseat_21", 3, 3),
    ] {
        let scenario = manifest
            .scenarios
            .iter()
            .find(|case| case.id == id)
            .unwrap();
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&scenario.config).unwrap()).unwrap();
        let expected: Vec<_> = (0..seats).map(|index| format!("lp{index}")).collect();
        assert_eq!(
            config["optimizer"]["multi_seat"]["seat_identity"]["ids"],
            serde_json::json!(expected),
            "{id}"
        );
        let speakers = config["speakers"].as_object().unwrap();
        assert_eq!(speakers.len(), sources);
        for (speaker, source) in speakers {
            let rows = source["measurements"].as_array().unwrap();
            assert_eq!(rows.len(), seats);
            let mut found = BTreeSet::new();
            for row in rows {
                let seat = row["name"].as_str().unwrap();
                assert!(
                    row["path"]
                        .as_str()
                        .unwrap()
                        .ends_with(&format!("_{seat}.csv")),
                    "{id} {speaker} {seat}"
                );
                found.insert(seat.to_owned());
            }
            assert_eq!(found, expected.iter().cloned().collect(), "{id} {speaker}");
        }
    }
}

#[test]
fn repository_scenario_inventory_binds_training_and_held_out_files() {
    let manifest_path = workspace_root().join("data_tests/roomeq/acoustic_corpus/manifest.json");
    let manifest = AcousticCorpusManifest::load(&manifest_path).unwrap();
    let scenario = manifest
        .scenarios
        .iter()
        .find(|scenario| scenario.id == "measured_stereo_8361a")
        .unwrap();

    let inputs = scenario_input_snapshots(scenario).unwrap();
    let roles: BTreeSet<_> = inputs
        .iter()
        .map(|input| input.identity.role.as_str())
        .collect();

    assert!(roles.contains("scenario_config"));
    assert!(roles.contains("current_training_measurement"));
    assert!(roles.contains("held_out_measurement:L:unnamed"));
    assert!(roles.contains("held_out_measurement:R:unnamed"));
    assert!(inputs.iter().all(|input| input.identity.size_bytes > 0));
    assert!(
        inputs
            .iter()
            .all(|input| !Path::new(&input.identity.path).is_absolute())
    );

    let renamed = tempfile::NamedTempFile::new().unwrap();
    let training = inputs
        .iter()
        .find(|f| f.identity.role == "current_training_measurement")
        .unwrap();
    std::fs::copy(&training.resolved_path, renamed.path()).unwrap();
    let mut duplicate = scenario.clone();
    duplicate.held_out[0].path = renamed.path().to_owned();
    assert!(
        scenario_input_snapshots(&duplicate)
            .unwrap_err()
            .to_string()
            .contains("repeats fitting input")
    );
}

#[test]
fn changing_reserved_sweeps_changes_the_score_but_preserves_the_frozen_preset() {
    use std::io::Write;

    let manifest = AcousticCorpusManifest::load(
        &workspace_root().join("data_tests/roomeq/acoustic_corpus/manifest.json"),
    )
    .unwrap();
    let mut scenario = manifest
        .scenarios
        .into_iter()
        .find(|case| case.id == "measured_stereo_8361a")
        .unwrap();
    scenario.robustness = None;
    let scratch = tempfile::tempdir().unwrap();
    let evaluate = |case: &AcousticCorpusScenario| {
        evaluate_variant(
            case,
            case.override_config.as_deref(),
            "current",
            Some(scratch.path()),
            scratch.path(),
        )
        .unwrap()
    };
    let original = evaluate(&scenario);
    for (index, measurement) in scenario.held_out.iter_mut().enumerate() {
        let curve =
            load_curve_from_csv_with_frequency_samples(&measurement.path, usize::MAX).unwrap();
        let phase = curve.phase.as_ref().unwrap();
        measurement.path = scratch.path().join(format!("reserved-{index}.csv"));
        let mut file = std::fs::File::create(&measurement.path).unwrap();
        writeln!(file, "frequency_hz,spl_db,phase_deg").unwrap();
        for ((frequency, level), angle) in curve.freq.iter().zip(&curve.spl).zip(phase) {
            writeln!(file, "{frequency},{},{angle}", -level).unwrap();
        }
    }
    let changed = evaluate(&scenario);
    assert_eq!(
        original.frozen_graph.dsp_sha256,
        changed.frozen_graph.dsp_sha256
    );
    assert_ne!(
        original.frozen_graph.bundle_path,
        changed.frozen_graph.bundle_path
    );
    let first = original.seed_distribution.as_ref().unwrap();
    let second = changed.seed_distribution.as_ref().unwrap();
    assert!(
        first.accepted_useful_rate > 0.0,
        "the control must exercise a correction"
    );
    assert_eq!(first.selected_seed, second.selected_seed);
    assert_eq!(first.accepted_useful_rate, second.accepted_useful_rate);
    assert_eq!(original.scorecard.training, changed.scorecard.training);
    let before = original.scorecard.held_out.as_ref().unwrap();
    let after = changed.scorecard.held_out.as_ref().unwrap();
    assert!((before.post_weighted_rms_median_db - after.post_weighted_rms_median_db).abs() > 0.25);
    for receipt in [original.frozen_graph, changed.frozen_graph] {
        let relative = receipt.bundle_path.unwrap();
        assert!(relative.is_relative());
        let bundle =
            roomeq_workflow::load_output_bundle_frozen(&scratch.path().join(relative)).unwrap();
        assert_eq!(bundle.raw_graph_sha256(), receipt.bundle_json_sha256);
        assert_eq!(
            bundle.dsp_sha256(scenario.sample_rate).unwrap(),
            receipt.dsp_sha256
        );
    }
}

#[test]
fn named_physical_captures_align_by_identity_not_manifest_order() {
    let measurement = |channel: &str, seat: &str| roomeq_model::quality::HeldOutMeasurement {
        channel: channel.into(),
        path: "unused.csv".into(),
        seat_id: Some(seat.into()),
        evidence_class: roomeq_model::quality::HeldOutEvidenceClass::Unknown,
    };
    let curve = |value| Curve {
        freq: vec![20.0, 100.0].into(),
        spl: vec![value; 2].into(),
        ..Default::default()
    };
    let captures = vec![
        measurement("L", "b"),
        measurement("sub", "a"),
        measurement("L", "a"),
        measurement("sub", "b"),
    ];
    let curves = vec![curve(2.0), curve(10.0), curve(1.0), curve(20.0)];
    let (physical, labels) = align_held_out_captures(&captures, &curves, true).unwrap();
    assert_eq!(labels.unwrap(), ["a", "b"]);
    assert_eq!(physical["L"][0].spl[0], 1.0);
    assert_eq!(physical["sub"][0].spl[0], 10.0);
    assert_eq!(physical["L"][1].spl[0], 2.0);
    assert_eq!(physical["sub"][1].spl[0], 20.0);
    let mut bad = captures.clone();
    bad[3].seat_id = Some("c".into());
    assert!(
        align_held_out_captures(&bad, &curves, true)
            .unwrap_err()
            .to_string()
            .contains("different seat")
    );
    bad[3].seat_id = Some("a".into());
    assert!(
        align_held_out_captures(&bad, &curves, true)
            .unwrap_err()
            .to_string()
            .contains("duplicate")
    );
    bad[3].seat_id = None;
    assert!(
        align_held_out_captures(&bad, &curves, true)
            .unwrap_err()
            .to_string()
            .contains("mix")
    );
    for measurement in &mut bad {
        measurement.seat_id = None;
    }
    assert!(align_held_out_captures(&bad, &curves, true).is_err());
    assert!(align_held_out_captures(&bad, &curves, false).is_ok());
}

#[test]
fn frozen_seat_replay_keeps_the_verified_fir_after_the_package_moves() {
    let source = tempfile::tempdir().unwrap();
    let exports = tempfile::tempdir().unwrap();
    let ir = source.path().join("gain.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut wav = hound::WavWriter::create(&ir, spec).unwrap();
    wav.write_sample(0.5_f32).unwrap();
    wav.finalize().unwrap();
    let convolution = roomeq_model::PluginConfigWrapper {
        plugin_type: "convolution".into(),
        parameters: serde_json::json!({"ir_file": "gain.wav"}),
    };
    let mut result = RoomOptimizationResult {
        channels: std::collections::HashMap::from([(
            "L".into(),
            build_channel_dsp_chain("L", None, vec![convolution], &[]),
        )]),
        channel_results: Default::default(),
        deployed_source_curves: Default::default(),
        combined_pre_score: 0.0,
        combined_post_score: 0.0,
        finalized_decisions: None,
        metadata: serde_json::from_value(serde_json::json!({
            "pre_score": 0.0, "post_score": 0.0, "algorithm": "fixture", "iterations": 0,
            "timestamp": "test",
            "final_convolution_sha256": {"gain.wav": sha256_hex(&std::fs::read(&ir).unwrap())}
        }))
        .unwrap(),
    };
    let config = roomeq_model::RoomConfig::default();
    let temporary = {
        let (receipt, _assets) = freeze_graph(
            &mut result.clone(),
            &config,
            48_000.,
            source.path(),
            None,
            "fir",
            "current",
        )
        .unwrap();
        assert!(receipt.bundle_path.is_none());
        receipt
    };
    let (receipt, assets) = freeze_graph(
        &mut result,
        &config,
        48_000.,
        source.path(),
        Some(exports.path()),
        "fir",
        "current",
    )
    .unwrap();
    assert_eq!(temporary.dsp_sha256, receipt.dsp_sha256);
    let saved = receipt.bundle_path.unwrap();
    let moved = exports.path().join("moved");
    std::fs::rename(saved.parent().unwrap(), &moved).unwrap();
    std::fs::remove_file(ir).unwrap();
    let reopened = roomeq_workflow::load_output_bundle_frozen(&moved.join("graph.json")).unwrap();
    assert_eq!(receipt.dsp_sha256, reopened.dsp_sha256(48_000.).unwrap());
    let curve = Curve {
        freq: vec![40., 100., 250.].into(),
        spl: Array1::zeros(3),
        phase: Some(Array1::zeros(3)),
        ..Default::default()
    };
    let captures = std::collections::BTreeMap::from([("L".into(), vec![curve])]);
    let inputs = vec!["L".into()];
    let playback = replay_qa_partition(
        &result,
        assets.path(),
        &config,
        &captures,
        &inputs,
        48_000.,
        "held_out",
    )
    .unwrap();
    for (pre, post) in playback[0]
        .baseline
        .spl
        .iter()
        .zip(&playback[0].delivered.spl)
    {
        assert!((post - pre - 20.0 * 0.5_f64.log10()).abs() < 1.0e-8);
    }
    assert!(
        replay_qa_partition(
            &result,
            source.path(),
            &config,
            &captures,
            &inputs,
            48_000.,
            "held_out",
        )
        .is_err()
    );
}

#[test]
#[ignore = "score the preregistered FEM preset from ROOMEQ_PEQ_STUDY_DIR"]
fn replay_frozen_fem_gain_study() -> Result<()> {
    use roomeq_model::DspIdentityVersion;
    use serde_json::{Value, json};
    let dir =
        PathBuf::from(std::env::var_os("ROOMEQ_PEQ_STUDY_DIR").context("missing study directory")?);
    let training_bytes = std::fs::read(dir.join("training.json"))?;
    let training: Value = serde_json::from_slice(&training_bytes)?;
    let dsp_identity_version = training
        .get("dsp_identity_version")
        .map(|value| serde_json::from_value::<DspIdentityVersion>(value.clone()))
        .transpose()?
        .unwrap_or_default();
    anyhow::ensure!(
        training["study"] == "aligned_peak_gain_grid_v2" && training["validation_input_count"] == 0,
        "expected the training-only peak-gain study"
    );
    let inputs = dir.join("inputs");
    for (name, digest) in training["inputs_sha256"]
        .as_object()
        .context("missing input digests")?
    {
        anyhow::ensure!(
            sha256_hex(&std::fs::read(inputs.join(name))?) == digest.as_str().unwrap_or_default(),
            "training input changed: {name}"
        );
    }
    let (config, _, _) = load_config(
        &inputs.join("config.json"),
        Some(&inputs.join("qa_optimizer_de_multiseat.json")),
    )?;
    let captures = roomeq_workflow::room_optimization::seat_replay::capture_training(&config)?;
    let scratch = tempfile::tempdir()?;
    let manifest = AcousticCorpusManifest::load(
        &workspace_root().join("data_tests/roomeq/acoustic_corpus/manifest.json"),
    )
    .map_err(anyhow::Error::msg)?;
    let scenario = manifest
        .scenarios
        .iter()
        .find(|s| s.id == "fem_medium_multiseat_20")
        .context("missing corpus case")?;
    let rate = scenario.sample_rate;
    // Supply native training-channel context for temporal QA. Only the saved DSP is replayed.
    let template = roomeq_workflow::optimize_room(&config, rate, None, Some(scratch.path()))?;
    let mut variants = Vec::new();
    for (name, expected) in [
        ("structural", &training["structural_playback_sha256"]),
        ("selected", &training["winner"]["playback_sha256"]),
    ] {
        let path = dir.join(format!("{name}.json"));
        let frozen =
            roomeq_workflow::load_output_bundle_frozen(&path).map_err(|e| anyhow!("{e}"))?;
        let digest = frozen.dsp_sha256_for_version(rate, dsp_identity_version)?;
        anyhow::ensure!(
            Some(digest.as_str()) == expected.as_str(),
            "wrong {name} playback graph"
        );
        if name == "selected" {
            // The preregistration identifies the winner using the original v1 algorithm.
            anyhow::ensure!(
                frozen.dsp_sha256_for_version(rate, DspIdentityVersion::V1)?
                    == "1a4a43673f9bac523912d105e9040ae1e9332a833096d0f2e7a3860d17814134",
                "expected the preset frozen before reserved-seat evaluation"
            );
        }
        let graph = frozen.output();
        anyhow::ensure!(
            graph.global_plugins.is_empty()
                && frozen.resources().next().is_none()
                && graph.channels.len() == 2
                && graph.channels.values().all(|c| c.drivers.is_none()
                    && c.plugins
                        .iter()
                        .all(|p| matches!(p.plugin_type.as_str(), "eq" | "gain"))),
            "expected direct IIR stereo"
        );
        if name == "structural" {
            anyhow::ensure!(
                serde_json::to_value(&graph.channels)? == serde_json::to_value(&template.channels)?,
                "stored control differs from the shipped preset"
            );
        }
        let mut result = template.clone();
        result.channels.clone_from(&graph.channels);
        result.metadata = graph.metadata.clone().context("missing frozen metadata")?;
        result.finalized_decisions = None;
        let receipt = FrozenGraphReceipt {
            target_files: super::output_loss::target_files(&frozen)?,
            global_replay_limitation: super::preset_comparison::global_replay_limitation(graph),
            dsp_identity_version,
            dsp_sha256: digest,
            bundle_json_sha256: frozen.raw_graph_sha256().to_owned(),
            bundle_path: Some(path),
        };
        variants.push((name, result, receipt));
    }
    let platform = AcousticBaselinePlatform::current();
    let baseline_path =
        workspace_root().join(default_baseline_path_for(&platform.os, &platform.arch));
    let history = if baseline_path.is_file() {
        let history = AcousticCorpusBaseline::load(&baseline_path).map_err(anyhow::Error::msg)?;
        history
            .validate_for_platform(&platform)
            .map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            history.version == manifest.version,
            "baseline and corpus versions differ"
        );
        Some(history)
    } else {
        None
    };
    let quality_config = QualityEvaluationConfig {
        min_freq_hz: scenario.evaluation_band_hz[0],
        max_freq_hz: scenario.evaluation_band_hz[1],
        schroeder_hz: scenario.schroeder_hz,
        normalize_level: true,
    };
    let mut playback = std::collections::BTreeMap::new();
    let mut comparisons = serde_json::Map::new();
    for (name, result, receipt) in variants {
        let variant = score_frozen_variant(
            scenario,
            &config,
            &captures,
            result,
            receipt,
            scratch.path(),
            name,
        )?;
        let mut reserved = Vec::new();
        for seat in variant
            .playback_evidence
            .iter()
            .filter(|s| s.partition == "held_out")
        {
            let single = evaluate_acoustic_quality(
                std::slice::from_ref(&seat.baseline),
                std::slice::from_ref(&seat.delivered),
                &[],
                &[],
                None,
                quality_config,
                TemporalQualityEvidence::default(),
            )
            .map_err(anyhow::Error::msg)?;
            reserved.push(json!({"source": seat.logical_input, "seat": seat.seat_label,
                "pre_rms_db": single.training.pre_weighted_rms_median_db, "post_rms_db": single.training.post_weighted_rms_median_db,
                "improvement_db": single.training.improvement_median_db}));
        }
        anyhow::ensure!(
            reserved.len() == 4 && variant.scorecard.training.curve_count == 6,
            "expected six training and four reserved sweeps"
        );
        let gate = evaluate_quality_gate(&variant.scorecard, QualityGatePolicy::default(), true);
        let historical_comparison = history
            .as_ref()
            .and_then(|h| h.get(&scenario.id))
            .map(|metrics| {
                compare_quality_to_baseline(
                    &variant.scorecard,
                    metrics,
                    QualityRegressionPolicy::default(),
                )
            })
            .transpose()
            .map_err(anyhow::Error::msg)?;
        comparisons.insert(
            name.to_owned(),
            json!({"graph": variant.frozen_graph, "scorecard": variant.scorecard,
                "reserved_seats": reserved, "absolute_gate": gate, "historical_comparison": historical_comparison,
                "robustness": variant.robustness}),
        );
        playback.insert(name, variant);
    }
    let swap = PresetComparison::evaluate(scenario, &playback["structural"], &playback["selected"]);
    anyhow::ensure!(
        matches!(&swap, PresetComparison::Evaluated(_)),
        "fixed-level preset comparison unavailable: {swap:?}"
    );
    let report = json!({"case": scenario.id, "training_receipt_sha256": sha256_hex(&training_bytes),
        "shipped_to_selected_at_fixed_level": swap,
        "variants": comparisons, "evaluation_band_hz": scenario.evaluation_band_hz, "sample_rate_hz": rate});
    let mut file = tempfile::NamedTempFile::new_in(&dir)?;
    serde_json::to_writer_pretty(&mut file, &report)?;
    file.persist_noclobber(dir.join("reserved.json"))?;
    Ok(())
}

#[test]
fn qa_physical_replay_detects_sub_only_fault_and_missing_capture() {
    use roomeq_model::{
        BassManagementRoute, BassManagementRoutingGraph, RoomConfig, SystemConfig, SystemModel,
    };
    use std::collections::{BTreeMap, HashMap};
    let mut config = RoomConfig {
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: HashMap::from([("L".into(), "left".into()), ("LFE".into(), "sub".into())]),
            subwoofers: Some(roomeq_model::SubwooferSystemConfig {
                config: Default::default(),
                crossover: None,
                routing: Default::default(),
                outputs: Vec::new(),
            }),
            bass_management: Some(roomeq_model::BassManagementConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    config.optimizer.max_freq = 10_000.0;
    let mut bass =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false).unwrap();
    let route = |destination: &str, sub: bool| BassManagementRoute {
        group_id: None,
        source_channel: "left".into(),
        source_index: 0,
        destination: destination.into(),
        destination_index: usize::from(sub),
        pre_chain_channel: Some("left".into()),
        post_chain_channel: Some(destination.into()),
        route_kind: if sub {
            "redirected_bass_lowpass_to_sub"
        } else {
            "main_highpass_to_self"
        }
        .into(),
        crossover_type: "LR24".into(),
        high_pass_hz: (!sub).then_some(120.0),
        low_pass_hz: sub.then_some(120.0),
        gain_db: 0.0,
        gain_linear: 1.0,
        matrix_gain: 1.0,
        delay_ms: 0.0,
        polarity_inverted: false,
    };
    bass.routing_graph = Some(BassManagementRoutingGraph {
        physical_sub_output: "sub".into(),
        physical_sub_outputs: Vec::new(),
        stereo_routing: None,
        input_channels: vec!["left".into()],
        output_channels: vec!["left".into(), "sub".into()],
        routes: vec![route("left", false), route("sub", true)],
        matrix: None,
        input_trim_db: HashMap::new(),
        post_dsp_main_alignment_band_hz: None,
        advisories: vec![],
    });
    let mut metadata: roomeq_model::OptimizationMetadata = serde_json::from_value(serde_json::json!({
            "pre_score": 0.0, "post_score": 0.0, "algorithm": "fixture", "iterations": 0, "timestamp": "test"
        })).unwrap();
    metadata.bass_management = Some(bass);
    let mut result = RoomOptimizationResult {
        finalized_decisions: None,
        channels: HashMap::from([
            (
                "left".into(),
                build_channel_dsp_chain("left", None, vec![], &[]),
            ),
            (
                "sub".into(),
                build_channel_dsp_chain("sub", None, vec![], &[]),
            ),
        ]),
        channel_results: HashMap::new(),
        deployed_source_curves: HashMap::new(),
        combined_pre_score: 0.0,
        combined_post_score: 0.0,
        metadata,
    };
    let mut routed = result.clone();
    let routing = routed
        .metadata
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    routing.matrix = Some(roomeq_model::BassManagementMatrix {
        input_channel_map: vec![0],
        output_channel_map: vec![0, 1],
        matrix: vec![1.0, 1.0],
        route_count: 2,
    });
    let mut graph = routed.to_dsp_chain_output();
    assert_eq!(graph.global_plugins.len(), 1);
    assert_eq!(
        super::preset_comparison::global_replay_limitation(&graph),
        None
    );
    graph.global_plugins[0].parameters["matrix"][1] = serde_json::json!(0.0);
    assert!(super::preset_comparison::global_replay_limitation(&graph).is_some());
    let mut graph = routed.to_dsp_chain_output();
    let mut xtc = roomeq_engine::output::create_gain_plugin(0.0);
    xtc.plugin_type = "xtc".into();
    graph.global_plugins.push(xtc);
    assert!(super::preset_comparison::global_replay_limitation(&graph).is_some());
    let curve = Curve {
        freq: vec![20.0, 40.0, 80.0, 120.0, 200.0, 1000.0, 10_000.0].into(),
        spl: Array1::zeros(7),
        phase: Some(Array1::zeros(7)),
        ..Default::default()
    };
    let physical = BTreeMap::from([
        ("left".into(), vec![curve.clone()]),
        ("sub".into(), vec![curve]),
    ]);
    let inputs = vec!["left".into()];
    let current = replay_qa_partition(
        &result,
        Path::new("."),
        &config,
        &physical,
        &inputs,
        48_000.0,
        "held_out",
    )
    .unwrap();
    assert_eq!(current[0].physical_outputs, ["left", "sub"]);
    assert!(
        current[0]
            .delivered
            .spl
            .iter()
            .all(|gain| gain.abs() < 1e-6)
    );
    let sub = &mut result
        .metadata
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap()
        .routes[1];
    sub.gain_db = -30.0;
    sub.gain_linear = 10.0_f64.powf(-30.0 / 20.0);
    sub.matrix_gain = sub.gain_linear;
    let faulty = replay_qa_partition(
        &result,
        Path::new("."),
        &config,
        &physical,
        &inputs,
        48_000.0,
        "held_out",
    )
    .unwrap();
    assert!(
        faulty[0].delivered.spl[0] < -20.0,
        "sub-only fault vanished from source playback"
    );
    let score = evaluate_acoustic_quality(
        &[current[0].baseline.clone()],
        &[faulty[0].delivered.clone()],
        &[],
        &[],
        None,
        QualityEvaluationConfig {
            min_freq_hz: 20.0,
            max_freq_hz: 10_000.0,
            schroeder_hz: None,
            normalize_level: true,
        },
        Default::default(),
    )
    .unwrap();
    let gate = evaluate_quality_gate(&score, QualityGatePolicy::default(), true);
    assert!(
        !gate.violations.is_empty(),
        "sub-only fault did not fail acoustic quality: {score:?}"
    );
    let scenario: AcousticCorpusScenario = serde_json::from_value(serde_json::json!({
        "id": "physical-replay-fixture", "tier": "pr", "provenance": "synthetic",
        "topology": "2.1", "sample_rate": 48000.0, "config": "unused.json",
        "evaluation_band_hz": [20.0, 10000.0],
        "robustness": {"seeds": [42], "noise_peak_db": 0.1, "coherence_floor": 0.9,
        "seat_dropout_fraction": 0.5, "level_calibration_error_db": 0.2,
        "head_position": {"level_db": 2.0, "timing_ms": 0.3}}
    }))
    .unwrap();
    let mut two_seats = physical.clone();
    for curves in two_seats.values_mut() {
        curves.push(curves[0].clone());
    }
    let mut named_training = replay_qa_partition(
        &result,
        Path::new("."),
        &config,
        &two_seats,
        &inputs,
        48_000.0,
        "training",
    )
    .unwrap();
    for seat in &mut named_training {
        seat.seat_label = Some(format!("training-{}", seat.seat_index));
    }
    let robustness = evaluate_robustness(
        &scenario,
        &result,
        Path::new("."),
        &inputs,
        &config,
        &two_seats,
        &BTreeMap::new(),
        &named_training,
        &score,
        Default::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(robustness.playback_evidence.len(), 1);
    let retained = &robustness.playback_evidence[0].seats;
    assert_eq!(
        retained.len(),
        1,
        "dropout must remove a whole seat, not a physical branch"
    );
    assert_eq!(retained[0].physical_outputs, ["left", "sub"]);
    assert_eq!(retained[0].seat_index, 1);
    assert_eq!(retained[0].seat_label.as_deref(), Some("training-1"));
    assert_eq!(robustness.head_position_evidence, "synthetic_proxy");
    assert!(robustness.head_position_timing_evidence_available);
    assert_eq!(robustness.head_position_level_db, Some(2.0));
    assert_eq!(robustness.head_position_timing_ms, Some(0.3));
    assert!(
        retained[0].delivered.spl[0] < -20.0,
        "robustness lost the sub-only fault"
    );
    let mut named_scenario = scenario.clone();
    for channel in ["left", "sub"] {
        for label in ["a", "b"] {
            named_scenario
                .held_out
                .push(roomeq_model::quality::HeldOutMeasurement {
                    channel: channel.into(),
                    path: "unused.csv".into(),
                    seat_id: Some(label.into()),
                    evidence_class: roomeq_model::quality::HeldOutEvidenceClass::Unknown,
                });
        }
    }
    let mut held_baseline = score.clone();
    held_baseline.held_out = Some(score.training.clone());
    let named = evaluate_robustness(
        &named_scenario,
        &result,
        Path::new("."),
        &inputs,
        &config,
        &std::collections::BTreeMap::new(),
        &two_seats,
        &named_training,
        &held_baseline,
        Default::default(),
    )
    .unwrap()
    .unwrap();
    assert_eq!(named.playback_evidence[0].seats[0].seat_index, 1);
    assert_eq!(
        named.playback_evidence[0].seats[0].seat_label.as_deref(),
        Some("b")
    );
    let mut missing = physical.clone();
    missing.remove("sub");
    assert!(
        replay_qa_partition(
            &result,
            Path::new("."),
            &config,
            &missing,
            &inputs,
            48_000.0,
            "held_out"
        )
        .is_err()
    );
    let serialized = serde_json::to_value(&faulty[0]).unwrap();
    assert_eq!(serialized["logical_input"], "left");
    assert_eq!(serialized["partition"], "held_out");
}

#[test]
fn default_baseline_path_is_scoped_to_the_execution_platform() {
    assert_eq!(
        default_baseline_path_for("linux", "x86_64"),
        PathBuf::from("data_tests/roomeq/acoustic_corpus/baseline.linux-x86_64.json")
    );
    assert_eq!(
        default_baseline_path_for("macos", "aarch64"),
        PathBuf::from("data_tests/roomeq/acoustic_corpus/baseline.json")
    );
    assert_eq!(
        default_baseline_path_for("freebsd", "x86_64"),
        PathBuf::from("data_tests/roomeq/acoustic_corpus/baseline.freebsd-x86_64.json")
    );
}

#[test]
fn held_out_application_preserves_grid_and_is_finite() {
    let curve = Curve {
        freq: Array1::from(vec![20.0, 100.0, 1000.0, 10_000.0]),
        spl: Array1::zeros(4),
        ..Default::default()
    };
    let mut chain = build_channel_dsp_chain("left", None, vec![], &[]);
    chain.plugins.push(create_gain_plugin(-3.0));
    let corrected = apply_channel_dsp_chain_to_curve(&chain, &curve, 48_000.0).expect("correction");
    assert_eq!(corrected.freq, curve.freq);
    assert!(corrected.spl.iter().all(|value| value.is_finite()));
    assert!(corrected.spl.iter().any(|value| value.abs() > 1e-6));
}

#[test]
fn controlled_measurement_noise_is_seeded_and_sets_coherence() {
    let original = Curve {
        freq: Array1::from(vec![20.0, 100.0, 1_000.0]),
        spl: Array1::zeros(3),
        ..Default::default()
    };
    let mut first = original.clone();
    let mut repeated = original.clone();
    let mut other = original;
    apply_deterministic_measurement_noise(&mut first, 42, 0.2, 0.8);
    apply_deterministic_measurement_noise(&mut repeated, 42, 0.2, 0.8);
    apply_deterministic_measurement_noise(&mut other, 43, 0.2, 0.8);
    assert_eq!(first.spl, repeated.spl);
    assert_ne!(first.spl, other.spl);
    assert!(first.spl.iter().all(|value| value.abs() <= 0.2));
    assert!(first.coherence.unwrap().iter().all(|value| *value == 0.8));
}

#[test]
fn head_position_proxy_is_seeded_bounded_and_phase_explicit() {
    let mut with_phase = Curve {
        freq: Array1::from(vec![20.0, 200.0, 1_000.0, 10_000.0]),
        spl: Array1::zeros(4),
        phase: Some(Array1::zeros(4)),
        ..Default::default()
    };
    let mut repeat = with_phase.clone();
    let config = HeadPositionPerturbationConfig {
        level_db: 3.0,
        timing_ms: 0.4,
    };
    assert!(config.validate().is_ok());
    assert!(apply_head_position_perturbation(
        &mut with_phase,
        7,
        &config,
        Some(200.0),
    ));
    assert!(apply_head_position_perturbation(
        &mut repeat,
        7,
        &config,
        Some(200.0),
    ));
    assert_eq!(with_phase.spl, repeat.spl);
    assert_eq!(with_phase.phase, repeat.phase);
    assert!(with_phase.spl[0].abs() <= 1e-12);
    assert!(with_phase.spl[3].abs() <= config.level_db);
    assert!(with_phase.phase.as_ref().unwrap()[3].abs() > 1e-6);

    let mut magnitude_only = Curve {
        freq: Array1::from(vec![20.0, 1_000.0]),
        spl: Array1::zeros(2),
        ..Default::default()
    };
    assert!(!apply_head_position_perturbation(
        &mut magnitude_only,
        7,
        &config,
        Some(200.0),
    ));
    assert!(magnitude_only.spl[1].abs() > 0.0);
}

#[test]
fn robustness_summary_marks_missing_head_position_evidence() {
    assert_eq!(head_position_evidence_label(None, true), "not_provided");
    let config = HeadPositionPerturbationConfig {
        level_db: 2.0,
        timing_ms: 0.3,
    };
    assert_eq!(
        head_position_evidence_label(Some(&config), false),
        "synthetic_proxy_timing_evidence_missing"
    );
    assert_eq!(
        head_position_evidence_label(Some(&config), true),
        "synthetic_proxy"
    );
}
