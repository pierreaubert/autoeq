
use super::super::apply::apply_final_channel_level_alignment;
use super::super::apply::apply_final_channel_level_alignment_with_evidence;
use super::baseline::baseline_has_safety_evidence;
use super::baseline::fallback_selection_score;
use super::configured::configured_reference_changed;
use super::correction_safety_gate_context::rebuild;
use super::diagnostic::diagnostic_graph_hashes;
use super::diagnostic::diagnostic_result_value;
use super::failed::failed_stage_checks;
use super::failed::initialize_pending_native_acceptance;
use super::failed::reconcile_configured_fallback_outcome;
use super::failed::refinement_delay_reference;
use super::failed::refresh_responses;
use super::failed::retain_failed_candidate_checks;
use super::install::install_attenuation;
#[cfg(test)]
use super::install::install_output_attenuation;
use super::install::install_output_attenuation_requirements;
use super::install::install_spectral_attenuation;
use super::helpers::has_repeated_eq_sections;
use super::helpers::rejected_electrical_outputs;
use super::helpers::temporal_replay_inputs;
use super::helpers::without_common_post_eq;
use super::output_mod::output_safety_attenuation_budget_checks;
use super::output_mod::output_safety_attenuation_failure;
use super::publish::publish_baseline;
use super::publish::publish_baseline_with_alignment;
use super::record::finish_ctc_without_room_seat_evidence;
use super::record::record_final_electrical_stage;
use super::record::record_output_safety_attenuation_budget;
use super::record::record_rejected_crossover_checks;
use super::scale::scale_correction;
use super::scale::scale_plugin;
use super::select::select;
use super::select::select_with_diagnostic_sink;
use super::sub_output_limiter;
use super::verify::verify_declared_physical_drive;
use super::verify::verify_delivered_channel_alignment;

#[test]
fn dedup_trial_parameters_keeps_first_occurrence() {
    let deduped = super::dedup_trial_parameters(vec![
        (0.75, 0.75, "output", 0.0),
        (0.5, 0.5, "output", 0.0),
        (0.75, 0.75, "output", 0.0),
        (0.75, 0.75, "common", 0.0),
    ]);
    assert_eq!(
        deduped,
        vec![
            (0.75, 0.75, "output", 0.0),
            (0.5, 0.5, "output", 0.0),
            (0.75, 0.75, "common", 0.0),
        ]
    );
}

#[test]
fn deployed_acceptance_comparison_detects_physical_target_mutation() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let curve = crate::test_fixtures::flat_curve();
    result
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
        curve: (&curve).into(),
        measurement_alignment_gain_db: 3.0,
    });
    let snapshot = configured_acceptance_graph(&result);
    let mut gain_changed = result.clone();
    gain_changed
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target
        .as_mut()
        .unwrap()
        .measurement_alignment_gain_db = -3.0;
    assert_ne!(configured_acceptance_graph(&gain_changed), snapshot);
    let mut target_changed = result.clone();
    target_changed
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target
        .as_mut()
        .unwrap()
        .curve
        .spl[1] += 1.0;
    assert_ne!(configured_acceptance_graph(&target_changed), snapshot);
    let mut removed = result.clone();
    removed
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target = None;
    assert_ne!(configured_acceptance_graph(&removed), snapshot);
    assert_eq!(configured_acceptance_graph(&result), snapshot);
}

use super::*;
use roomeq_model::StageStatus;

#[test]
fn temporal_reuse_requires_unchanged_chain_measurement_and_fir() {
    let (result, _) = fixture();
    let original = temporal_replay_inputs(&result);
    let mut changed = result.clone();
    changed
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .push(roomeq_engine::output::create_gain_plugin(-1.0));
    assert_ne!(original, temporal_replay_inputs(&changed));
    let mut changed = result.clone();
    changed
        .channel_results
        .get_mut("L")
        .unwrap()
        .initial_curve
        .spl[0] += 1.0;
    assert_ne!(original, temporal_replay_inputs(&changed));
    let mut changed = result.clone();
    changed.channel_results.get_mut("L").unwrap().fir_coeffs = Some(vec![0.5, 0.5]);
    assert_ne!(original, temporal_replay_inputs(&changed));
    let mut report_only = result.clone();
    report_only.metadata.stage_outcomes.clear();
    assert_eq!(original, temporal_replay_inputs(&report_only));
}

#[test]
fn without_post_eq_retains_prior_eq_routing_and_sub_correction() {
    let (mut result, mut config) = fixture();
    config.system = Some(
        serde_json::from_value(serde_json::json!({
            "model": "stereo", "speakers": {"L": "L", "R": "R"},
            "subwoofers": {"strategy": "mso", "crossover": "xo",
                "outputs": [{"id": "Sub1", "speaker": "sub"}]}
        }))
        .unwrap(),
    );
    config.crossovers = Some(
        serde_json::from_value(serde_json::json!({
            "xo": {"type": "LR24", "frequency": 80.0}
        }))
        .unwrap(),
    );
    result.metadata.bass_management =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false);
    assert!(
        result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .is_some()
    );
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        80.0,
        48_000.0,
        1.0,
        6.0,
    );
    let prior = roomeq_engine::topology::mark_plugin_stage(
        roomeq_engine::output::create_labeled_eq_plugin(
            std::slice::from_ref(&filter),
            "room_eq_correction",
        ),
        "pre_route",
    );
    let crossover = roomeq_engine::topology::mark_route_owned_plugin(
        roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "high"),
    );
    let optional = roomeq_engine::topology::mark_plugin_stage(
        roomeq_engine::output::create_labeled_eq_plugin(std::slice::from_ref(&filter), "post_eq"),
        "pre_route",
    );
    let physical = roomeq_engine::topology::mark_plugin_stage(
        roomeq_engine::output::create_labeled_eq_plugin(std::slice::from_ref(&filter), "post_eq"),
        "post_route",
    );
    result.channels.get_mut("L").unwrap().plugins =
        vec![prior.clone(), crossover.clone(), optional, physical.clone()];
    result.channel_results.get_mut("L").unwrap().biquads = vec![filter];
    let before = serde_json::to_value(&result.channels).unwrap();
    let candidate =
        without_common_post_eq(&result).expect("common Post-EQ gets an explicit alternative");
    assert_eq!(
        serde_json::to_value(&candidate.channels["L"].plugins).unwrap(),
        serde_json::to_value(vec![prior, crossover, physical]).unwrap()
    );
    assert!(candidate.channel_results["L"].biquads.is_empty());
    assert_eq!(serde_json::to_value(&result.channels).unwrap(), before);
    assert!(without_common_post_eq(&candidate).is_none());
    result.metadata.bass_management = None;
    assert!(without_common_post_eq(&result).is_none());
}

fn benefit_seat(
    partition: &str,
    input: &str,
    lower_bound_db: f64,
) -> roomeq_model::FinalSeatEvaluation {
    roomeq_model::FinalSeatEvaluation {
        partition: partition.into(),
        logical_input: input.into(),
        seat_index: 0,
        seat_label: None,
        physical_outputs: vec![input.into()],
        pre_summation_support: Vec::new(),
        post_summation_support: Vec::new(),
        unassessed_bands_hz: Vec::new(),
        evaluated_band_hz: [20.0, 20_000.0],
        pre_weighted_rms_db: 5.0,
        post_weighted_rms_db: 5.0 - lower_bound_db,
        improvement_db: lower_bound_db,
        improvement_lower_bound_db: lower_bound_db,
        band_improvement_db: None,
    }
}

#[test]
fn identity_definition_matches_primary_check_thresholds() {
    let mut metrics = roomeq_model::CorrectionMetricSummary {
        auditory_frequency_measure: "erb_rate".to_string(),
        pre_target_weighted_rms_db: 1.0,
        post_target_weighted_rms_db: 1.0,
        improvement_db: 0.0,
        improvement_ratio: 0.0,
        post_p95_abs_residual_db: 1.0,
        post_worst_abs_residual_db: 1.0,
        correction_rms_db: 0.0,
        max_abs_correction_db: 0.0,
    };
    assert!(super::is_identity_correction(&metrics));
    metrics.correction_rms_db = 1e-5;
    assert!(!super::is_identity_correction(&metrics));
    metrics.correction_rms_db = 0.0;
    metrics.max_abs_correction_db = 1e-5;
    assert!(!super::is_identity_correction(&metrics));
}

#[test]
fn benefit_floor_rejects_uncertainty_bound_training_seats() {
    // Held-out seats never gate benefit; training seats must clear it.
    let seats = vec![
        benefit_seat("training", "L", 0.5),
        benefit_seat("held_out", "L", -1.0),
    ];
    assert!(super::training_seats_show_benefit(&seats, 0.0).is_ok());
    // Within uncertainty, nonfinite, or exactly at the floor: no
    // demonstrated benefit, with the seat named in the diagnostic.
    for bound in [0.0, -0.2, f64::NAN] {
        let seats = vec![
            benefit_seat("training", "L", 0.5),
            benefit_seat("training", "R", bound),
        ];
        let error = super::training_seats_show_benefit(&seats, 0.0)
            .expect_err("uncertainty-bound seat must fail benefit");
        assert!(
            error.contains("'R'") && error.contains("no benefit beyond uncertainty"),
            "unexpected diagnostic: {error}"
        );
    }
}

#[test]
fn selection_defers_without_acceptance_evidence() {
    // Interim compatibility: routes whose pipeline attaches no
    // correction-acceptance report must keep delivering the pipeline
    // result (with a visible skip) instead of failing closed.
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    assert!(result.metadata.correction_acceptance.is_none());
    let store = crate::artifacts::MemoryArtifactStore::new();
    let dir = tempfile::tempdir().unwrap();
    select(
        &mut result,
        &[],
        &std::collections::HashMap::new(),
        &roomeq_model::RoomConfig::default(),
        48_000.0,
        dir.path(),
        &store,
    )
    .expect("missing acceptance evidence must defer, not fail");
    let outcome = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_correction_selection")
        .expect("skip must be recorded");
    assert_eq!(outcome.status, StageStatus::Skipped);
    assert!(
        outcome
            .advisories
            .contains(&"selection_without_acceptance_evidence_deferred".to_string())
    );
}

#[test]
fn unknown_output_safety_budget_id_fails_before_selection_search() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let mut config = roomeq_model::RoomConfig::default();
    config
        .optimizer
        .finalization
        .max_output_safety_attenuation_db
        .insert("stale-output".into(), 3.0);
    let store = crate::artifacts::MemoryArtifactStore::new();
    let dir = tempfile::tempdir().unwrap();
    let error = select(
        &mut result,
        &[],
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
    )
    .expect_err("stale configured output must not be ignored");
    assert!(error.to_string().contains("unknown physical output"));
    assert!(result.metadata.stage_outcomes.is_empty());
}

#[test]
fn output_safety_budget_records_over_limit_stage_diagnostic() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let mut gain = roomeq_engine::output::create_gain_plugin(-7.0);
    gain.parameters["room_eq_safety_gain"] = serde_json::json!(true);
    result.channels.get_mut("L").unwrap().plugins = vec![gain];
    let output_id = serde_json::json!(["channel", "L"]).to_string();
    let mut config = roomeq_model::RoomConfig::default();
    config
        .optimizer
        .finalization
        .max_output_safety_attenuation_db
        .insert(output_id.clone(), 6.0);
    let checks = output_safety_attenuation_budget_checks(&result, &config).unwrap();
    assert_eq!(checks.len(), 1);
    assert!(!checks[0].passed);
    assert_eq!(
        checks[0].id,
        format!("max_output_safety_attenuation_db:{output_id}")
    );
    assert_eq!(checks[0].observed, Some(7.0));
    assert_eq!(checks[0].limit, Some(6.0));
    assert!(output_safety_attenuation_failure(&checks).is_some());
    assert!(record_output_safety_attenuation_budget(&mut result, checks));
    let stage = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_output_safety_attenuation_budget")
        .unwrap();
    assert_eq!(stage.status, StageStatus::Degraded);
    assert!(!stage.checks[0].passed);
}

#[test]
fn explicit_over_budget_without_acceptance_evidence_fails_closed() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let mut gain = roomeq_engine::output::create_gain_plugin(-7.0);
    gain.parameters["room_eq_safety_gain"] = serde_json::json!(true);
    result.channels.get_mut("L").unwrap().plugins = vec![gain];
    let mut config = roomeq_model::RoomConfig::default();
    let output_id = serde_json::json!(["channel", "L"]).to_string();
    config
        .optimizer
        .finalization
        .max_output_safety_attenuation_db
        .insert(output_id, 6.0);
    let store = crate::artifacts::MemoryArtifactStore::new();
    let dir = tempfile::tempdir().unwrap();
    let error = select(
        &mut result,
        &[],
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
    )
    .expect_err("an explicit over-budget graph cannot use the no-evidence skip");
    assert!(
        format!("{error:#}").contains("max_output_safety_attenuation_exceeded"),
        "unexpected CTC refusal: {error:#}"
    );
}

#[test]
fn ctc_over_budget_without_acceptance_evidence_fails_closed() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    result.metadata.ctc = Some(roomeq_model::CtcReport {
        enabled: true,
        source: "synthetic-test".into(),
        artifact: "ctc-test.json".into(),
        speakers: vec!["L".into()],
        ears: vec!["left".into(), "right".into()],
        head_positions: 1,
        fir_taps: 64,
        latency_samples: 32,
        latency_ms: 32.0 / 48.0,
        max_filter_gain_db: 0.0,
        max_condition_number: 1.0,
        mean_reconstruction_error: 0.0,
        worst_position_error: 0.0,
        mean_crosstalk_residual_db: 0.0,
        max_electrical_sum_gain_db: 0.0,
        driver_headroom_limited: false,
        room_eq_correction_applied: false,
        room_eq_correction_channels: Vec::new(),
        delivered_response: None,
        binaural_diagnostics: None,
    });
    assert!(result.metadata.correction_acceptance.is_none());

    let error = finish_ctc_without_room_seat_evidence(
        &mut result,
        vec![StageCheck {
            id: format!(
                "max_output_safety_attenuation_db:{}",
                serde_json::json!(["channel", "L"])
            ),
            kind: roomeq_model::StageCheckKind::Safety,
            passed: false,
            observed: Some(7.0),
            limit: Some(6.0),
            diagnostic: None,
        }],
        Some("configured output budget exceeded"),
    )
    .expect_err("CTC cannot silently bypass an explicit output safety budget");
    assert!(
        format!("{error:#}").contains("max_output_safety_attenuation_exceeded"),
        "unexpected CTC refusal: {error:#}"
    );
    assert!(result.metadata.stage_outcomes.iter().any(|stage| {
        stage.stage == "final_output_safety_attenuation_budget"
            && stage.status == StageStatus::Degraded
            && !stage.checks[0].passed
    }));
}

#[test]
fn parallel_fir_refinements_reserve_distinct_paths_and_exact_store_bytes() {
    use rayon::prelude::*;
    let dir = tempfile::tempdir().unwrap();
    let original = dir.path().join("original.wav");
    let mut taps = vec![0.0; 512];
    taps[128] = 2.0;
    math_audio_iir_fir::save_fir_to_wav(&taps, 48000, &original).unwrap();
    let store = crate::artifacts::MemoryArtifactStore::new();
    let paths: Vec<_> = (0..16)
        .into_par_iter()
        .map(|_| {
            let mut plugin = roomeq_engine::output::create_convolution_plugin("original.wav");
            plugin.parameters["latency_samples"] = serde_json::json!(128);
            scale_plugin(&mut plugin, 0.5, 48000.0, dir.path(), "L", &store).unwrap();
            let path = dir
                .path()
                .join(plugin.parameters["ir_file"].as_str().unwrap());
            assert_eq!(store.get(&path).unwrap(), std::fs::read(&path).unwrap());
            let channels =
                crate::ctc::read_wav_channels_f64(&path, 48000, "parallel refinement").unwrap();
            assert_eq!(channels[0].len(), 512);
            assert!((channels[0][128] - 1.5).abs() < 1e-6);
            path
        })
        .collect();
    assert_eq!(
        paths
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        paths.len()
    );
}

#[test]
fn refined_fir_registers_exact_replayed_bytes_in_memory_store() {
    let dir = tempfile::tempdir().unwrap();
    let original = dir.path().join("original.wav");
    let mut taps = vec![0.0; 512];
    taps[128] = 2.0;
    math_audio_iir_fir::save_fir_to_wav(&taps, 48000, &original).unwrap();
    let mut plugin = roomeq_engine::output::create_convolution_plugin("original.wav");
    plugin.parameters["latency_samples"] = serde_json::json!(128);
    let store = crate::artifacts::MemoryArtifactStore::new();
    scale_plugin(&mut plugin, 0.5, 48000.0, dir.path(), "L", &store).unwrap();
    let path = dir
        .path()
        .join(plugin.parameters["ir_file"].as_str().unwrap());
    assert_ne!(path, original);
    assert_eq!(store.get(&path).unwrap(), std::fs::read(&path).unwrap());
    let channels = crate::ctc::read_wav_channels_f64(&path, 48000, "refinement test").unwrap();
    assert_eq!(channels[0].len(), 512);
    assert!((channels[0][128] - 1.5).abs() < 1e-6);
    assert!(
        channels[0]
            .iter()
            .enumerate()
            .all(|(i, tap)| i == 128 || *tap == 0.0)
    );
}

#[test]
fn refinement_reference_preserves_fractional_delay_without_extra_latency() {
    let reference = refinement_delay_reference(128.5, 512, 48000.0).unwrap();
    assert_eq!(reference.len(), 512);
    for hz in [100.0, 1000.0, 10000.0, 20000.0] {
        let omega = 2.0 * std::f64::consts::PI * hz / 48000.0;
        let (re, im) = reference
            .iter()
            .enumerate()
            .fold((0.0, 0.0), |(re, im), (i, tap)| {
                (
                    re + tap * (omega * i as f64).cos(),
                    im - tap * (omega * i as f64).sin(),
                )
            });
        assert!((re - (omega * 128.5).cos()).hypot(im + (omega * 128.5).sin()) < 0.001);
    }
    assert!(refinement_delay_reference(0.5, 512, 48000.0).is_err());
    assert!(refinement_delay_reference(128.5, 150, 48000.0).is_err());
}

#[test]
#[ignore = "measured canonical optimization and complete final selection"]
fn canonical_mso_cumulative_finalization() {
    run_canonical_seeds(&[42, 59, 83, 115, 151]);
}

#[test]
#[ignore = "focused canonical seed 59 finalization diagnostic"]
fn canonical_mso_seed59_cumulative_finalization() {
    run_canonical_seeds(&[59]);
}

#[test]
#[ignore = "explicit single-seed final acceptance; set ROOMEQ_TEST_SEED"]
fn canonical_mso_selected_seed_cumulative_finalization() {
    let seed = std::env::var("ROOMEQ_TEST_SEED")
        .expect("set ROOMEQ_TEST_SEED")
        .parse()
        .expect("ROOMEQ_TEST_SEED must be an unsigned integer");
    run_canonical_seeds(&[seed]);
}

#[test]
fn rebuild_keeps_canonical_scorecard_and_scalar_metrics_in_sync() {
    let (mut result, config) = fixture();
    let dir = tempfile::tempdir().unwrap();
    let validation = HashMap::from([(
        "L".to_string(),
        vec![result.channel_results["L"].initial_curve.clone()],
    )]);

    rebuild(&mut result, &config, &validation, 48_000.0, dir.path())
        .expect("final rebuild should produce acceptance evidence");

    let report = result
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("rebuild should retain correction acceptance");
    let scorecard = report
        .acoustic_quality
        .as_ref()
        .expect("rebuild should attach the canonical scorecard");

    assert_eq!(
        report.metrics.pre_target_weighted_rms_db,
        scorecard.training.pre_weighted_rms_median_db
    );
    assert_eq!(
        report.metrics.post_target_weighted_rms_db,
        scorecard.training.post_weighted_rms_median_db
    );
    assert_eq!(
        report.metrics.improvement_db,
        scorecard.training.improvement_median_db
    );
}

#[test]
fn selection_reconciles_metrics_after_final_seat_replay() {
    let (mut result, config) = fixture();
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::MemoryArtifactStore::new();

    select(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
    )
    .expect("final seat replay should complete");

    let report = result
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("selection should retain correction acceptance");
    let scorecard = report
        .acoustic_quality
        .as_ref()
        .expect("selection should retain the quality scorecard");
    assert!(
        !scorecard.final_seats.is_empty(),
        "final seat replay evidence must be retained"
    );
    assert_eq!(
        report.metrics.pre_target_weighted_rms_db,
        scorecard.training.pre_weighted_rms_median_db
    );
    assert_eq!(
        report.metrics.post_target_weighted_rms_db,
        scorecard.training.post_weighted_rms_median_db
    );
    assert_eq!(
        report.metrics.improvement_db,
        scorecard.training.improvement_median_db
    );
}

#[test]
fn ctc_with_room_seat_captures_goes_through_final_seat_selection() {
    // A run that generated a CTC artifact and also captured room seats
    // has replayable seat evidence: selection must validate the delivered
    // RoomEQ graph instead of forcing insufficient evidence.
    let (mut result, config) = fixture();
    result.metadata.ctc = Some(roomeq_model::CtcReport {
        enabled: true,
        source: "synthetic-test".into(),
        artifact: "ctc-test.json".into(),
        speakers: vec!["L".into()],
        ears: vec!["left".into(), "right".into()],
        head_positions: 1,
        fir_taps: 64,
        latency_samples: 32,
        latency_ms: 32.0 / 48.0,
        max_filter_gain_db: 0.0,
        max_condition_number: 1.0,
        mean_reconstruction_error: 0.0,
        worst_position_error: 0.0,
        mean_crosstalk_residual_db: 0.0,
        max_electrical_sum_gain_db: 0.0,
        driver_headroom_limited: false,
        room_eq_correction_applied: true,
        room_eq_correction_channels: vec!["L".into()],
        delivered_response: None,
        binaural_diagnostics: None,
    });
    let captures = seat_replay::capture_training(&config).unwrap();
    assert!(!captures.is_empty());
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::MemoryArtifactStore::new();

    select(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
    )
    .expect("CTC with seat captures should complete final seat selection");

    let report = result
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("selection should retain correction acceptance");
    assert!(
        !report
            .violations
            .iter()
            .any(|violation| violation == "ctc_final_seat_evidence_insufficient"),
        "seat captures must not be discarded as CTC-only evidence: {:?}",
        report.violations
    );
    assert!(
        report
            .acoustic_quality
            .as_ref()
            .is_some_and(|scorecard| !scorecard.final_seats.is_empty()),
        "final seat replay evidence must be retained"
    );
}

#[test]
fn opt_in_zero_strength_capture_replays_exact_useful_output_inputs_without_changing_result() {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    #[derive(Default)]
    struct MemorySink(Mutex<BTreeMap<String, Vec<u8>>>);

    impl crate::FinalizationDiagnosticSink for MemorySink {
        fn write_event(&self, name: &str, json: &[u8]) -> std::io::Result<()> {
            let mut events = self.0.lock().expect("diagnostic event mutex");
            if events.contains_key(name) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("duplicate event {name}"),
                ));
            }
            events.insert(name.to_string(), json.to_vec());
            Ok(())
        }
    }

    // A useful-output trial is only reached when the intact candidate
    // fails the benefit check and selection continues through its
    // strength ladder. This deliberately harmful +6 dB peak makes the
    // zero-strength identity endpoint the first candidate that can pass.
    let (mut uninstrumented, config) = fixture();
    let correction = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        100.0,
        48_000.0,
        1.0,
        6.0,
    );
    uninstrumented.channels.get_mut("L").unwrap().plugins =
        vec![roomeq_engine::output::create_eq_plugin(
            std::slice::from_ref(&correction),
        )];
    uninstrumented.channel_results.get_mut("L").unwrap().biquads = vec![correction];
    let mut instrumented = uninstrumented.clone();
    let mut full_instrumented = uninstrumented.clone();
    let captures = seat_replay::capture_training(&config).unwrap();
    let held_out = HashMap::new();
    let plain_store = crate::artifacts::MemoryArtifactStore::new();
    let traced_store = crate::artifacts::MemoryArtifactStore::new();
    let plain_dir = tempfile::tempdir().unwrap();
    let traced_dir = tempfile::tempdir().unwrap();

    select(
        &mut uninstrumented,
        &captures,
        &held_out,
        &config,
        48_000.0,
        plain_dir.path(),
        &plain_store,
    )
    .unwrap();

    let sink = MemorySink::default();
    select_with_diagnostic_sink(
        &mut instrumented,
        &captures,
        &held_out,
        &config,
        48_000.0,
        traced_dir.path(),
        &traced_store,
        Some((
            crate::FinalizationDiagnosticTrial::ZeroStrengthOutput,
            &sink,
        )),
    )
    .unwrap();

    assert_eq!(
        diagnostic_result_value(&instrumented).unwrap(),
        diagnostic_result_value(&uninstrumented).unwrap(),
        "enabling capture must not alter the serialized graph/result projection"
    );

    let full_sink = MemorySink::default();
    let full_store = crate::artifacts::MemoryArtifactStore::new();
    let full_dir = tempfile::tempdir().unwrap();
    select_with_diagnostic_sink(
        &mut full_instrumented,
        &captures,
        &held_out,
        &config,
        48_000.0,
        full_dir.path(),
        &full_store,
        Some((
            crate::FinalizationDiagnosticTrial::FullStrengthOutput,
            &full_sink,
        )),
    )
    .unwrap();
    assert_eq!(
        diagnostic_result_value(&full_instrumented).unwrap(),
        diagnostic_result_value(&uninstrumented).unwrap()
    );
    let full_events = full_sink.0.lock().unwrap();
    let full_prepared: serde_json::Value =
        serde_json::from_slice(full_events.get("full-strength-output-prepared").unwrap()).unwrap();
    assert_eq!(
        full_prepared["trial_descriptor"]["correction_strength"],
        1.0
    );
    assert!(
        !full_events
            .keys()
            .any(|name| name.starts_with("zero-strength-output"))
    );

    let events = sink.0.lock().unwrap();
    for name in [
        "optimized-pre-finalization",
        "zero-strength-output-prepared",
        "zero-strength-output-required-attenuation",
        "zero-strength-output-post-safety-pre-alignment",
        "zero-strength-output-post-alignment",
        "zero-strength-output-useful-output-replay",
        "finalization-result",
    ] {
        assert!(events.contains_key(name), "missing diagnostic event {name}");
    }
    let replay: serde_json::Value = serde_json::from_slice(
        events
            .get("zero-strength-output-useful-output-replay")
            .unwrap(),
    )
    .unwrap();
    let post_alignment: serde_json::Value =
        serde_json::from_slice(events.get("zero-strength-output-post-alignment").unwrap()).unwrap();
    assert_eq!(
        replay["trial_descriptor"],
        post_alignment["trial_descriptor"]
    );
    assert_eq!(
        replay["replayed_serialized_dsp_graph_projection_sha256"],
        post_alignment["serialized_dsp_graph_projection_sha256"]
    );
    assert_eq!(
        replay["replayed_playback_graph_sha256"],
        post_alignment["playback_graph_sha256"]
    );
    let final_result: serde_json::Value =
        serde_json::from_slice(events.get("finalization-result").unwrap()).unwrap();
    assert_eq!(
        final_result["attempted_target_trial_descriptor"],
        post_alignment["trial_descriptor"]
    );
    assert_eq!(
        final_result["attempted_target_post_alignment_serialized_dsp_graph_projection_sha256"],
        post_alignment["serialized_dsp_graph_projection_sha256"]
    );
    assert_eq!(
        final_result["attempted_target_post_alignment_playback_graph_sha256"],
        post_alignment["playback_graph_sha256"]
    );
    assert_eq!(
        final_result["attempted_target_graph_equals_final_playback_graph"],
        final_result["playback_graph_sha256"] == post_alignment["playback_graph_sha256"]
    );
    #[derive(serde::Deserialize)]
    struct MeasurementContributor {
        physical_output: String,
        measured_curve: Curve,
    }
    #[derive(serde::Deserialize)]
    struct ReplayInputs {
        baseline_kind: String,
        replayed_serialized_dsp_graph_projection_sha256: Option<String>,
        replayed_playback_graph_sha256: Option<String>,
        baseline_measurement_contributors: Vec<MeasurementContributor>,
        delivered_measurement_contributors: Vec<MeasurementContributor>,
        baseline_curve: Curve,
        delivered_curve: Curve,
        target_curve: Option<Curve>,
        min_freq_hz: f64,
        max_freq_hz: f64,
        schroeder_hz: Option<f64>,
        normalize_level: bool,
        permitted_gain_db: f64,
        scorecard: serde_json::Value,
    }
    let records: Vec<ReplayInputs> =
        serde_json::from_value(replay["replay_records"].clone()).unwrap();
    let record = records
        .first()
        .expect("captured useful-output replay must identify its scored curves");
    assert!(!record.baseline_measurement_contributors.is_empty());
    assert!(!record.delivered_measurement_contributors.is_empty());
    for contributor in record
        .baseline_measurement_contributors
        .iter()
        .chain(&record.delivered_measurement_contributors)
    {
        assert!(!contributor.physical_output.is_empty());
        contributor
            .measured_curve
            .validate("captured physical measurement contributor")
            .unwrap();
    }
    assert_eq!(
        record.baseline_kind,
        "pre_finalization_optimized_graph_without_eq_correction"
    );
    assert_eq!(
        record
            .replayed_serialized_dsp_graph_projection_sha256
            .as_deref(),
        replay["replayed_serialized_dsp_graph_projection_sha256"].as_str()
    );
    assert_eq!(
        record.replayed_playback_graph_sha256.as_deref(),
        replay["replayed_playback_graph_sha256"].as_str()
    );
    assert!(record.normalize_level);

    // The temporal evidence is a scoring input (the bulk-delay unwrap
    // prior); exact reproduction requires the captured input, not a
    // default.
    let temporal: roomeq_model::TemporalQualityEvidence =
        serde_json::from_value(record.scorecard["temporal"].clone()).unwrap();
    let recomputed = roomeq_engine::quality::evaluate_acoustic_quality_with_permitted_gain(
        std::slice::from_ref(&record.baseline_curve),
        std::slice::from_ref(&record.delivered_curve),
        &[],
        &[],
        record.target_curve.as_ref(),
        roomeq_engine::quality::QualityEvaluationConfig {
            min_freq_hz: record.min_freq_hz,
            max_freq_hz: record.max_freq_hz,
            schroeder_hz: record.schroeder_hz,
            normalize_level: record.normalize_level,
        },
        temporal,
        record.permitted_gain_db,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(recomputed).unwrap(),
        record.scorecard.clone(),
        "the captured baseline/delivered curves and settings must reproduce the score"
    );
}

#[test]
fn diagnostic_capture_refuses_when_selection_stops_before_target_trial() {
    use std::sync::Mutex;

    #[derive(Default)]
    struct Names(Mutex<Vec<String>>);

    impl crate::FinalizationDiagnosticSink for Names {
        fn write_event(&self, name: &str, _json: &[u8]) -> std::io::Result<()> {
            self.0.lock().unwrap().push(name.to_string());
            Ok(())
        }
    }

    // The plain identity fixture accepts its intact first candidate and
    // exits before zero strength. Keep this as a fail-closed guard rather
    // than making diagnostic mode extend production selection.
    let (mut result, config) = fixture();
    let before = diagnostic_result_value(&result).unwrap();
    let captures = seat_replay::capture_training(&config).unwrap();
    let sink = Names::default();
    let store = crate::artifacts::MemoryArtifactStore::new();
    let dir = tempfile::tempdir().unwrap();
    let error = select_with_diagnostic_sink(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
        Some((
            crate::FinalizationDiagnosticTrial::ZeroStrengthOutput,
            &sink,
        )),
    )
    .expect_err("capture must reject an unvisited diagnostic target");

    assert!(
        error
            .to_string()
            .contains("diagnostic target was not fully captured")
    );
    assert!(error.to_string().contains("prepared candidate"));
    assert_eq!(
        *sink.0.lock().unwrap(),
        vec!["optimized-pre-finalization", "configured-reference"],
        "the guard should retain only the real events that ran"
    );
    assert_eq!(diagnostic_result_value(&result).unwrap(), before);
}

#[test]
fn playback_hash_ignores_evidence_metadata_but_tracks_executable_graph() {
    let (result, _) = fixture();
    let original = diagnostic_graph_hashes(&result).unwrap();

    let mut evidence_only_change = result.clone();
    evidence_only_change
        .metadata
        .stage_outcomes
        .push(StageOutcome {
            stage: "diagnostic_hash_scope_test".into(),
            status: StageStatus::Applied,
            checks: Vec::new(),
            advisories: vec!["evidence-only metadata change".into()],
        });
    let evidence_hashes = diagnostic_graph_hashes(&evidence_only_change).unwrap();
    assert_ne!(
        original.serialized_projection_sha256,
        evidence_hashes.serialized_projection_sha256
    );
    assert_eq!(
        original.playback_projection_sha256,
        evidence_hashes.playback_projection_sha256
    );

    let mut executable_change = result;
    let channel = executable_change.channels.get_mut("L").unwrap();
    channel.plugins.push(PluginConfigWrapper {
        plugin_type: "gain".into(),
        parameters: serde_json::json!({"gain_db": 0.0}),
    });
    let executable_hashes = diagnostic_graph_hashes(&executable_change).unwrap();
    assert_ne!(
        original.playback_projection_sha256,
        executable_hashes.playback_projection_sha256
    );
}

#[test]
fn diagnostic_sink_failure_rolls_back_finalization_result() {
    struct FailedSink;

    impl crate::FinalizationDiagnosticSink for FailedSink {
        fn write_event(&self, _name: &str, _json: &[u8]) -> std::io::Result<()> {
            Err(std::io::Error::other("injected diagnostic failure"))
        }
    }

    let (mut result, config) = fixture();
    let before = diagnostic_result_value(&result).unwrap();
    let captures = seat_replay::capture_training(&config).unwrap();
    let store = crate::artifacts::MemoryArtifactStore::new();
    let dir = tempfile::tempdir().unwrap();
    let error = select_with_diagnostic_sink(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
        Some((
            crate::FinalizationDiagnosticTrial::ZeroStrengthOutput,
            &FailedSink,
        )),
    )
    .expect_err("an enabled diagnostic write failure must fail closed");

    assert!(error.to_string().contains("diagnostic capture failed"));
    assert_eq!(diagnostic_result_value(&result).unwrap(), before);
}

#[test]
fn correction_strength_keeps_retained_biquads_equal_to_emitted_filters() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    for fs in [44_100.0, 48_000.0, 96_000.0] {
        for is_sub in [false, true] {
            for strength in [0.0, 0.25, 0.5, 1.0] {
                let (mut result, _) = fixture();
                let filter = Biquad::new(BiquadFilterType::Peak, 60.0, fs, 3.0, -0.1);
                result.channels.get_mut("L").unwrap().plugins =
                    vec![roomeq_engine::output::create_eq_plugin(
                        std::slice::from_ref(&filter),
                    )];
                result.channel_results.get_mut("L").unwrap().biquads = vec![filter];
                let subs = if is_sub {
                    [String::from("L")].into()
                } else {
                    Default::default()
                };
                let strengths = if is_sub {
                    (1.0, strength)
                } else {
                    (strength, 1.0)
                };
                let dir = tempfile::tempdir().unwrap();
                let store = crate::artifacts::MemoryArtifactStore::new();
                scale_correction(
                    &mut result,
                    strengths,
                    &subs,
                    fs,
                    dir.path(),
                    &ProcessingMode::LowLatency,
                    &store,
                )
                .unwrap();
                if strength < 0.5 {
                    assert!(result.channel_results["L"].biquads.is_empty());
                    assert!(
                        result.channels["L"].plugins[0].parameters["filters"]
                            .as_array()
                            .unwrap()
                            .is_empty()
                    );
                    continue;
                }
                let retained = &result.channel_results["L"].biquads[0];
                assert_eq!(
                    roomeq_engine::output::biquad_to_json(retained),
                    result.channels["L"].plugins[0].parameters["filters"][0],
                );
                let expected = Biquad::new(BiquadFilterType::Peak, 60.0, fs, 3.0, -0.1 * strength);
                for frequency in [30.0, 60.0, 120.0] {
                    assert_eq!(
                        retained.complex_response(frequency),
                        expected.complex_response(frequency)
                    );
                }
            }
        }
    }
}

#[test]
fn correction_strength_prunes_gain_filters_but_preserves_structural_filters() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    let filters: Vec<_> = [
        BiquadFilterType::Peak,
        BiquadFilterType::Lowshelf,
        BiquadFilterType::Highshelf,
        BiquadFilterType::PeakMatched,
        BiquadFilterType::LowshelfOrf,
        BiquadFilterType::HighshelfOrf,
        BiquadFilterType::Lowpass,
        BiquadFilterType::Highpass,
        BiquadFilterType::AllPass,
        BiquadFilterType::Notch,
    ]
    .into_iter()
    .map(|kind| Biquad::new(kind, 100.0, 48_000.0, 1.0, -0.1))
    .collect();
    let (mut result, _) = fixture();
    result.channels.get_mut("L").unwrap().plugins =
        vec![roomeq_engine::output::create_eq_plugin(&filters)];
    result.channel_results.get_mut("L").unwrap().biquads = filters;
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::MemoryArtifactStore::new();
    scale_correction(
        &mut result,
        (0.25, 0.25),
        &Default::default(),
        48_000.0,
        dir.path(),
        &ProcessingMode::LowLatency,
        &store,
    )
    .unwrap();
    let retained = &result.channel_results["L"].biquads;
    assert_eq!(retained.len(), 4);
    let serialized: Vec<_> = retained
        .iter()
        .map(roomeq_engine::output::biquad_to_json)
        .collect();
    assert_eq!(
        serde_json::json!(serialized),
        result.channels["L"].plugins[0].parameters["filters"]
    );
    assert_eq!(retained[0].filter_type, BiquadFilterType::Lowpass);
    assert_eq!(retained[1].filter_type, BiquadFilterType::Highpass);
    assert_eq!(retained[2].filter_type, BiquadFilterType::AllPass);
    assert_eq!(retained[3].filter_type, BiquadFilterType::Notch);
}

#[test]
fn correction_strength_scales_kautz_playback_weights_not_db_placeholder() {
    use num_complex::Complex64;
    use roomeq_engine::dsp_realization::{NoConvolutionIr, RealizedDsp};
    for fs in [44_100.0, 48_000.0, 96_000.0] {
        for sub in [false, true] {
            for strength in [0.0, 0.5, 1.0] {
                let (mut result, _) = fixture();
                let filter = serde_json::json!({
                    "topology": "kautz_filter", "filter_type": "peak",
                    "freq": 75.0, "q": 8.0, "db_gain": 0.0,
                    "kautz_sections": [
                        {"pole_freq": 75.0, "q": 8.0, "gain": -0.025},
                        {"pole_freq": 135.0, "q": 10.0, "gain": 0.018}
                    ]
                });
                result.channels.get_mut("L").unwrap().plugins = vec![
                    roomeq_engine::output::create_labeled_eq_plugin_from_filter_configs(
                        vec![filter],
                        "kautz_modal",
                    ),
                ];
                let original = result.channels["L"].clone();
                let mut original_ir = NoConvolutionIr;
                let mut before = RealizedDsp::new(&original, fs, &mut original_ir).unwrap();
                let dir = tempfile::tempdir().unwrap();
                let store = crate::artifacts::MemoryArtifactStore::new();
                scale_correction(
                    &mut result,
                    if sub {
                        (1.0, strength)
                    } else {
                        (strength, 1.0)
                    },
                    &if sub {
                        [String::from("L")].into()
                    } else {
                        Default::default()
                    },
                    fs,
                    dir.path(),
                    &ProcessingMode::KautzModal,
                    &store,
                )
                .unwrap();
                let mut selected_ir = NoConvolutionIr;
                let mut selected =
                    RealizedDsp::new(&result.channels["L"], fs, &mut selected_ir).unwrap();
                for frequency in [0.0, 25.0, 75.0, 100.0, 135.0, 200.0, 1000.0, fs / 2.0] {
                    let unity = Complex64::new(1.0, 0.0);
                    let expected =
                        unity + strength * (before.response_at(frequency).unwrap() - unity);
                    let actual = selected.response_at(frequency).unwrap();
                    assert!(
                        (actual - expected).norm() < 1e-10,
                        "{fs} Hz, sub={sub}, strength={strength}, f={frequency}: {actual:?} != {expected:?}"
                    );
                }
                let sections =
                    &result.channels["L"].plugins[0].parameters["filters"][0]["kautz_sections"];
                assert_eq!(sections[0]["pole_freq"], 75.0);
                assert_eq!(sections[0]["q"], 8.0);
                assert_eq!(sections[1]["pole_freq"], 135.0);
                assert_eq!(sections[1]["q"], 10.0);
            }
        }
    }
}

fn run_canonical_seeds(seeds: &[u64]) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (mut config, _) = crate::load_merged_config_strict(
        &root.join("data_tests/roomeq/generate/fem/small_stereo_2_2_mso/config.json"),
        Some(&root.join(
            "data_tests/roomeq/generate/optimiser-config/small_stereo_2_2_mso/optimiser-iir.json",
        )),
    )
    .unwrap();
    config.optimizer.algorithm = "autoeq:cmaes".into();
    config.optimizer.population = 20;
    config.optimizer.asymmetric_loss = false;
    config.optimizer.refine = true;
    config.optimizer.num_filters = 9;
    config.optimizer.max_db = config.optimizer.max_db.min(12.0);
    config.optimizer.max_iter = 600_000;
    config.optimizer.parallel_threads = Some(1);
    let mut failures = Vec::new();
    for &seed in seeds {
        config.optimizer.seed = Some(seed);
        let dir = tempfile::tempdir().unwrap();
        let result = match crate::pipeline::optimize_room(&config, 48000.0, None, Some(dir.path()))
        {
            Ok(result) => result,
            Err(error) => {
                let evidence = root.join(format!(
                    "target/qa/canonical-mso-finalization-seed-{seed}-rejected.json"
                ));
                std::fs::create_dir_all(evidence.parent().unwrap()).unwrap();
                std::fs::write(
                    &evidence,
                    serde_json::to_vec_pretty(&serde_json::json!({
                        "status": "optimization_failed", "seed": seed,
                        "error": error.to_string(),
                        "sample_rate_hz": 48000.0,
                        "config": config,
                    }))
                    .unwrap(),
                )
                .unwrap();
                eprintln!("canonical seed {seed}: rejected: {error}");
                failures.push(format!("seed {seed}: {error}"));
                continue;
            }
        };
        // Preserve the delivered graph even if a later assertion fails.
        // This status is deliberately not a test-pass claim.
        let evidence = root.join(format!(
            "target/qa/canonical-mso-finalization-seed-{seed}.json"
        ));
        std::fs::create_dir_all(evidence.parent().unwrap()).unwrap();
        std::fs::write(
            &evidence,
            serde_json::to_vec_pretty(&serde_json::json!({
                "status": "workflow_returned_output", "seed": seed,
                "after_final_seat_validation": result.to_dsp_chain_output(),
                "sample_rate_hz": 48000.0,
                "config": config,
            }))
            .unwrap(),
        )
        .unwrap();
        let acceptance = result.metadata.correction_acceptance.as_ref().unwrap();
        if !acceptance.accepted {
            let evidence = root.join(format!(
                "target/qa/canonical-mso-finalization-seed-{seed}-rejected.json"
            ));
            std::fs::create_dir_all(evidence.parent().unwrap()).unwrap();
            std::fs::write(
                &evidence,
                serde_json::to_vec_pretty(&serde_json::json!({
                    "status": "final_acceptance_rejected", "seed": seed,
                    "after_final_seat_validation": result.to_dsp_chain_output(),
                }))
                .unwrap(),
            )
            .unwrap();
            let failure = format!(
                "seed {seed}: final acceptance rejected: {:?}; evidence={}",
                acceptance.violations,
                evidence.display()
            );
            eprintln!("{failure}");
            failures.push(failure);
            continue;
        }
        assert!(
            acceptance
                .acoustic_quality
                .as_ref()
                .unwrap()
                .training
                .improvement_median_db
                > 0.0
        );
        // This fixture declares stereo programme inputs, not native LFE.
        // Its two physical subs are destinations of L/R redirected bass.
        // Check identities (including duplicates), not just a row count.
        let graph = result
            .metadata
            .bass_management
            .as_ref()
            .and_then(|bass| bass.routing_graph.as_ref())
            .unwrap();
        let mut inputs = graph.input_channels.clone();
        inputs.sort();
        assert_eq!(inputs, ["L", "R"]);
        let seats = &acceptance.acoustic_quality.as_ref().unwrap().final_seats;
        let mut coverage: Vec<_> = seats
            .iter()
            .map(|seat| {
                (
                    seat.partition.as_str(),
                    seat.logical_input.as_str(),
                    seat.seat_index,
                )
            })
            .collect();
        coverage.sort();
        let expected: Vec<_> = ["L", "R"]
            .into_iter()
            .flat_map(|input| (0..5).map(move |seat| ("training", input, seat)))
            .collect();
        assert_eq!(coverage, expected);
        let electrical = crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap();
        assert!(
            electrical
                .iter()
                .all(|output| output.peak_amplitude <= 1.0 + 1e-7)
        );
        let evidence = root.join(format!(
            "target/qa/canonical-mso-finalization-seed-{seed}.json"
        ));
        std::fs::create_dir_all(evidence.parent().unwrap()).unwrap();
        std::fs::write(
            &evidence,
            serde_json::to_vec_pretty(&serde_json::json!({
                "status": "final_seat_checks_passed", "seed": seed,
                "after_final_seat_validation": result.to_dsp_chain_output(),
                "electrical_outputs": electrical,
            }))
            .unwrap(),
        )
        .unwrap();
        eprintln!(
            "canonical seed {seed}: accepted; evidence={}",
            evidence.display()
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn fixture() -> (RoomOptimizationResult, RoomConfig) {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let mut curve = result.channel_results["L"].initial_curve.clone();
    curve.freq = ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 256);
    curve.spl = ndarray::Array1::from_elem(256, 80.0);
    curve.phase = Some(ndarray::Array1::zeros(256));
    let channel = result.channel_results.get_mut("L").unwrap();
    channel.initial_curve = curve.clone();
    channel.final_curve = curve.clone();
    let chain = result.channels.get_mut("L").unwrap();
    chain.initial_curve = Some((&curve).into());
    chain.final_curve = Some((&curve).into());
    chain.target_curve = Some((&curve).into());
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 20000.0;
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(MeasurementSource::InMemory(curve)),
    );
    (result, config)
}

#[test]
fn pending_native_acceptance_requires_measured_channels() {
    let (mut result, config) = fixture();
    result.channel_results.clear();
    result.metadata.correction_acceptance = None;
    let before = configured_acceptance_graph(&result);
    let dir = tempfile::tempdir().unwrap();
    let error = initialize_pending_native_acceptance(&mut result, &config, 48_000.0, dir.path())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("initial native acceptance evidence unavailable")
    );
    assert!(result.metadata.correction_acceptance.is_none());
    assert_eq!(configured_acceptance_graph(&result), before);
}

#[test]
fn physical_drive_spectral_candidate_replays_samples_and_respects_cut_budget() {
    let (mut result, mut config) = fixture();
    result.channels.get_mut("L").unwrap().plugins.clear();
    config.optimizer.processing_mode = ProcessingMode::LowLatency;
    config.optimizer.finalization.default_input_peak = 0.1;
    config.optimizer.finalization.physical_drive = Some(serde_json::from_value(serde_json::json!({
            "outputs": {"[\"channel\",\"L\"]": [{
                "quantity":"current_rms", "calibration_id":"synthetic", "reference_conditions_id":"load",
                "limit_conditions_id":"load", "sine_duration_seconds":1.0,
                "reference_output_peak":0.1, "linear_valid_output_peak":1.0,
                "frequencies_hz":[80.0,100.0], "demand_at_reference":[1.0,1.0], "limits":[0.9,0.9]
            }]}
        })).unwrap());
    let original = result.clone();
    let dir = tempfile::tempdir().unwrap();
    assert!(verify_declared_physical_drive(&mut result, &config, 48_000.0, dir.path()).is_err());
    for mode in [
        ProcessingMode::LowLatency,
        ProcessingMode::Hybrid,
        ProcessingMode::MixedPhase,
    ] {
        config.optimizer.processing_mode = mode;
        result = original.clone();
        install_spectral_attenuation(&mut result, &config, 48_000.0, dir.path()).unwrap();
        verify_declared_physical_drive(&mut result, &config, 48_000.0, dir.path()).unwrap();
    }
    assert!(
        result.channels["L"]
            .plugins
            .iter()
            .any(|plugin| { plugin.parameters["label"] == "final_electrical_headroom_spectral" })
    );
    config.optimizer.finalization.max_attenuation_db = 0.1;
    let mut refused = original.clone();
    let initial_checks: Vec<_> = refused
        .metadata
        .stage_outcomes
        .iter()
        .flat_map(|stage| &stage.checks)
        .cloned()
        .collect();
    let error =
        install_spectral_attenuation(&mut refused, &config, 48_000.0, dir.path()).unwrap_err();
    assert!(
        error.to_string().contains("exceeds attenuation budget"),
        "{error}"
    );
    let check = &refused.metadata.stage_outcomes.last().unwrap().checks[0];
    assert_eq!(check.id, "spectral_headroom_attenuation_budget");
    assert!(!check.passed);
    assert_eq!(check.limit, Some(0.1));
    let observed = check.observed.unwrap();
    assert!(observed > 0.1);
    let diagnostic: serde_json::Value =
        serde_json::from_str(check.diagnostic.as_ref().unwrap()).unwrap();
    assert!(
        (diagnostic["signed_violation_margin"].as_f64().unwrap() - (observed - 0.1)).abs() < 1e-12
    );
    assert!(
        diagnostic["peak_frequency_hz"]
            .as_f64()
            .unwrap()
            .is_finite()
    );
    assert!(error.to_string().contains("observed_cut_db="));
    assert!(error.to_string().contains("signed_violation_margin_db="));
    let mut captured = Vec::new();
    retain_failed_candidate_checks(&mut captured, &refused, &initial_checks);
    assert!(
        captured.contains(check),
        "early refusal lost the physical cut margin"
    );
    let once = captured.clone();
    retain_failed_candidate_checks(&mut captured, &refused, &initial_checks);
    assert_eq!(
        captured, once,
        "the same gate receipt must not be duplicated"
    );
}

#[test]
fn rejected_trial_keeps_new_failed_seats_separate_from_earlier_trials() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let loss = |seat: usize, observed: f64| StageCheck {
        id: format!("correlated_bass:training:seat_{seat}:L+R"),
        kind: StageCheckKind::Quality,
        passed: observed <= 3.0,
        observed: Some(observed),
        limit: Some(3.0),
        diagnostic: Some("worst_hz=20.000000".into()),
    };
    let earlier = loss(0, 4.5);
    let new_failure = loss(1, 3.75);
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_correlated_bass_acceptance".into(),
        status: StageStatus::Failed,
        checks: vec![earlier.clone()],
        advisories: Vec::new(),
    });
    let initial: Vec<_> = failed_stage_checks(&result).cloned().collect();
    result.metadata.stage_outcomes.last_mut().unwrap().checks =
        vec![earlier, new_failure.clone(), loss(2, 2.0)];

    let mut captured = Vec::new();
    retain_failed_candidate_checks(&mut captured, &result, &initial);
    assert_eq!(
        captured
            .iter()
            .filter(|c| c.id.starts_with("correlated_bass:"))
            .collect::<Vec<_>>(),
        [&new_failure]
    );
}

#[test]
fn tiny_realized_improvement_returns_unchanged_baseline() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    let (mut source, mut config) = fixture();
    let target = source.channel_results["L"].initial_curve.clone();
    let peak = Biquad::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 1.0, 0.08);
    let cut = Biquad::new(BiquadFilterType::Peak, 1000.0, 48_000.0, 1.0, -0.08);
    let response =
        autoeq_core::response::compute_peq_complex_response(&[peak], &target.freq, 48_000.0);
    let measured = autoeq_core::response::apply_complex_response(&target, &response);
    let channel = source.channel_results.get_mut("L").unwrap();
    channel.initial_curve = measured.clone();
    channel.final_curve = target.clone();
    channel.biquads = vec![cut];
    let chain = source.channels.get_mut("L").unwrap();
    chain.initial_curve = Some((&measured).into());
    chain.final_curve = Some((&target).into());
    chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&channel.biquads)];
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
    );
    let captures = seat_replay::capture_training(&config).unwrap();
    for floor in [0.25, 0.0] {
        let mut result = source.clone();
        config.optimizer.finalization.min_primary_improvement_db = floor;
        let dir = tempfile::tempdir().unwrap();
        select(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &crate::artifacts::MemoryArtifactStore::new(),
        )
        .unwrap();
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        if floor == 0.0 {
            assert_eq!(
                report.outcome,
                roomeq_model::RoomEqOutcome::Accepted,
                "{report:?}"
            );
            assert!(report.metrics.improvement_db > 0.0 && report.metrics.improvement_db < 0.04);
        } else {
            assert_eq!(
                report.outcome,
                roomeq_model::RoomEqOutcome::Unchanged,
                "{report:?}"
            );
            assert!(
                result.channels["L"]
                    .plugins
                    .iter()
                    .all(|plugin| { !matches!(plugin.plugin_type.as_str(), "eq" | "convolution") }),
                "{:?}",
                result.channels["L"].plugins
            );
            assert!(result.channel_results["L"].biquads.is_empty());
            assert_eq!(report.metrics.improvement_db, 0.0);
            let margins: Vec<_> = result
                .metadata
                .stage_outcomes
                .iter()
                .flat_map(|stage| &stage.checks)
                .filter(|check| !check.passed)
                .filter_map(|check| check.diagnostic.as_ref())
                .filter_map(|text| serde_json::from_str::<serde_json::Value>(text).ok())
                .flat_map(|details| {
                    details["gate_checks"]
                        .as_array()
                        .cloned()
                        .unwrap_or_default()
                })
                .filter(|gate| gate["id"] == "primary_improvement_below_floor")
                .collect();
            assert!(
                !margins.is_empty(),
                "rejected corrections must retain numeric margins"
            );
            for margin in margins {
                let observed = margin["observed"].as_f64().unwrap();
                let limit = margin["limit"].as_f64().unwrap();
                assert_eq!(limit, floor);
                assert!(observed < limit);
                let details: serde_json::Value =
                    serde_json::from_str(margin["diagnostic"].as_str().unwrap()).unwrap();
                assert!(
                    (details["signed_violation_margin"].as_f64().unwrap() - (limit - observed))
                        .abs()
                        < 1e-12
                );
            }
        }
    }
}

#[test]
fn successful_final_replay_supersedes_historical_stage_reversion() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    let (mut result, mut config) = fixture();
    let target = result.channel_results["L"].initial_curve.clone();
    let peak = Biquad::new(BiquadFilterType::Peak, 3000.0, 48_000.0, 1.0, 6.0);
    let cut = Biquad::new(BiquadFilterType::Peak, 3000.0, 48_000.0, 1.0, -6.0);
    let response =
        autoeq_core::response::compute_peq_complex_response(&[peak], &target.freq, 48_000.0);
    let measured = autoeq_core::response::apply_complex_response(&target, &response);
    let channel = result.channel_results.get_mut("L").unwrap();
    channel.initial_curve = measured.clone();
    channel.final_curve = target.clone();
    channel.pre_score = roomeq_engine::topology::compute_flat_loss(&measured, 20.0, 20000.0);
    channel.post_score = 0.0;
    channel.biquads = vec![cut];
    let chain = result.channels.get_mut("L").unwrap();
    chain.initial_curve = Some((&measured).into());
    chain.final_curve = Some((&target).into());
    chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&channel.biquads)];
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
    );
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_correction_safety_previous_candidate".into(),
        status: StageStatus::Degraded,
        advisories: vec!["earlier correction was reverted".into()],
        checks: Vec::new(),
    });
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    select(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &crate::artifacts::MemoryArtifactStore::new(),
    )
    .unwrap();
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(report.accepted, "{report:?}");
    assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Accepted);
    assert!(report.metrics.improvement_db > 0.0);
    assert!(report.violations.is_empty());
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .any(
                |stage| stage.stage == "final_correction_safety_previous_candidate"
                    && stage.status == StageStatus::Degraded
            )
    );
}

pub(super) fn implicit_lfe_fixture() -> (RoomOptimizationResult, RoomConfig) {
    let (mut result, mut config) = fixture();
    result.channels.get_mut("L").unwrap().plugins.clear();
    let mut sub = result.channels["L"].clone();
    sub.channel = "Sub1".into();
    result.channels.insert("Sub1".into(), sub);
    config
        .speakers
        .insert("sub".into(), config.speakers["L"].clone());
    config.system = Some(roomeq_model::SystemConfig {
        model: roomeq_model::SystemModel::HomeCinema,
        speakers: HashMap::from([("L".into(), "L".into())]),
        subwoofers: Some(roomeq_model::SubwooferSystemConfig {
            config: roomeq_model::SubwooferStrategy::Single,
            routing: Default::default(),
            outputs: vec![roomeq_model::SubwooferOutput {
                id: "Sub1".into(),
                speaker: "sub".into(),
            }],
            crossover: Some("bass".to_string().into()),
        }),
        bass_management: Some(roomeq_model::BassManagementConfig::default()),
        ..Default::default()
    });
    config.crossovers = Some(HashMap::from([(
        "bass".into(),
        roomeq_model::CrossoverConfig {
            crossover_type: "LR24".into(),
            frequency: Some(80.0),
            frequencies: None,
            frequency_range: None,
        },
    )]));
    result.metadata.bass_management =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false);
    assert!(result.metadata.bass_management.is_some());
    assert!(!result.channels.contains_key("LFE"));
    (result, config)
}

#[test]
fn refused_alignment_restores_graph_and_retains_measured_crossover() {
    let (mut result, mut config) = implicit_lfe_fixture();
    config
        .system
        .as_mut()
        .unwrap()
        .speakers
        .insert("R".into(), "R".into());
    config
        .speakers
        .insert("R".into(), config.speakers["L"].clone());
    let mut right = result.channels["L"].clone();
    right.channel = "R".into();
    result.channels.insert("R".into(), right);
    let mut right_result = result.channel_results["L"].clone();
    right_result.name = "R".into();
    right_result.initial_curve.spl -= 2.0;
    right_result.final_curve = right_result.initial_curve.clone();
    result.channel_results.insert("R".into(), right_result);
    result.metadata.bass_management =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false);
    for role in ["L", "R"] {
        result.deployed_source_curves.insert(
            role.into(),
            result.channel_results[role].initial_curve.clone(),
        );
    }
    // The louder left input requires alignment. At the crossover its sub
    // contribution is nearly opposite in phase to its main output.
    let sub = result
        .channels
        .get_mut("Sub1")
        .unwrap()
        .initial_curve
        .as_mut()
        .unwrap();
    sub.spl.fill(86.0);
    sub.phase.as_mut().unwrap().fill(170.0);
    let before = serde_json::to_value(result.to_dsp_chain_output()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let mut splices = Vec::new();
    let error = apply_final_channel_level_alignment_with_evidence(
        &mut result,
        &config,
        48_000.0,
        dir.path(),
        &mut splices,
    )
    .unwrap_err();
    assert!(error.to_string().contains("crossover underfill"), "{error}");
    assert_eq!(
        serde_json::to_value(result.to_dsp_chain_output()).unwrap(),
        before
    );
    let mut checks = Vec::new();
    record_rejected_crossover_checks(&mut checks, &splices);
    let [check] = checks.as_slice() else {
        panic!("expected one rejected splice: {checks:?}")
    };
    assert_eq!(check.id, "routed_crossover:L");
    assert!(!check.passed);
    assert_eq!(check.limit, Some(3.05));
    let observed = check.observed.unwrap();
    assert!(observed.is_finite() && observed > 3.05);
    let diagnostic: serde_json::Value =
        serde_json::from_str(check.diagnostic.as_ref().unwrap()).unwrap();
    assert_eq!(diagnostic["cancellation"]["final_db"], observed);
    assert!(
        (40.0..=160.0).contains(
            &diagnostic["cancellation"]["final_worst_frequency_hz"]
                .as_f64()
                .unwrap()
        )
    );
    assert!(
        (diagnostic["signed_violation_margin"].as_f64().unwrap() - (observed - 3.05)).abs() < 1e-10
    );
}

#[test]
fn terminal_alignment_replays_serialized_graph_instead_of_trusting_cached_success() {
    let (mut result, mut config) = implicit_lfe_fixture();
    config.optimizer.max_freq = 200.0;
    config
        .system
        .as_mut()
        .unwrap()
        .speakers
        .insert("R".into(), "R".into());
    config
        .speakers
        .insert("R".into(), config.speakers["L"].clone());
    let mut right = result.channels["L"].clone();
    right.channel = "R".into();
    result.channels.insert("R".into(), right);
    let mut right_result = result.channel_results["L"].clone();
    right_result.name = "R".into();
    result.channel_results.insert("R".into(), right_result);
    let graph = result
        .metadata
        .bass_management
        .as_mut()
        .unwrap()
        .routing_graph
        .as_mut()
        .unwrap();
    let right_input = graph.input_channels.len();
    let right_output = graph.output_channels.len();
    let routes: Vec<_> = graph
        .routes
        .iter()
        .filter(|route| route.source_channel == "L")
        .cloned()
        .collect();
    graph.input_channels.push("R".into());
    graph.output_channels.push("R".into());
    for mut route in routes {
        route.source_channel = "R".into();
        route.source_index = right_input;
        route.pre_chain_channel = Some("R".into());
        if route.destination == "L" {
            route.destination = "R".into();
            route.destination_index = right_output;
            route.post_chain_channel = Some("R".into());
        }
        graph.routes.push(route);
    }
    let dir = tempfile::tempdir().unwrap();
    verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();

    let mut exported = result.to_dsp_chain_output();
    let mut gain = roomeq_engine::output::create_gain_plugin(-10.0);
    gain.parameters["room_eq_stage"] = serde_json::json!("pre_route");
    exported.channels.get_mut("R").unwrap().plugins.push(gain);
    let exported: roomeq_model::DspGraph =
        serde_json::from_value(serde_json::to_value(exported).unwrap()).unwrap();
    result.channels = exported.channels;
    // Cached responses and the successful stage still describe matched
    // speakers. Only replay of the serialized controls exposes the fault.
    let error = verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path())
        .expect_err("a stale success must not authorize a changed graph");
    assert!(error.to_string().contains("10.000 dB"), "{error}");

    // An already rejected structural fallback remains inspectable with a
    // failed delivered check, rather than acquiring a false accepted stage.
    result.metadata.correction_acceptance = Some(roomeq_model::CorrectionAcceptanceReport {
        policy: roomeq_model::CorrectionAcceptancePolicy::RuntimeSafety,
        runtime_policy: None,
        decision: roomeq_model::CorrectionDecision::IdentityFallback,
        accepted: false,
        outcome: roomeq_model::RoomEqOutcome::Unchanged,
        metrics: roomeq_model::CorrectionMetricSummary {
            auditory_frequency_measure: "erb_rate".into(),
            pre_target_weighted_rms_db: 1.0,
            post_target_weighted_rms_db: 1.0,
            improvement_db: 0.0,
            improvement_ratio: 0.0,
            post_p95_abs_residual_db: 1.0,
            post_worst_abs_residual_db: 1.0,
            correction_rms_db: 0.0,
            max_abs_correction_db: 0.0,
        },
        violations: Vec::new(),
        realized_processing: None,
        processing_fallback: None,
        observations: Vec::new(),
        reverted_stages: Vec::new(),
        acoustic_quality: None,
        realization_quality: None,
    });
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "final_correction_selection".into(),
        status: StageStatus::Degraded,
        advisories: vec!["structural_baseline_published".into()],
        checks: Vec::new(),
    });
    verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();
    let delivered = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_delivered_channel_alignment")
        .unwrap();
    assert_eq!(delivered.status, StageStatus::Degraded);
    assert!(delivered.checks.iter().any(|check| !check.passed));
    let acceptance = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!acceptance.accepted);
    assert_eq!(
        acceptance.decision,
        roomeq_model::CorrectionDecision::Rejected
    );
    assert!(
        acceptance
            .violations
            .contains(&"baseline_delivered_channel_level_spread".to_string())
    );
}

#[test]
fn non_routed_refresh_replaces_stale_deployed_cache_before_level_alignment() {
    let (mut result, config) = fixture();
    let mut right_chain = result.channels["L"].clone();
    right_chain.channel = "R".into();
    result.channels.insert("R".into(), right_chain);
    let mut right_result = result.channel_results["L"].clone();
    right_result.name = "R".into();
    result.channel_results.insert("R".into(), right_result);
    // A stale success claims matched speakers while the serialized graph
    // carries a differential per-output headroom gain installed later.
    let matched = result.channel_results["L"].final_curve.clone();
    result.deployed_source_curves =
        HashMap::from([("L".into(), matched.clone()), ("R".into(), matched)]);
    let mut headroom = roomeq_engine::output::create_gain_plugin(-2.0);
    headroom.parameters["label"] = serde_json::json!("final_electrical_headroom");
    result.channels.get_mut("R").unwrap().plugins.push(headroom);

    let dir = tempfile::tempdir().unwrap();
    refresh_responses(&mut result, 48_000.0, dir.path()).unwrap();
    let spread = (result.deployed_source_curves["L"].spl[0]
        - result.deployed_source_curves["R"].spl[0])
        .abs();
    assert!(
        (spread - 2.0).abs() < 1e-9,
        "stale deployed cache survived refresh: {spread}"
    );

    let error = verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path())
        .expect_err("a stale matched cache must not authorize an imbalanced graph");
    assert!(error.to_string().contains("2.000 dB"), "{error}");

    let outcome =
        apply_final_channel_level_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();
    assert_eq!(outcome.status, StageStatus::Applied);
    assert!(
        outcome.advisories[0].contains("spread_before_db=2.000"),
        "{:?}",
        outcome.advisories
    );
    assert!(
        outcome.advisories[0].contains("spread_after_db=0.000"),
        "{:?}",
        outcome.advisories
    );
    // The delivered gate passes on the same realized playback.
    verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();
}

#[test]
fn non_routed_refresh_preserves_generic_driver_sentinel() {
    let (mut result, _) = fixture();
    result.channels.get_mut("L").unwrap().drivers = Some(Vec::new());
    assert!(result.deployed_source_curves.is_empty());
    let dir = tempfile::tempdir().unwrap();
    refresh_responses(&mut result, 48_000.0, dir.path()).unwrap();
    assert!(result.deployed_source_curves.is_empty());
}

#[test]
fn headroom_attenuation_reaches_implicit_lfe_routes() {
    let (mut result, config) = implicit_lfe_fixture();
    let dir = tempfile::tempdir().unwrap();
    let assess = |result: &RoomOptimizationResult| {
        crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap()
    };
    let before = assess(&result);
    install_attenuation(&mut result, 20.0).unwrap();
    let after = assess(&result);
    assert!(result.channels["LFE"].initial_curve.is_none());
    assert!(result.channels["Sub1"].plugins.is_empty());
    for (before, after) in before.iter().zip(&after) {
        assert_eq!(before.output, after.output);
        assert!((before.peak_dbfs.unwrap() - after.peak_dbfs.unwrap() - 20.0).abs() < 1e-6);
    }
    assert!(after.iter().all(|output| output.peak_amplitude <= 1.0));
}

#[test]
fn subwoofer_output_headroom_does_not_attenuate_main_input() {
    let (mut result, config) = implicit_lfe_fixture();
    let dir = tempfile::tempdir().unwrap();
    let assess = |result: &RoomOptimizationResult| {
        crate::electrical_headroom::assess_final_graph(
            &result.to_dsp_chain_output(),
            48_000.0,
            dir.path(),
            &config.optimizer.finalization,
        )
        .unwrap()
    };
    let before = assess(&result);
    let refusals = rejected_electrical_outputs(&before, &Default::default(), 0.0);
    let [refusal] = refusals.as_slice() else {
        panic!("expected only the subwoofer to exceed its ceiling: {refusals:?}");
    };
    assert_eq!(refusal.id, "sampled_physical_output:Sub1");
    assert!(!refusal.passed);
    assert_eq!(refusal.limit, Some(1.0));
    let peak = before
        .iter()
        .find(|output| output.output == "Sub1")
        .unwrap();
    assert!(peak.peak_amplitude > 1.0);
    assert_eq!(refusal.observed, Some(peak.peak_amplitude));
    let evidence: serde_json::Value =
        serde_json::from_str(refusal.diagnostic.as_ref().unwrap()).unwrap();
    assert_eq!(evidence["output"], "Sub1");
    assert!(
        (evidence["peak_frequency_hz"].as_f64().unwrap() - peak.peak_frequency_hz).abs() < 1e-9
    );
    assert!(
        (evidence["peak_dbfs"].as_f64().unwrap() - 20.0 * peak.peak_amplitude.log10()).abs() < 1e-9
    );
    assert_eq!(evidence["inputs"], serde_json::json!(peak.inputs));
    let protected_sub = std::collections::BTreeSet::from([String::from("Sub1")]);
    assert!(rejected_electrical_outputs(&before, &protected_sub, 0.0).is_empty());
    let main_plugins = result.channels["L"].plugins.clone();
    install_output_attenuation(&mut result, &before, 0.0).unwrap();
    assert_eq!(
        serde_json::to_value(&result.channels["L"].plugins).unwrap(),
        serde_json::to_value(main_plugins).unwrap()
    );
    let after = assess(&result);
    // A unity main route can exceed 1 by a few floating-point ulps.
    assert!(rejected_electrical_outputs(&after, &Default::default(), 0.0).is_empty());
    assert!(
        after
            .iter()
            .all(|output| output.peak_amplitude <= 1.0 + 1e-12),
        "{after:?}"
    );
    assert!(
        after
            .iter()
            .find(|output| output.output == "Sub1")
            .unwrap()
            .peak_amplitude
            <= 1.0
    );
    let main_peak =
        |rows: &[roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak]| {
            rows.iter()
                .find(|output| output.output == "L")
                .unwrap()
                .peak_amplitude
        };
    assert!((main_peak(&before) - main_peak(&after)).abs() < 1e-9);
}

#[test]
fn spectral_headroom_attenuation_handles_implicit_lfe() {
    let (mut result, mut config) = implicit_lfe_fixture();
    config.optimizer.processing_mode = ProcessingMode::LowLatency;
    // A modest programme gain needs spectral correction without exhausting
    // the attenuation budget on the fixture's uncorrected redirected bass.
    config.system.as_mut().unwrap().bass_management = Some(roomeq_model::BassManagementConfig {
        lfe_playback_gain_db: 1.0,
        redirect_bass: false,
        ..Default::default()
    });
    result.metadata.bass_management =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false);
    // Matrix construction already bounds its own LFE playback gain. Add
    // a downstream physical-output gain so this fixture really requires
    // spectral attenuation while LFE remains an implicit logical input.
    result
        .channels
        .get_mut("Sub1")
        .unwrap()
        .plugins
        .push(PluginConfigWrapper {
            plugin_type: "gain".into(),
            parameters: serde_json::json!({"gain_db": 1.0, "room_eq_stage": "post_route"}),
        });
    let dir = tempfile::tempdir().unwrap();
    let before = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        48000.0,
        dir.path(),
        &config.optimizer.finalization,
    )
    .unwrap();
    assert!(
        before.iter().any(|output| output
            .peak_dbfs
            .is_some_and(|peak| peak > config.optimizer.finalization.output_ceiling_dbfs + 1e-6)),
        "fixture must require headroom correction"
    );
    install_spectral_attenuation(&mut result, &config, 48000.0, dir.path()).unwrap();
    assert!(!result.channels["LFE"].plugins.is_empty());
    let outputs = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        48000.0,
        dir.path(),
        &config.optimizer.finalization,
    )
    .unwrap();
    assert!(outputs.iter().all(|output| {
        output.peak_dbfs.unwrap() <= config.optimizer.finalization.output_ceiling_dbfs + 1e-6
    }));
}

#[test]
fn headroom_attenuation_still_rejects_missing_main_input() {
    let (mut result, _) = implicit_lfe_fixture();
    result.channels.remove("L");
    assert!(install_attenuation(&mut result, 6.0).is_err());
    assert!(!result.channels.contains_key("L"));
}

#[test]
fn magnitude_only_identity_fallback_preserves_requested_safety_budgets() {
    for mode in [
        ProcessingMode::PhaseLinear,
        ProcessingMode::Hybrid,
        ProcessingMode::MixedPhase,
    ] {
        let (mut result, mut config) = fixture();
        config.optimizer.processing_mode = mode.clone();
        let mut curve = result.channel_results["L"].initial_curve.clone();
        curve.phase = None;
        let channel = result.channel_results.get_mut("L").unwrap();
        channel.initial_curve = curve.clone();
        channel.final_curve = curve.clone();
        result.channels.get_mut("L").unwrap().initial_curve = Some((&curve).into());
        config.speakers.insert(
            "L".into(),
            SpeakerConfig::Single(MeasurementSource::InMemory(curve)),
        );
        let requested = roomeq_model::RuntimeAcceptancePolicy::for_output_class(
            mode.clone().runtime_output_class(),
        );
        let delivered =
            room_optimization_result::policy_for_delivered_graph(&result, requested.clone());
        let mut expected = requested;
        expected.output_class = roomeq_model::RuntimeOutputClass::LowLatencyIir;
        assert_eq!(
            serde_json::to_value(&delivered).unwrap(),
            serde_json::to_value(&expected).unwrap()
        );
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = crate::artifacts::FsArtifactStore::new();
        // Begin with a processed candidate: restoration must replace its
        // stale phase-sensitive policy before fresh baseline seat replay.
        let peak = math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            120.0,
            48_000.0,
            2.0,
            -6.0,
        );
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(&[peak])];
        rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
        publish_baseline(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
            "no_candidate_within_electrical_acoustic_limits",
            Vec::new(),
        )
        .unwrap();
        let report = result.metadata.correction_acceptance.as_ref().unwrap();
        assert_eq!(
            report.outcome,
            roomeq_model::RoomEqOutcome::Unchanged,
            "{mode:?}: {:?}",
            report.violations
        );
        assert!(baseline_has_safety_evidence(report));
        let temporal = &report.acoustic_quality.as_ref().unwrap().temporal;
        assert!(!temporal.phase_evidence_available);
        assert!(temporal.temporal_evidence_available);
        assert!(
            !report
                .violations
                .iter()
                .any(|violation| violation == "phase_evidence_missing")
        );
    }
}

#[test]
fn identity_phase_exemption_rejects_processing_and_structural_graphs() {
    let (result, _) = fixture();
    let requested = roomeq_model::RuntimeAcceptancePolicy::for_output_class(
        roomeq_model::RuntimeOutputClass::Hybrid,
    );
    for plugin_type in [
        "convolution",
        "allpass",
        "unknown_plugin",
        "gain",
        "crossover",
    ] {
        let mut processed = result.clone();
        processed
            .channels
            .get_mut("L")
            .unwrap()
            .plugins
            .push(roomeq_model::PluginConfigWrapper {
                plugin_type: plugin_type.into(),
                parameters: serde_json::json!({}),
            });
        assert!(!room_optimization_result::is_plugin_free_identity(
            &processed
        ));
        assert_eq!(
            room_optimization_result::policy_for_delivered_graph(&processed, requested.clone())
                .output_class,
            roomeq_model::RuntimeOutputClass::Hybrid
        );
    }
    let (structural, _) = implicit_lfe_fixture();
    assert!(!room_optimization_result::is_plugin_free_identity(
        &structural
    ));
    let mut drivers = result.clone();
    drivers.channels.get_mut("L").unwrap().drivers = Some(Vec::new());
    assert!(!room_optimization_result::is_plugin_free_identity(&drivers));
    let mut retained = result;
    retained.channel_results.get_mut("L").unwrap().fir_coeffs = Some(vec![1.0]);
    assert!(!room_optimization_result::is_plugin_free_identity(
        &retained
    ));
}

#[test]
fn configured_fallback_replaces_worse_optimized_structural_controls() {
    let (mut result, config) = fixture();
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
    // This retained structural filter is not configured for the full-range
    // speaker. Removing EQ alone would preserve its large target regression.
    result.channels.get_mut("L").unwrap().plugins.push(
        roomeq_engine::output::create_crossover_plugin("LR24", 1000.0, "low"),
    );
    publish_baseline(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &crate::artifacts::MemoryArtifactStore::new(),
        "no_viable_correction",
        Vec::new(),
    )
    .unwrap();
    assert!(result.channels["L"].plugins.is_empty());
    let selection = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_correction_selection")
        .unwrap();
    assert!(
        selection
            .advisories
            .contains(&"fallback_controls=configured".into())
    );
    let competition = selection
        .checks
        .iter()
        .find(|check| check.id == "configured_fallback_competition")
        .unwrap();
    assert!(competition.passed, "{competition:?}");
    assert!(competition.observed.unwrap() < 1e-9);
    if let Some(structural_score) = competition.limit {
        assert!(structural_score > 1.0, "{competition:?}");
    }
    assert!(fallback_selection_score(&result).is_some());
    let mut unsafe_result = result.clone();
    unsafe_result
        .metadata
        .correction_acceptance
        .as_mut()
        .unwrap()
        .acoustic_quality
        .as_mut()
        .unwrap()
        .max_boost_db = 20.0;
    assert!(fallback_selection_score(&unsafe_result).is_none());
    let mut incomplete = result;
    incomplete
        .metadata
        .correction_acceptance
        .as_mut()
        .unwrap()
        .acoustic_quality
        .as_mut()
        .unwrap()
        .training
        .configured_baseline = None;
    assert!(fallback_selection_score(&incomplete).is_none());
}

#[test]
fn alignment_strength_preserves_manual_calibration_and_safety_gains() {
    let (mut result, config) = fixture();
    let mut alignment = output::create_gain_plugin(-4.0);
    alignment.parameters["label"] = serde_json::json!("automatic_input_level_alignment");
    alignment.parameters["room_eq_correction_gain"] = serde_json::json!(true);
    let manual = output::create_gain_plugin(-3.0);
    let mut safety = output::create_gain_plugin(-6.0);
    safety.parameters["label"] = serde_json::json!("final_electrical_headroom");
    safety.parameters["room_eq_correction_gain"] = serde_json::json!(true);
    safety.parameters["room_eq_safety_gain"] = serde_json::json!(true);
    result.channels.get_mut("L").unwrap().plugins = vec![alignment, manual.clone(), safety.clone()];
    let dir = tempfile::tempdir().unwrap();
    scale_correction(
        &mut result,
        (0.5, 0.5),
        &Default::default(),
        48_000.0,
        dir.path(),
        &config.optimizer.processing_mode,
        &crate::artifacts::FsArtifactStore::new(),
    )
    .unwrap();
    let plugins = &result.channels["L"].plugins;
    assert_eq!(plugins[0].parameters["gain_db"], -2.0);
    assert_eq!(
        serde_json::to_value(&plugins[1]).unwrap(),
        serde_json::to_value(&manual).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&plugins[2]).unwrap(),
        serde_json::to_value(&safety).unwrap()
    );
    seat_replay::restore_structural_baseline(&mut result);
    assert_eq!(
        serde_json::to_value(&result.channels["L"].plugins).unwrap(),
        serde_json::to_value(vec![manual, safety]).unwrap()
    );
}

#[test]
fn changed_configured_fallback_requires_actual_replay_qualification() {
    let (mut result, config) = fixture();
    let captures = seat_replay::capture_training(&config).unwrap();
    let held = HashMap::new();
    let dir = tempfile::tempdir().unwrap();
    let comparison = seat_replay::ConfiguredComparison::new(
        &result,
        &captures,
        &held,
        &config,
        48_000.0,
        dir.path(),
    );
    let configured = comparison.fallback_graph().unwrap();
    let reference = crate::final_ledger::processing_snapshot(&configured).unwrap();
    // A retained structural trim is an identity against itself, but changes
    // playback relative to the original configured graph.
    result.channels.get_mut("L").unwrap().plugins = vec![output::create_gain_plugin(-6.0)];
    rebuild(&mut result, &config, &held, 48_000.0, dir.path()).unwrap();
    let passed = publish_baseline_with_alignment(
        &mut result,
        &captures,
        &held,
        &config,
        48_000.0,
        dir.path(),
        &crate::artifacts::FsArtifactStore::new(),
        "fixture_fallback",
        Vec::new(),
        false,
    )
    .unwrap();
    assert!(passed);
    assert_eq!(
        result
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .outcome,
        roomeq_model::RoomEqOutcome::Unchanged
    );
    comparison.attach(&mut result);
    let mut unqualified = result.clone();
    reconcile_configured_fallback_outcome(&mut result, Some(&reference), passed).unwrap();
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::SafeFallback);
    assert!(!report.accepted);
    assert!(configured_reference_changed(
        report
            .acoustic_quality
            .as_ref()
            .unwrap()
            .training
            .configured_baseline
            .as_ref()
            .unwrap()
    ));

    reconcile_configured_fallback_outcome(&mut unqualified, Some(&reference), false).unwrap();
    let report = unqualified.metadata.correction_acceptance.as_ref().unwrap();
    assert_eq!(report.decision, roomeq_model::CorrectionDecision::Rejected);
    assert!(!report.accepted);
}

#[test]
fn published_baseline_replays_identity_and_clears_candidate_evidence() {
    let (mut result, config) = fixture();
    let mut run: roomeq_engine::OptimizerRunEvidence = serde_json::from_value(serde_json::json!({
        "algorithm": "autoeq:cmaes",
        "termination": "converged",
        "converged": true,
        "best_effort": false,
        "status": "fixture convergence",
        "objective": 0.25,
        "evaluation_count": 123,
        "evaluation_limit": 500,
        "seed": 42,
        "max_constraint_violation": 0.0,
        "confidence": "high",
        "selected_for_output": true
    }))
    .unwrap();
    result
        .channel_results
        .get_mut("L")
        .unwrap()
        .optimizer_evidence = vec![run.clone()];
    room_optimization_result::refresh_optimizer_evidence(&mut result);
    assert_eq!(
        result
            .metadata
            .optimizer_evidence
            .as_ref()
            .unwrap()
            .confidence,
        roomeq_model::OptimizerConfidence::High
    );
    let peak = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        120.0,
        48_000.0,
        2.0,
        12.0,
    );
    result.channels.get_mut("L").unwrap().plugins =
        vec![roomeq_engine::output::create_eq_plugin(&[peak])];
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::FsArtifactStore::new();
    rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
    publish_baseline(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
        "no_candidate_within_electrical_acoustic_limits",
        Vec::new(),
    )
    .unwrap();
    assert!(result.channels["L"].plugins.is_empty());
    assert!(result.channel_results["L"].biquads.is_empty());
    assert!(result.channel_results["L"].fir_coeffs.is_none());
    run.selected_for_output = false;
    assert_eq!(
        result.channel_results["L"].optimizer_evidence,
        vec![run.clone()]
    );
    let recorded = result.metadata.optimizer_evidence.as_ref().unwrap();
    assert_eq!(recorded.confidence, roomeq_model::OptimizerConfidence::Low);
    assert_eq!(
        recorded.runs_by_channel["L"],
        vec![roomeq_engine::report_adapter::to_optimizer_run_evidence(
            &run
        )]
    );
    assert_eq!(recorded.runs_by_channel["L"][0].evaluation_count, Some(123));
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert!(!report.accepted);
    assert!(baseline_has_safety_evidence(report));
    // A safe fallback must still veto each independent acoustic safety
    // failure; an electrical output pass cannot clear these quantities.
    for gate in ["boost", "pre_ringing", "headroom", "missing_temporal"] {
        let mut unsafe_report = report.clone();
        let score = unsafe_report.acoustic_quality.as_mut().unwrap();
        match gate {
            "boost" => score.max_boost_db = 20.0,
            "pre_ringing" => score.temporal.pre_ringing_audible_db = Some(-10.0),
            "headroom" => score.temporal.available_headroom_db = Some(-20.0),
            "missing_temporal" => score.temporal.pre_ringing_audible_db = None,
            _ => unreachable!(),
        }
        assert!(!baseline_has_safety_evidence(&unsafe_report), "{gate}");
    }
    assert_eq!(
        report.decision,
        roomeq_model::CorrectionDecision::IdentityFallback
    );
    assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Unchanged);
    let score = report
        .acoustic_quality
        .as_ref()
        .expect("fallback must be replayed");
    assert!(!score.final_seats.is_empty());
    for seat in &score.final_seats {
        assert!(seat.improvement_db.abs() < 1e-9);
        assert!((seat.pre_weighted_rms_db - seat.post_weighted_rms_db).abs() < 1e-9);
    }
}

#[test]
fn shared_stereo_eq_is_not_serial_overcorrection() {
    let (mut result, _) = fixture();
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        120.0,
        48_000.0,
        2.0,
        -6.0,
    );
    let eq = roomeq_engine::output::create_eq_plugin(&[filter]);
    result.channels.get_mut("L").unwrap().plugins = vec![eq.clone()];
    result
        .channels
        .insert("R".into(), result.channels["L"].clone());
    assert!(!has_repeated_eq_sections(&result));
    result.channels.get_mut("L").unwrap().plugins.push(eq);
    assert!(has_repeated_eq_sections(&result));
}

#[test]
fn baseline_removes_complete_hybrid_stage_and_preserves_protection() {
    let (mut result, _) = fixture();
    let mark = |plugin| {
        roomeq_engine::topology::mark_plugin_correction_stage(
            plugin,
            roomeq_engine::topology::HYBRID_CROSSOVER_CORRECTION_STAGE,
        )
    };
    let mut protection =
        roomeq_engine::output::create_eq_plugin(&[math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Highpass,
            25.0,
            48_000.0,
            0.707,
            0.0,
        )]);
    protection.parameters["label"] = serde_json::json!("excursion_protection");
    let alignment = roomeq_engine::output::create_delay_plugin(2.0);
    result.channels.get_mut("L").unwrap().plugins = vec![
        protection.clone(),
        alignment.clone(),
        mark(roomeq_engine::output::create_band_split_plugin(
            300.0, "LR24",
        )),
        mark(roomeq_engine::output::create_convolution_plugin(
            "discarded.wav",
        )),
        mark(roomeq_engine::output::create_delay_plugin(10.0)),
        mark(roomeq_engine::output::create_band_merge_plugin(2)),
    ];
    seat_replay::restore_structural_baseline(&mut result);
    assert_eq!(
        serde_json::to_value(&result.channels["L"].plugins).unwrap(),
        serde_json::to_value(vec![protection, alignment]).unwrap()
    );
    sanity_check_result(&result).unwrap();
}

#[test]
fn baseline_removes_spectral_level_fit_but_preserves_calibration_and_safety() {
    let (mut result, _) = fixture();
    let calibration = roomeq_engine::output::create_gain_plugin(-1.5);
    let alignment = roomeq_engine::spectral_align::SpectralAlignmentResult {
        lowshelf_gain_db: -2.0,
        highshelf_gain_db: 1.5,
        flat_gain_db: -11.0,
        residual_rms_db: 0.5,
    };
    let (eq, gain) = roomeq_engine::spectral_align::create_alignment_plugins(&alignment, 48_000.0);
    result.channels.get_mut("L").unwrap().plugins = vec![
        calibration.clone(),
        eq.expect("spectral shelves"),
        gain.expect("spectral level fit"),
    ];
    for label in [
        "post_dsp_input_level_alignment",
        "final_channel_level_alignment",
        "post_dsp_output_headroom_safety",
    ] {
        let mut derived = roomeq_engine::output::create_gain_plugin(-6.0);
        derived.parameters["label"] = serde_json::json!(label);
        result.channels.get_mut("L").unwrap().plugins.push(derived);
    }

    seat_replay::restore_structural_baseline(&mut result);

    // Spectral fit and derived alignment strip as rejected correction;
    // speaker calibration and deployed headroom safety stay structural.
    let mut expected_safety = roomeq_engine::output::create_gain_plugin(-6.0);
    expected_safety.parameters["label"] = serde_json::json!("post_dsp_output_headroom_safety");
    assert_eq!(
        serde_json::to_value(&result.channels["L"].plugins).unwrap(),
        serde_json::to_value(vec![calibration, expected_safety]).unwrap(),
        "rollback must not retain the rejected correction's broadband trim"
    );
}

#[test]
fn selection_identity_is_unchanged_not_an_accepted_improvement() {
    let (mut result, config) = fixture();
    result.channels.get_mut("L").unwrap().plugins.clear();
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::FsArtifactStore::new();
    rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
    select(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
    )
    .unwrap();
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Unchanged);
    assert!(!report.accepted);
    assert!(report.metrics.improvement_db.abs() < 1e-9);
}

#[test]
fn aligned_structural_baseline_is_flagged_only_when_every_replay_gate_passes() {
    for textured in [true, false] {
        let (mut result, mut config) = fixture();
        for (name, offset) in [("L", 0.8), ("R", 0.0)] {
            let mut measured = result.channel_results["L"].initial_curve.clone();
            measured.spl = measured.freq.mapv(|frequency| {
                80.0 + offset
                    + if textured {
                        4.0 * (frequency.log2() * std::f64::consts::TAU).sin()
                    } else {
                        0.0
                    }
            });
            let mut channel = result.channel_results["L"].clone();
            channel.name = name.into();
            channel.initial_curve = measured.clone();
            channel.final_curve = measured.clone();
            let mut chain = result.channels["L"].clone();
            chain.channel = name.into();
            chain.plugins.clear();
            chain.initial_curve = Some((&measured).into());
            chain.final_curve = Some((&measured).into());
            result.channel_results.insert(name.into(), channel);
            result.channels.insert(name.into(), chain);
            config.speakers.insert(
                name.into(),
                SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
            );
        }
        let captures = seat_replay::capture_training(&config).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let store = crate::artifacts::FsArtifactStore::new();
        rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
        publish_baseline(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
            &store,
            "no_candidate_within_electrical_acoustic_limits",
            Vec::new(),
        )
        .unwrap();
        verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();
        let report = result.metadata.correction_acceptance.as_mut().unwrap();
        super::super::validation_scorecard::align_report_metrics_to_scorecard(report);
        assert!(!report.accepted);
        if textured {
            assert_eq!(
                report.outcome,
                roomeq_model::RoomEqOutcome::SafeFallback,
                "{report:?}"
            );
            assert!(report.metrics.improvement_db < 0.0);
            assert!(
                report
                    .violations
                    .contains(&"baseline_structural_alignment_changes_response".into())
            );
        } else {
            assert_eq!(
                report.outcome,
                roomeq_model::RoomEqOutcome::Unchanged,
                "{report:?}"
            );
            assert!(report.metrics.improvement_db.abs() < 1e-9);
            assert!(
                !report
                    .violations
                    .contains(&"worst_position_regressed".into())
            );
            assert!(result.metadata.stage_outcomes.iter().any(|stage| {
                stage.checks.iter().any(|check| {
                    check.id == "structural_baseline_optional_alignment_rejected" && !check.passed
                })
            }));
            let mut without_reference = result.clone();
            without_reference
                .metadata
                .stage_outcomes
                .retain(|stage| stage.stage != "structural_baseline_channel_alignment_reference");
            verify_delivered_channel_alignment(
                &mut without_reference,
                &config,
                48_000.0,
                dir.path(),
            )
            .unwrap();
            assert_eq!(
                without_reference
                    .metadata
                    .correction_acceptance
                    .as_ref()
                    .unwrap()
                    .outcome,
                roomeq_model::RoomEqOutcome::Rejected
            );
            // The raw imbalance is allowed only while it is unchanged.
            result
                .channels
                .get_mut("L")
                .unwrap()
                .plugins
                .push(roomeq_engine::output::create_gain_plugin(0.5));
            verify_delivered_channel_alignment(&mut result, &config, 48_000.0, dir.path()).unwrap();
            assert_eq!(
                result
                    .metadata
                    .correction_acceptance
                    .as_ref()
                    .unwrap()
                    .outcome,
                roomeq_model::RoomEqOutcome::Rejected
            );
        }
    }
}

#[test]
fn fallback_with_structural_gain_is_safe_and_not_reported_unchanged() {
    let (mut result, config) = fixture();
    result.channels.get_mut("L").unwrap().plugins =
        vec![roomeq_engine::output::create_gain_plugin(6.0)];
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::FsArtifactStore::new();
    rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();
    // Evaluate the retained structural candidate itself. The publication
    // wrapper also competes with a separately gated configured graph.
    publish_baseline_with_alignment(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
        "no_candidate_within_electrical_acoustic_limits",
        Vec::new(),
        true,
    )
    .unwrap();
    let outputs = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        48_000.0,
        dir.path(),
        &config.optimizer.finalization,
    )
    .unwrap();
    assert!(
        outputs
            .iter()
            .all(|output| output.peak_dbfs.unwrap() <= 1e-6)
    );
    let report = result.metadata.correction_acceptance.as_ref().unwrap();
    assert_eq!(
        report.outcome,
        roomeq_model::RoomEqOutcome::SafeFallback,
        "{report:#?}"
    );
    assert!(!report.accepted);
    assert!(
        report
            .violations
            .iter()
            .any(|v| v == "baseline_requires_safety_attenuation")
    );
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .flat_map(|stage| &stage.advisories)
            .any(|note| note.starts_with("baseline_safety_attenuation_db=6.000"))
    );
}

#[test]
fn over_budget_structural_fallback_keeps_diagnostics_but_is_rejected() {
    let (mut result, mut config) = fixture();
    result.channels.get_mut("L").unwrap().plugins =
        vec![roomeq_engine::output::create_gain_plugin(6.0)];
    config
        .optimizer
        .finalization
        .max_output_safety_attenuation_db
        .insert(serde_json::json!(["channel", "L"]).to_string(), 3.0);
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::FsArtifactStore::new();
    rebuild(&mut result, &config, &HashMap::new(), 48_000.0, dir.path()).unwrap();

    // Evaluate the retained structural candidate itself. The publication
    // wrapper also competes with a separately gated configured graph.
    publish_baseline_with_alignment(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
        &store,
        "no_candidate_within_electrical_acoustic_limits",
        Vec::new(),
        true,
    )
    .unwrap();

    let report = result
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("fallback keeps the correction report for inspection");
    assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Rejected);
    assert!(!report.accepted);
    assert!(
        report
            .violations
            .iter()
            .any(|violation| { violation.starts_with("max_output_safety_attenuation_exceeded:") })
    );
    let budget_stage = result
        .metadata
        .stage_outcomes
        .iter()
        .find(|stage| stage.stage == "final_output_safety_attenuation_budget")
        .expect("budget failure remains in the diagnostic output");
    assert_eq!(budget_stage.status, StageStatus::Degraded);
    assert!(budget_stage.checks.iter().any(|check| !check.passed));
    assert!(
        result.channels["L"]
            .plugins
            .iter()
            .any(|plugin| { plugin.parameters["room_eq_safety_gain"] == serde_json::json!(true) })
    );
}

#[test]
fn electrical_attenuation_cannot_hide_in_single_seat_baseline() {
    let (mut result, config) = fixture();
    let mut correction_gain = roomeq_engine::output::create_gain_plugin(6.0);
    correction_gain.parameters["room_eq_correction_gain"] = serde_json::json!(true);
    result.channels.get_mut("L").unwrap().plugins = vec![correction_gain];
    result
        .channels
        .get_mut("L")
        .unwrap()
        .target_curve
        .as_mut()
        .unwrap()
        .spl
        .fill(86.0);
    let captures = seat_replay::capture_training(&config).unwrap();
    let before = serde_json::to_value(result.to_dsp_chain_output()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::FsArtifactStore::new();
    select(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48000.0,
        dir.path(),
        &store,
    )
    .unwrap();
    assert_ne!(
        serde_json::to_value(result.to_dsp_chain_output()).unwrap(),
        before,
        "an unsafe candidate must be replaced by the identity fallback"
    );
    assert!(result.channels["L"].plugins.is_empty());
    let report = result
        .metadata
        .correction_acceptance
        .as_ref()
        .expect("fallback retains an explicit acceptance report");
    assert!(!report.accepted);
    assert_eq!(
        report.decision,
        roomeq_model::CorrectionDecision::IdentityFallback
    );
    assert_eq!(report.outcome, roomeq_model::RoomEqOutcome::Unchanged);
    assert!(
        report.violations.iter().any(|violation| {
            matches!(
                violation.as_str(),
                "no_candidate_within_electrical_acoustic_limits"
                    | "no_candidate_with_meaningful_improvement"
                    | "audibility_regression_reverted"
            )
        }),
        "violations={:?}",
        report.violations
    );
    assert!(result.metadata.stage_outcomes.iter().any(|stage| {
        stage.stage == "final_correction_selection"
            && matches!(
                stage.status,
                roomeq_model::StageStatus::Applied | roomeq_model::StageStatus::Degraded
            )
    }));
}

#[test]
fn declared_gain_allowance_delivers_electrically_bounded_final_graph() {
    let (mut result, mut config) = fixture();
    result.channels.get_mut("L").unwrap().plugins =
        vec![roomeq_engine::output::create_gain_plugin(6.0)];
    result
        .channels
        .get_mut("L")
        .unwrap()
        .target_curve
        .as_mut()
        .unwrap()
        .spl
        .fill(86.0);
    config
        .optimizer
        .permitted_output_gain_db
        .insert("L".into(), -6.0);
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::FsArtifactStore::new();
    select(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48000.0,
        dir.path(),
        &store,
    )
    .unwrap();
    let outputs = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        48000.0,
        dir.path(),
        &config.optimizer.finalization,
    )
    .unwrap();
    assert!(outputs.iter().all(|output| output.peak_amplitude <= 1.0));
    let quality = result
        .metadata
        .correction_acceptance
        .as_ref()
        .unwrap()
        .acoustic_quality
        .as_ref()
        .unwrap();
    assert_eq!(quality.final_seats.len(), 1);
    assert!(quality.useful_output[0].mean_level_change_db < -5.99);
    assert_eq!(quality.useful_output[0].permitted_gain_db, -6.0);
}

#[test]
fn cumulative_eq_refinement_preserves_useful_sub_correction() {
    let (mut result, mut config) = fixture();
    // This control tests gain-preserving bass refinement for a declared
    // bright spectral target. Default EPA favors the injected bass peak
    // over a flat spectrum and correctly refuses its removal separately.
    config.optimizer.epa_config = Some(roomeq_model::EpaConfig {
        target_sharpness: 1.8,
        evaluation_weight: 1.0,
        potency_weight: 0.0,
        activity_weight: 0.0,
        ..Default::default()
    });
    let peak = Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        100.0,
        48000.0,
        0.7,
        6.0,
    );
    let source = result.channel_results["L"].initial_curve.clone();
    let mut acoustic = result.channels["L"].clone();
    acoustic.plugins = vec![roomeq_engine::output::create_eq_plugin(&[peak])];
    let measured =
        crate::ctc::apply_channel_dsp_chain_to_curve(&acoustic, &source, 48000.0).unwrap();
    result.channel_results.get_mut("L").unwrap().initial_curve = measured.clone();
    result.channels.get_mut("L").unwrap().initial_curve = Some((&measured).into());
    // This synthetic source has a known absolute flat target. Preserve its
    // level so removing the injected peak recovers the original spectrum.
    result
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
        curve: (&source).into(),
        measurement_alignment_gain_db: 0.0,
    });
    let cut = Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        100.0,
        48000.0,
        0.7,
        -6.0,
    );
    result.channels.get_mut("L").unwrap().plugins =
        vec![roomeq_engine::output::create_eq_plugin(&[
            cut.clone(),
            cut.clone(),
        ])];
    let mut sub_chain = result.channels["L"].clone();
    sub_chain.channel = "LFE".into();
    sub_chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&[cut])];
    result.channels.insert("LFE".into(), sub_chain);
    let mut sub_result = result.channel_results["L"].clone();
    sub_result.name = "LFE".into();
    result.channel_results.insert("LFE".into(), sub_result);
    config.speakers.insert(
        "LFE".into(),
        SpeakerConfig::Single(MeasurementSource::InMemory(measured.clone())),
    );
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(MeasurementSource::InMemory(measured)),
    );
    let captures = seat_replay::capture_training(&config).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::FsArtifactStore::new();
    select(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48000.0,
        dir.path(),
        &store,
    )
    .unwrap();
    let quality = result
        .metadata
        .correction_acceptance
        .as_ref()
        .and_then(|report| report.acoustic_quality.as_ref())
        .unwrap();
    assert!(quality.final_seats[0].improvement_db > 0.5, "{quality:?}");
    assert_eq!(quality.final_seats.len(), 2);
    assert!(
        quality
            .final_seats
            .iter()
            .all(|seat| seat.post_weighted_rms_db < 0.1)
    );
    assert!(
        quality.final_seats[0].post_weighted_rms_db
            < 0.1 * quality.final_seats[0].pre_weighted_rms_db,
        "{quality:?}"
    );
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .any(|stage| stage.stage == "final_correction_strength"
                && stage.advisories.contains(&"selected_strength=0.5".into())
                && stage.advisories.contains(&"selected_sub_strength=1".into()))
    );
}

#[test]
pub(super) fn runtime_sub_output_protection_is_terminal_and_keeps_linear_overload_evidence() {
    let (mut result, mut config) = super::tests::implicit_lfe_fixture();
    config.optimizer.finalization.subwoofer_limiter = true;
    let dir = tempfile::tempdir().unwrap();
    super::sub_output_limiter::install(&mut result, &config, 48_000.0).unwrap();
    let protected =
        super::sub_output_limiter::protected_outputs(&result, &config.optimizer.finalization)
            .unwrap();
    assert_eq!(
        protected,
        std::collections::BTreeSet::from(["Sub1".to_string()])
    );
    assert_eq!(
        result.channels["L"].plugins.last().unwrap().plugin_type,
        "delay"
    );
    assert_eq!(
        result.channels["Sub1"].plugins.last().unwrap().plugin_type,
        "limiter"
    );
    let outputs = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        48_000.0,
        dir.path(),
        &config.optimizer.finalization,
    )
    .unwrap();
    assert!(
        outputs
            .iter()
            .find(|output| output.output == "Sub1")
            .unwrap()
            .peak_amplitude
            > 1.0
    );
    record_final_electrical_stage(
        &mut result,
        &outputs,
        &config.optimizer.finalization,
        "test".into(),
    )
    .unwrap();
    let stage = result.metadata.stage_outcomes.last().unwrap();
    assert!(stage.checks.iter().all(|check| check.passed));
    assert!(
        stage
            .checks
            .iter()
            .any(|check| check.id == "runtime_limiter_physical_output:Sub1")
    );
    install_output_attenuation_requirements(
        &mut result,
        &std::collections::BTreeMap::from([("Sub1".to_owned(), 6.0)]),
    )
    .unwrap();
    assert_eq!(
        sub_output_limiter::protected_outputs(&result, &config.optimizer.finalization).unwrap(),
        protected
    );
    assert_eq!(
        result.channels["Sub1"].plugins.last().unwrap().plugin_type,
        "limiter"
    );
    let after = crate::electrical_headroom::assess_final_graph(
        &result.to_dsp_chain_output(),
        48_000.0,
        dir.path(),
        &config.optimizer.finalization,
    )
    .unwrap();
    for (before, after) in outputs.iter().zip(&after) {
        assert_eq!(before.output, after.output);
        let expected = if before.output == "Sub1" {
            6.0 + 1e-6
        } else {
            0.0
        };
        assert!((before.peak_dbfs.unwrap() - after.peak_dbfs.unwrap() - expected).abs() < 1e-9);
    }
    result
        .channels
        .get_mut("Sub1")
        .unwrap()
        .plugins
        .push(roomeq_engine::output::create_gain_plugin(1.0));
    result
        .channels
        .get_mut("Sub1")
        .unwrap()
        .plugins
        .last_mut()
        .unwrap()
        .parameters["room_eq_stage"] = serde_json::json!("post_route");
    assert!(
        sub_output_limiter::protected_outputs(&result, &config.optimizer.finalization).is_err()
    );
}
