// =============================================================================
// Additional branch coverage for optimize_room_impl and decomposed helpers
// =============================================================================

fn optimizer_for_mode(processing_mode: ProcessingMode) -> OptimizerConfig {
    OptimizerConfig {
        processing_mode,
        num_filters: 1,
        max_iter: 20,
        population: 6,
        seed: Some(1),
        min_freq: 20.0,
        max_freq: 500.0,
        psychoacoustic: false,
        refine: false,
        fir: Some(roomeq_model::FirConfig {
            placement: Default::default(),
            taps: 128,
            phase: "linear".to_string(),
            correct_excess_phase: false,
            phase_smoothing: 1.0 / 6.0,
            pre_ringing: None,
            max_boost_db: None,
        }),
        mixed_phase: Some(roomeq_model::MixedPhaseSerdeConfig {
            max_fir_length_ms: 5.0,
            pre_ringing_threshold_db: -30.0,
            min_spatial_depth: 0.5,
            phase_smoothing_octaves: 1.0 / 6.0,
            assessment: Default::default(),
            max_correction_latency_ms: None,
        }),
        ..OptimizerConfig::default()
    }
}

fn stereo_config_for_mode(processing_mode: ProcessingMode) -> RoomConfig {
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );

    RoomConfig {
        version: roomeq_model::default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::Stereo,
            speakers: HashMap::from([
                ("L".to_string(), "left".to_string()),
                ("R".to_string(), "right".to_string()),
            ]),
            subwoofers: None,
            bass_management: None,
            ..Default::default()
        }),
        speakers,
        crossovers: None,
        target_curve: None,
        optimizer: optimizer_for_mode(processing_mode),
        provenance: Default::default(),
        recording_config: None,
        measured_impulse_responses: Default::default(),
        ctc: None,
        reporting: None,
        cea2034_cache: None,
    }
}

fn optimize_room_with_temp_output(config: &RoomConfig) -> Result<RoomOptimizationResult> {
    let output_dir = tempfile::tempdir()?;
    optimize_room_impl_with_frequency_samples(
        config,
        48000.0,
        Some(output_dir.path()),
        None,
        None,
        &crate::artifacts::MemoryArtifactStore::new(),
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
}

#[test]
fn optimize_room_impl_workflow_phase_linear_succeeds() {
    let config = stereo_config_for_mode(ProcessingMode::PhaseLinear);
    let result = optimize_room_with_temp_output(&config);
    assert!(
        result.is_ok(),
        "phase-linear stereo workflow should succeed: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert!(!result.channels.is_empty());
}

#[test]
fn optimize_room_impl_workflow_hybrid_succeeds() {
    let config = stereo_config_for_mode(ProcessingMode::Hybrid);
    let result = optimize_room_with_temp_output(&config);
    assert!(
        result.is_ok(),
        "hybrid stereo workflow should succeed: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert!(!result.channels.is_empty());
}

#[test]
fn hybrid_public_pipeline_binds_final_selection_diagnostics() {
    let config = stereo_config_for_mode(ProcessingMode::Hybrid);
    let output_dir = tempfile::tempdir().unwrap();
    let result = crate::optimize_room(&config, 48_000.0, None, Some(output_dir.path())).unwrap();
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .any(|stage| { stage.stage == "hybrid_best_part_selection" })
    );
    roomeq_engine::room_result::FinalizedDecisions::from_output(&result.to_dsp_chain_output())
        .expect("Hybrid selection diagnostics must remain bound to the returned graph");
}

#[test]
fn roadmap_measurement_receipts_reach_iir_fir_and_hybrid_reports() {
    for mode in [
        ProcessingMode::LowLatency,
        ProcessingMode::PhaseLinear,
        ProcessingMode::Hybrid,
    ] {
        let config = stereo_config_for_mode(mode.clone());
        let output_dir = tempfile::tempdir().unwrap();
        let result =
            crate::optimize_room(&config, 48_000.0, None, Some(output_dir.path())).unwrap();
        let stage = result
            .metadata
            .stage_outcomes
            .iter()
            .find(|stage| stage.stage == "measurement_input_conditioning")
            .expect("final output must retain the preparation receipt stage");
        assert_eq!(stage.status, roomeq_model::StageStatus::Applied, "{mode:?}");
        assert_eq!(stage.checks.len(), 2, "{mode:?}");
        assert!(
            stage.checks.iter().all(|check| check.passed),
            "{mode:?}: {stage:?}"
        );
        for channel in result.channel_results.values() {
            let receipt = channel.measurement_conditioning.as_ref().unwrap();
            assert_eq!(
                receipt.representative_identity,
                channel.initial_curve.content_hash().unwrap()
            );
        }
    }
}

#[test]
fn optimize_room_impl_workflow_mixed_phase_succeeds() {
    let mut config = stereo_config_for_mode(ProcessingMode::MixedPhase);
    for speaker in config.speakers.values_mut() {
        if let SpeakerConfig::Single(MeasurementSource::InMemory(curve)) = speaker {
            curve.phase = Some(Array1::from_iter(
                curve.freq.iter().map(|frequency| -0.02 * frequency),
            ));
        }
    }
    let result = optimize_room_with_temp_output(&config);
    assert!(
        result.is_ok(),
        "mixed-phase stereo workflow should succeed: {:?}",
        result.err()
    );
    let result = result.unwrap();
    assert!(!result.channels.is_empty());
    if let Some(reports) = result.metadata.mixed_phase_per_channel.as_ref() {
        assert_eq!(reports.len(), 2);
        for report in reports.values() {
            assert!(report.estimated_delay_ms.is_finite());
            assert!(report.fir_taps > 0);
            assert!(report.residual_excess_phase_min_deg.is_finite());
            assert!(report.residual_excess_phase_max_deg.is_finite());
            assert!(report.residual_excess_phase_rms_deg.is_finite());
            assert!(report.residual_excess_phase_min_deg <= report.residual_excess_phase_max_deg);
        }
    } else {
        assert!(
            result
                .metadata
                .correction_acceptance
                .as_ref()
                .is_some_and(|acceptance| !acceptance.accepted),
            "mixed-phase reports may be absent only when the final safety gate reverted correction"
        );
    }
}

