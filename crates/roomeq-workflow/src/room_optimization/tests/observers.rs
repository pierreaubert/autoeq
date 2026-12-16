#[test]
#[ignore = "explicit canonical QA diagnosis; not a full five-seed quality gate"]
fn canonical_mso_final_output_loss_diagnostic() {
    assert!(capture_canonical_mso_output_loss(42).is_none());
}

#[test]
#[ignore = "explicit remaining canonical seed diagnosis; not a passing quality gate"]
fn canonical_mso_seed151_output_loss_diagnostic() {
    let error = capture_canonical_mso_output_loss(151).expect("seed 151 failure changed");
    assert!(error.contains("useful output"), "{error}");
}

#[test]
#[ignore = "explicit candidate artifact/ablation diagnosis, not an acceptance gate"]
fn canonical_mso_candidate_diagnostic() {
    let seed = std::env::var("ROOMEQ_DIAGNOSTIC_SEED")
        .expect("set ROOMEQ_DIAGNOSTIC_SEED for this diagnostic")
        .parse()
        .expect("diagnostic seed must be an unsigned integer");
    let error = capture_canonical_mso_output_loss(seed);
    assert!(
        error
            .as_deref()
            .is_none_or(|message| !message.contains("acceptance report unavailable")),
        "diagnostic must initialize the production report before final-seat evaluation: {error:?}"
    );
}

fn capture_canonical_mso_output_loss(seed: u64) -> Option<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (mut config, _) = crate::load_merged_config_strict(
        &root.join("data_tests/roomeq/generate/fem/small_stereo_2_2_mso/config.json"),
        Some(&root.join(
            "data_tests/roomeq/generate/optimiser-config/small_stereo_2_2_mso/optimiser-iir.json",
        )),
    )
    .unwrap();
    // Exact default coverage override for the first seed, not a reduced budget.
    config.optimizer.algorithm = "autoeq:cmaes".into();
    config.optimizer.population = 20;
    config.optimizer.asymmetric_loss = false;
    config.optimizer.refine = true;
    config.optimizer.num_filters = 9;
    config.optimizer.max_db = config.optimizer.max_db.min(12.0);
    config.optimizer.max_iter = 600_000;
    config.optimizer.seed = Some(seed);
    config.optimizer.parallel_threads = Some(1);
    let dir = tempfile::tempdir().unwrap();
    let store = crate::artifacts::FsArtifactStore::new();
    let captures = seat_replay::capture_training(&config).unwrap();
    let mut result = optimize_room_impl_with_frequency_samples(
        &config,
        48_000.0,
        Some(dir.path()),
        None,
        None,
        &store,
        crate::DEFAULT_FREQUENCY_SAMPLES,
    )
    .unwrap();
    // The internal optimizer intentionally precedes final report attachment.
    // Initialize it using the production evaluator, not a fabricated pass,
    // so seat replay can replace the provisional acoustic score for each trial.
    validation_scorecard::attach_validation_scorecard(
        &mut result,
        &HashMap::new(),
        48_000.0,
        None,
        config.optimizer.processing_mode.clone(),
    )
    .unwrap();
    let pre_validation_graph = result.to_dsp_chain_output();
    let mut ablations = Vec::new();
    for mode in [
        "without_post_eq",
        "without_sub_eq",
        "without_initial_sub_eq",
        "without_sub_post_eq",
        "without_main_post_eq",
        "without_channel_matching",
        "without_sub_eq_and_channel_matching",
        "without_all_eq",
    ] {
        let mut candidate = result.clone();
        let mut removed_stages = Vec::new();
        for (channel, chain) in &mut candidate.channels {
            let mut plugin_index = 0;
            chain.plugins.retain(|plugin| {
                let post_eq =
                    plugin.parameters.get("label").and_then(|v| v.as_str()) == Some("post_eq");
                let channel_matching = plugin.parameters.get("label").and_then(|v| v.as_str())
                    == Some("channel_matching");
                let remove = match mode {
                    "without_post_eq" => post_eq,
                    "without_sub_eq" => channel == "LFE" && plugin.plugin_type == "eq",
                    "without_initial_sub_eq" => {
                        channel == "LFE" && plugin.plugin_type == "eq" && !post_eq
                    }
                    "without_sub_post_eq" => channel == "LFE" && post_eq,
                    "without_main_post_eq" => channel != "LFE" && post_eq,
                    "without_channel_matching" => channel_matching,
                    "without_sub_eq_and_channel_matching" => {
                        channel_matching || (channel == "LFE" && plugin.plugin_type == "eq")
                    }
                    _ => plugin.plugin_type == "eq",
                };
                if remove {
                    removed_stages.push(serde_json::json!({
                        "channel": channel,
                        "original_plugin_index": plugin_index,
                        "plugin": plugin,
                    }));
                }
                plugin_index += 1;
                !remove
            });
        }
        removed_stages.sort_by_key(|stage| {
            (
                stage["channel"].as_str().unwrap().to_owned(),
                stage["original_plugin_index"].as_u64().unwrap(),
            )
        });
        let check = seat_replay::validate_final_seats(
            &mut candidate,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
        );
        ablations.push(serde_json::json!({
            "mode": mode, "diagnostic_only": true,
            "removed_stages": removed_stages,
            "final_seat_check_error": check.err().map(|error| error.to_string()),
            "acoustic_quality": candidate.metadata.correction_acceptance
                .as_ref().and_then(|report| report.acoustic_quality.as_ref()),
        }));
    }
    let mut strength_trials = Vec::new();
    for strength in [0.0, 0.25, 0.5, 0.75, 1.0] {
        let mut candidate = result.clone();
        let mut filters_changed = 0;
        for chain in candidate.channels.values_mut() {
            for plugin in &mut chain.plugins {
                if plugin.plugin_type != "eq" {
                    continue;
                }
                for filter in plugin.parameters["filters"]
                    .as_array_mut()
                    .expect("EQ filters")
                {
                    let gain = filter["db_gain"].as_f64().expect("EQ gain");
                    filter["db_gain"] = serde_json::json!(gain * strength);
                    filters_changed += 1;
                }
            }
        }
        let check = seat_replay::validate_final_seats(
            &mut candidate,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
        );
        let bass = candidate
            .metadata
            .bass_management
            .as_ref()
            .expect("MSO bass metadata");
        let graph = bass.routing_graph.as_ref().expect("MSO routing graph");
        let routed_check = crate::topology::reconstruct_deployed_source_curves(
            &candidate.channels,
            &retained_fir_coeffs_by_channel(&candidate),
            graph,
            bass.optimization.as_ref(),
            48_000.0,
            dir.path(),
        );
        let mut safety_candidate = candidate.clone();
        for (name, channel) in &mut safety_candidate.channel_results {
            let chain = safety_candidate.channels.get_mut(name).unwrap();
            let mut logical = chain.clone();
            // Initial curves already contain the physical sub sum.
            logical.drivers = None;
            let realized = crate::ctc::apply_channel_dsp_chain_to_curve_with_sidecar_dir(
                &logical,
                &channel.initial_curve,
                48_000.0,
                dir.path(),
            )
            .unwrap();
            channel.final_curve = realized.clone();
            channel.biquads.clear();
            for run in &mut channel.optimizer_evidence {
                run.selected_for_output = false;
            }
            chain.final_curve = Some((&realized).into());
        }
        refresh_final_reports(&mut safety_candidate, &config, 48_000.0, dir.path());
        let safety_result = apply_final_correction_safety_gate_preserving_routed_crossover(
            &mut safety_candidate,
            48_000.0,
            config.optimizer.smooth_n,
            (config.optimizer.min_freq, config.optimizer.max_freq),
            dir.path(),
            config.optimizer.processing_mode.clone(),
            group_delay_budget_ms(&config),
        );
        let safety_report = safety_candidate.metadata.correction_acceptance.clone();
        let rechecked_seats = seat_replay::validate_final_seats(
            &mut safety_candidate,
            &captures,
            &HashMap::new(),
            &config,
            48_000.0,
            dir.path(),
        );
        let binding = crate::export::bind_final_convolution_artifacts(
            &mut safety_candidate,
            dir.path(),
            &store,
            48_000.0,
        );
        let electrical = diagnostic_strength_electrical(&safety_candidate, 48_000.0, dir.path());
        let camilladsp = crate::export_formats::render_dsp_graph(
            &safety_candidate.to_dsp_chain_output(),
            crate::export_formats::ExportFormat::CamillaDsp,
            48_000.0,
        );
        strength_trials.push(serde_json::json!({
            "peq_gain_scale": strength, "filters_changed": filters_changed,
            "diagnostic_only": true, "safety_gains_recomputed": false,
            "final_seat_check_error": check.err().map(|error| error.to_string()),
            "routed_check_error": routed_check.err().map(|error| error.to_string()),
            "after_safety_rebuild": {
                "safety_error": safety_result.err().map(|error| error.to_string()),
                "safety_report_before_seat_check": safety_report,
                "final_seat_check_error": rechecked_seats.err().map(|error| error.to_string()),
                "artifact_binding_error": binding.err().map(|error| error.to_string()),
                "electrical": electrical.unwrap_or_else(|error| serde_json::json!({
                    "status": "error", "error": error.to_string(),
                })),
                "camilladsp_render": match camilladsp {
                    Ok(config) => serde_json::json!({"status": "rendered", "config": config, "backend_executed": false}),
                    Err(error) => serde_json::json!({"status": "error", "error": error.to_string(), "backend_executed": false}),
                },
                "playback": safety_candidate.to_dsp_chain_output(),
            },
            "acoustic_quality": candidate.metadata.correction_acceptance.as_ref()
                .and_then(|report| report.acoustic_quality.as_ref()),
        }));
    }
    let verdict = seat_replay::validate_final_seats(
        &mut result,
        &captures,
        &HashMap::new(),
        &config,
        48_000.0,
        dir.path(),
    );
    let error = verdict.err().map(|error| error.to_string());
    let artifact = serde_json::json!({
        "status": if error.is_none() { "final_seat_checks_passed" } else { "rejected" },
        "scope": "canonical_mso_output_loss_diagnostic", "seed": seed, "error": error,
        "sample_rate": 48_000.0, "requested_optimizer": config.optimizer,
        "before_final_seat_validation": pre_validation_graph,
        "after_final_seat_validation": result.to_dsp_chain_output(),
        "ablations": ablations,
        "strength_trials": strength_trials,
    });
    let output = root.join(if seed == 42 {
        "target/qa/canonical-mso-output-loss.json".to_string()
    } else {
        format!("target/qa/canonical-mso-output-loss-seed-{seed}.json")
    });
    std::fs::create_dir_all(output.parent().unwrap()).unwrap();
    std::fs::write(&output, serde_json::to_vec_pretty(&artifact).unwrap()).unwrap();
    eprintln!(
        "canonical seed {seed}: error={error:?}; evidence={}",
        output.display()
    );
    error
}

/// Independent-input electrical replay for diagnostic strength trials. This
/// deliberately reads filter centers from the serialized graph, not a cache
/// that the diagnostic rebuild may have cleared. It is a sampled sinusoidal
/// bound, not a continuous-frequency or transient/true-peak certificate.
fn diagnostic_strength_electrical(
    result: &RoomOptimizationResult,
    sample_rate: f64,
    dir: &Path,
) -> Result<serde_json::Value> {
    use crate::electrical_headroom::{
        SerializedElectricalPath, canonical_electrical_routing,
        expand_independent_electrical_paths, expand_routed_electrical_paths,
        independent_graph_output_ports, replay_sampled_electrical_headroom,
    };
    let graph = result.to_dsp_chain_output();
    let expanded = if let Some(routing) = canonical_electrical_routing(&graph)? {
        expand_routed_electrical_paths(&graph.channels, routing)?
    } else {
        expand_independent_electrical_paths(
            &graph.channels,
            &independent_graph_output_ports(&graph.channels),
        )?
    };
    let stages: Vec<Vec<_>> = expanded
        .iter()
        .map(|path| path.stages.iter().collect())
        .collect();
    let paths: Vec<_> = expanded
        .iter()
        .zip(&stages)
        .map(|(path, stages)| SerializedElectricalPath {
            input: &path.input,
            output: &path.output,
            stages,
        })
        .collect();
    let limits = expanded
        .iter()
        .map(|path| (path.input.clone(), 1.0))
        .collect();
    let mut frequencies: Vec<_> = (0..=8192)
        .map(|i| sample_rate * 0.5 * i as f64 / 8192.0)
        .collect();
    for path in &expanded {
        for stage in &path.stages {
            for plugin in &stage.plugins {
                if plugin.plugin_type == "eq"
                    && let Some(filters) =
                        plugin.parameters.get("filters").and_then(|v| v.as_array())
                {
                    for filter in filters {
                        if let Some(frequency) = filter.get("freq").and_then(|v| v.as_f64())
                            && frequency.is_finite()
                            && frequency > 0.0
                            && frequency < sample_rate / 2.0
                        {
                            frequencies.push(frequency);
                        }
                    }
                }
            }
        }
    }
    frequencies.sort_by(f64::total_cmp);
    frequencies.dedup();
    let outputs = replay_sampled_electrical_headroom(
        &paths,
        &frequencies,
        sample_rate,
        &limits,
        dir,
        &HashMap::new(),
    )?;
    Ok(serde_json::json!({
        "status": "evaluated",
        "assessment_kind": "sampled_steady_state_sinusoidal",
        "input_policy": "all_logical_inputs_independently_phased_at_unit_peak",
        "all_outputs_within_full_scale": outputs.iter().all(|output| output.required_attenuation_db <= 1e-6),
        "outputs": outputs,
    }))
}

#[test]
fn strength_electrical_diagnostic_keeps_serialized_centers_without_biquad_cache() {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    let peak = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        123.456,
        48_000.0,
        80.0,
        6.0,
    );
    result.channels.get_mut("left").unwrap().plugins = vec![
        roomeq_engine::output::create_eq_plugin(&[peak.clone(), peak]),
    ];
    assert!(result.channel_results["left"].biquads.is_empty());
    let evidence = diagnostic_strength_electrical(&result, 48_000.0, Path::new(".")).unwrap();
    let output = &evidence["outputs"][0];
    assert_eq!(output["peak_frequency_hz"], 123.456);
    assert_eq!(output["grid_points"], 8194);
    assert!((output["required_attenuation_db"].as_f64().unwrap() - 12.0).abs() < 1e-6);
    assert_eq!(evidence["all_outputs_within_full_scale"], false);
}

#[test]
fn reducing_eq_cuts_can_exceed_electrical_full_scale_with_fixed_gain() {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    let shelves = |gain| {
        roomeq_engine::output::create_eq_plugin(&[
            math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Lowshelf,
                1000.0,
                48_000.0,
                0.7,
                gain,
            ),
            math_audio_iir_fir::Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Highshelf,
                1000.0,
                48_000.0,
                0.7,
                gain,
            ),
        ])
    };
    result.channels.get_mut("left").unwrap().plugins = vec![
        roomeq_engine::output::create_gain_plugin(5.9),
        shelves(-6.0),
    ];
    let before = diagnostic_strength_electrical(&result, 48_000.0, Path::new(".")).unwrap();
    result.channels.get_mut("left").unwrap().plugins[1] = shelves(-3.0);
    let after = diagnostic_strength_electrical(&result, 48_000.0, Path::new(".")).unwrap();
    assert_eq!(before["all_outputs_within_full_scale"], true);
    assert_eq!(after["all_outputs_within_full_scale"], false);
    assert!(
        (after["outputs"][0]["required_attenuation_db"]
            .as_f64()
            .unwrap()
            - 2.9)
            .abs()
            < 1e-6
    );
}

// =============================================================================
// Additional coverage for top-level entry points and observer error branches
// =============================================================================

