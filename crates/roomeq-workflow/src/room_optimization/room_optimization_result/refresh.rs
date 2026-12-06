
use super::apply::apply_final_correction_safety_gate;
use super::is::policy_for_delivered_graph;
use super::helpers::OPTIMIZER_ACCEPTANCE_POLICY_VERSION;
use super::helpers::acceptance_failed;
use super::helpers::configured_acceptance_graph;
use super::helpers::scale_positive_eq_plugin_gains;
use crate::chain_realization::*;
pub use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::Result;
use roomeq_model::RoomConfig;
use std::path::Path;

/// Refresh optimizer evidence for the currently retained correction kernels.
pub(in super::super) fn refresh_optimizer_evidence(
    result: &mut RoomOptimizationResult,
) -> Option<roomeq_engine::OptimizerConfidence> {
    use roomeq_engine::OptimizerConfidence;
    use roomeq_model::{RoomOptimizerEvidence, StageStatus};

    let runs_by_channel: std::collections::BTreeMap<_, _> = result
        .channel_results
        .iter()
        .filter(|(_, channel)| !channel.optimizer_evidence.is_empty())
        .map(|(name, channel)| (name.clone(), channel.optimizer_evidence.clone()))
        .collect();
    let veto_by_channel: std::collections::BTreeMap<_, _> = result
        .channel_results
        .iter()
        .filter(|(_, channel)| !channel.audibility_veto.is_empty())
        .map(|(name, channel)| (name.clone(), channel.audibility_veto.clone()))
        .collect();
    result.metadata.audibility_veto = (!veto_by_channel.is_empty()).then_some(veto_by_channel);
    let adjudication_by_channel: std::collections::BTreeMap<_, _> = result
        .channel_results
        .iter()
        .filter_map(|(name, channel)| {
            channel
                .veto_adjudication
                .clone()
                .map(|report| (name.clone(), report))
        })
        .collect();
    result.metadata.veto_adjudication =
        (!adjudication_by_channel.is_empty()).then_some(adjudication_by_channel);
    result
        .metadata
        .stage_outcomes
        .retain(|outcome| outcome.stage != "optimizer_confidence");
    if runs_by_channel.is_empty() {
        result.metadata.optimizer_evidence = None;
        return None;
    }

    let selected: Vec<_> = runs_by_channel
        .iter()
        .flat_map(|(channel, runs)| {
            runs.iter()
                .filter(|run| run.selected_for_output)
                .map(move |run| (channel, run))
        })
        .collect();
    // Rejected attempts are historical evidence, not dependencies of the
    // deployed correction. In particular, rejected routed Post-EQ must not
    // invalidate a directly generated PhaseLinear FIR.
    let has_selected_output = !selected.is_empty();
    let confidence = if selected
        .iter()
        .any(|(_, run)| run.confidence == OptimizerConfidence::Unusable)
    {
        OptimizerConfidence::Unusable
    } else if !has_selected_output
        || selected
            .iter()
            .any(|(_, run)| run.confidence == OptimizerConfidence::Low)
    {
        OptimizerConfidence::Low
    } else {
        OptimizerConfidence::High
    };

    let mut advisories = Vec::new();
    if selected.is_empty() {
        advisories.push("optimizer_no_selected_run".to_string());
    }
    for (channel, run) in selected {
        match run.confidence {
            OptimizerConfidence::High => {}
            OptimizerConfidence::Low => {
                advisories.push(format!("optimizer_best_effort_selected:{channel}"));
            }
            OptimizerConfidence::Unusable => {
                advisories.push(format!("optimizer_unusable_selected:{channel}"));
            }
        }
    }
    if !advisories.is_empty() {
        result
            .metadata
            .stage_outcomes
            .push(roomeq_model::StageOutcome {
                checks: Vec::new(),
                stage: "optimizer_confidence".to_string(),
                status: StageStatus::Degraded,
                advisories,
            });
    }
    result.metadata.optimizer_evidence = Some(RoomOptimizerEvidence {
        policy_version: OPTIMIZER_ACCEPTANCE_POLICY_VERSION.to_string(),
        confidence: roomeq_engine::report_adapter::to_optimizer_confidence(confidence),
        runs_by_channel: runs_by_channel
            .into_iter()
            .map(|(channel, runs)| {
                (
                    channel,
                    runs.iter()
                        .map(roomeq_engine::report_adapter::to_optimizer_run_evidence)
                        .collect(),
                )
            })
            .collect(),
    });
    has_selected_output.then_some(confidence)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn limit_runtime_combined_boost(
    result: &mut RoomOptimizationResult,
    measured_boost_db: f64,
    max_boost_db: f64,
    sample_rate: f64,
    _smoothing_n: usize,
    _evaluation_band: (f64, f64),
    sidecar_dir: &Path,
) -> bool {
    if !measured_boost_db.is_finite()
        || measured_boost_db <= max_boost_db
        || measured_boost_db <= 0.0
    {
        return false;
    }
    let scale = (max_boost_db / measured_boost_db).clamp(0.0, 1.0);
    let names: Vec<_> = result
        .channels
        .keys()
        .filter(|name| result.channel_results.contains_key(*name))
        .cloned()
        .collect();
    let mut changed = false;

    for name in names {
        let Some(mut candidate_chain) = result.channels.get(&name).cloned() else {
            continue;
        };
        let channel_changed = scale_positive_eq_plugin_gains(&mut candidate_chain, scale);
        if !channel_changed {
            continue;
        }
        let initial = result.channel_results[&name].initial_curve.clone();
        let realized =
            match apply_logical_channel_chain(&candidate_chain, &initial, sample_rate, sidecar_dir)
            {
                Ok(realized) => realized,
                Err(error) => {
                    log::warn!(
                        "Could not reconstruct '{}' after combined-boost limiting: {}",
                        name,
                        error
                    );
                    continue;
                }
            };
        let channel = result.channel_results.get_mut(&name).unwrap();
        channel.final_curve = realized.clone();
        // These filters feed the later IR report. Keep their coefficient state
        // synchronized with the same positive-gain transformation applied to
        // the serialized EQ, and only after the candidate replay succeeds.
        // Cuts, unity-gain sections and retained FIRs are unchanged.
        for biquad in &mut channel.biquads {
            if biquad.db_gain > 0.0 {
                *biquad = math_audio_iir_fir::Biquad::new(
                    biquad.filter_type,
                    biquad.freq,
                    sample_rate,
                    biquad.q,
                    biquad.db_gain * scale,
                );
            }
        }
        let final_data: roomeq_model::CurveData = (&realized).into();
        candidate_chain.eq_response = candidate_chain
            .initial_curve
            .as_ref()
            .map(|initial| roomeq_engine::output::compute_eq_response(initial, &final_data));
        candidate_chain.final_curve = Some(final_data);
        candidate_chain.pre_ir = None;
        candidate_chain.post_ir = None;
        candidate_chain.direct_early_late_correction = None;
        for run in &mut result
            .channel_results
            .get_mut(&name)
            .unwrap()
            .optimizer_evidence
        {
            run.selected_for_output = false;
        }
        result.metadata.stage_outcomes.push(roomeq_model::StageOutcome {
            stage: format!("combined_boost_limit_{name}"),
            status: roomeq_model::StageStatus::Applied,
            checks: Vec::new(),
            advisories: vec![format!(
                "positive_peq_gain_scale={scale}; original_optimizer_candidate_superseded; measured_boost_db={measured_boost_db}; limit_db={max_boost_db}"
            )],
        });
        result.channels.insert(name, candidate_chain);
        changed = true;
    }

    if changed {
        // The bounded chain is a postprocessed result, not the exact solver
        // candidate. Keep historical runs but do not claim they were deployed.
        refresh_optimizer_evidence(result);
        log::info!(
            "Scaled positive final-chain EQ gains by {:.4} to limit combined boost from {:.2} dB to {:.2} dB",
            scale,
            measured_boost_db,
            max_boost_db,
        );
    }
    changed
}

pub(super) fn refresh_combined_scores(result: &mut RoomOptimizationResult) {
    let (_, post) = mean_channel_scores(&result.channel_results);
    result.combined_post_score = post;
    result.metadata.post_score = result.combined_post_score;
}

pub(in super::super) fn refresh_configured_native_acceptance(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<()> {
    let previous = result.metadata.correction_acceptance.clone();
    let before = configured_acceptance_graph(result);
    let mut replay = result.clone();
    replay.metadata.correction_acceptance = None;
    apply_final_correction_safety_gate(
        &mut replay,
        fs,
        config.optimizer.smooth_n,
        (config.optimizer.min_freq, config.optimizer.max_freq),
        dir,
        config.optimizer.processing_mode.clone(),
        super::super::group_delay_budget_ms(config),
    );
    let after = configured_acceptance_graph(&replay);
    if after != before {
        let changed_channels: Vec<_> = before[0]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, chain)| {
                let fields: Vec<_> = chain
                    .as_object()
                    .into_iter()
                    .flatten()
                    .filter(|(field, value)| after[0][name][field] != **value)
                    .map(|(field, _)| field.as_str())
                    .collect();
                (!fields.is_empty()).then_some((name, fields))
            })
            .collect();
        return Err(acceptance_failed(format!(
            "fresh configured acceptance would change the candidate graph: channels={changed_channels:?}; routing_changed={}; sources_changed={}; coefficients_changed={}",
            before[2] != after[2],
            before[4] != after[4],
            before[5] != after[5]
        )));
    }
    let mut report = replay.metadata.correction_acceptance.ok_or_else(|| {
        acceptance_failed("fresh configured native acceptance evidence unavailable")
    })?;
    if let Some(previous) = previous {
        if let Some(policy) = previous.runtime_policy {
            let policy = policy_for_delivered_graph(result, policy);
            let quality = report.acoustic_quality.clone().ok_or_else(|| {
                acceptance_failed("fresh preserved-policy acoustic evidence unavailable")
            })?;
            let realization = report.realization_quality.clone().ok_or_else(|| {
                acceptance_failed("fresh preserved-policy realization evidence unavailable")
            })?;
            roomeq_model::quality::enforce_runtime_acceptance_evidence(
                &mut report,
                quality,
                realization,
                policy,
            )
            .map_err(acceptance_failed)?;
        }
        if !previous.violations.is_empty() {
            result
                .metadata
                .stage_outcomes
                .push(roomeq_model::StageOutcome {
                    stage: "previous_graph_acceptance_history".into(),
                    status: roomeq_model::StageStatus::Skipped,
                    advisories: previous.violations,
                    checks: Vec::new(),
                });
        }
    }
    result.metadata.correction_acceptance = Some(report);
    Ok(())
}

#[test]
pub(super) fn combined_boost_replay_failure_does_not_mutate_the_chain() {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result.channel_results.get_mut("left").unwrap().biquads =
        vec![math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            120.0,
            48_000.0,
            1.0,
            6.0,
        )];
    result.channels.get_mut("left").unwrap().plugins = vec![
        roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".into(),
            parameters: serde_json::json!({
                "filters": [{"filter_type":"peak", "freq":120.0, "q":1.0, "db_gain":6.0}]
            }),
        },
        roomeq_model::PluginConfigWrapper {
            plugin_type: "convolution".into(),
            parameters: serde_json::json!({
                "ir_file":"missing-boost-limiter-ir.wav"
            }),
        },
    ];
    let before = serde_json::to_value(&result.channels["left"]).unwrap();
    let before_curve = result.channel_results["left"].final_curve.clone();
    let before_coefficients = result.channel_results["left"].biquads[0].constants();
    let dir = tempfile::tempdir().unwrap();
    assert!(!limit_runtime_combined_boost(
        &mut result,
        6.0,
        3.0,
        48_000.0,
        12,
        (20.0, 20_000.0),
        dir.path()
    ));
    assert_eq!(
        serde_json::to_value(&result.channels["left"]).unwrap(),
        before,
        "failed replay left a scaled PEQ paired with the old cached response"
    );
    assert_eq!(
        result.channel_results["left"].final_curve.spl,
        before_curve.spl
    );
    assert_eq!(
        result.channel_results["left"].biquads[0].constants(),
        before_coefficients
    );
    assert_eq!(result.channel_results["left"].biquads[0].db_gain, 6.0);
}

#[test]
pub(super) fn combined_boost_limit_deselects_superseded_optimizer_candidate() {
    let mut result = crate::test_fixtures::single_channel_room_result("left");
    result.channels.get_mut("left").unwrap().plugins = vec![roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".into(),
        parameters: serde_json::json!({
            "filters": [{"filter_type":"peak", "freq":120.0, "q":1.0, "db_gain":6.0}]
        }),
    }];
    let mut run = roomeq_engine::OptimizerRunEvidence::from_backend_result(
        "autoeq:cobyla",
        Ok(("converged".into(), 0.5)),
        &[0.0],
        &[-1.0],
        &[1.0],
        40,
        Some(7),
    );
    run.selected_for_output = true;
    result
        .channel_results
        .get_mut("left")
        .unwrap()
        .optimizer_evidence = vec![run];
    assert!(limit_runtime_combined_boost(
        &mut result,
        6.0,
        3.0,
        48_000.0,
        12,
        (20.0, 20_000.0),
        Path::new(".")
    ));
    assert!(!result.channel_results["left"].optimizer_evidence[0].selected_for_output);
    assert!(result.metadata.optimizer_evidence.is_some());
    assert!(
        !serde_json::to_string(&result.metadata.optimizer_evidence)
            .unwrap()
            .contains("\"selected_for_output\":true")
    );
    assert!(
        result
            .metadata
            .stage_outcomes
            .iter()
            .any(|stage| stage.stage == "combined_boost_limit_left")
    );
}

#[test]
pub(super) fn combined_boost_limit_refreshes_biquad_coefficients_and_ir_report() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};

    for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
        let mut result = crate::test_fixtures::single_channel_room_result("left");
        let filters = vec![
            Biquad::new(BiquadFilterType::Peak, 120.0, sample_rate, 1.0, 6.0),
            Biquad::new(BiquadFilterType::Peak, 800.0, sample_rate, 2.0, -4.0),
            Biquad::new(BiquadFilterType::Highpass, 25.0, sample_rate, 0.7, 0.0),
        ];
        let mut expected_filters = filters.clone();
        expected_filters[0] = Biquad::new(BiquadFilterType::Peak, 120.0, sample_rate, 1.0, 3.0);
        let channel = result.channel_results.get_mut("left").unwrap();
        channel.initial_curve.phase =
            Some(ndarray::Array1::zeros(channel.initial_curve.freq.len()));
        channel.biquads = filters.clone();
        let initial = channel.initial_curve.clone();
        result.channels.get_mut("left").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(&filters)];
        super::super::reports::refresh_temporal_ir_evidence(
            &mut result,
            &RoomConfig::default(),
            sample_rate,
            Path::new("."),
        );
        let old_ir = result.channels["left"].post_ir.clone().unwrap();
        assert!(limit_runtime_combined_boost(
            &mut result,
            6.0,
            3.0,
            sample_rate,
            12,
            (20.0, 20_000.0),
            Path::new("."),
        ));
        assert_eq!(
            result.channels["left"].plugins[0].parameters,
            roomeq_engine::output::create_eq_plugin(&expected_filters).parameters,
            "serialized EQ and expected cache transformation disagree",
        );
        let actual_filters = &result.channel_results["left"].biquads;
        let expected_response = roomeq_engine::response::compute_peq_complex_response(
            &expected_filters,
            &initial.freq,
            sample_rate,
        );
        let actual_response = roomeq_engine::response::compute_peq_complex_response(
            actual_filters,
            &initial.freq,
            sample_rate,
        );
        for (actual, expected) in actual_response.iter().zip(&expected_response) {
            assert!(
                (*actual - *expected).norm() < 1e-12,
                "cached coefficients still describe the pre-limit gain at {sample_rate} Hz"
            );
        }
        assert_eq!(actual_filters[1].db_gain, -4.0);
        assert_eq!(actual_filters[2].db_gain, 0.0);
        assert!(result.channels["left"].pre_ir.is_none());
        assert!(result.channels["left"].post_ir.is_none());

        super::super::reports::refresh_final_reports(
            &mut result,
            &RoomConfig::default(),
            sample_rate,
            Path::new("."),
        );
        let (_, expected_ir) = roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms(
            &initial,
            &expected_filters,
            None,
            0.0,
            sample_rate,
        )
        .unwrap();
        let actual_ir = result.channels["left"].post_ir.as_ref().unwrap();
        assert_eq!(actual_ir.amplitude.len(), expected_ir.amplitude.len());
        let max_delta = actual_ir
            .amplitude
            .iter()
            .zip(&expected_ir.amplitude)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_delta < 1e-12,
            "serialized IR differs from expected biquad IR by {max_delta} at {sample_rate} Hz; first actual={}, expected={}",
            actual_ir.amplitude[0],
            expected_ir.amplitude[0]
        );
        assert_ne!(actual_ir.amplitude, old_ir.amplitude);
    }
}
