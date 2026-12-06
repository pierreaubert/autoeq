
use super::is::policy_for_delivered_graph;
use super::helpers::aggregate_runtime_quality;
use super::helpers::excursion_aware_band;
use super::helpers::supporting_source_output_names;
use crate::chain_realization::*;
pub use roomeq_engine::room_result::RoomOptimizationResult;
use std::path::Path;

pub(in super::super) fn runtime_acceptance_evidence(
    result: &RoomOptimizationResult,
    sample_rate: f64,
    smoothing_n: usize,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
    processing_mode: roomeq_model::ProcessingMode,
    group_delay_budget_ms: Option<f64>,
) -> Option<(
    roomeq_engine::quality::AcousticQualityScorecard,
    roomeq_engine::quality::RealizationQualityEvidence,
    roomeq_engine::quality::RuntimeAcceptancePolicy,
)> {
    let supporting_source_outputs = supporting_source_output_names(result);
    let mut names: Vec<_> = result
        .channel_results
        .keys()
        .filter(|name| {
            !supporting_source_outputs.contains(*name)
                && result
                    .channels
                    .get(*name)
                    .is_none_or(|chain| !is_graph_routed_bass_output(chain))
        })
        .cloned()
        .collect();
    names.sort();
    if names.is_empty() {
        return None;
    }
    let mut training_pre = Vec::with_capacity(names.len());
    let mut training_post = Vec::with_capacity(names.len());
    let mut training_targets = Vec::with_capacity(names.len());
    for name in &names {
        let channel = &result.channel_results[name];
        let physical_target = result
            .channels
            .get(name)
            .and_then(|chain| chain.physical_correction_target.as_ref());
        let target = physical_target
            .map(|physical| {
                // Runtime curves retain the raw measurement plane. Translate the
                // calibrated target into that same plane without fitting its level.
                let mut target = roomeq_model::Curve::from(physical.curve.clone());
                target
                    .spl
                    .mapv_inplace(|level| level - physical.measurement_alignment_gain_db);
                target
            })
            .or_else(|| {
                result
                    .channels
                    .get(name)
                    .and_then(|chain| chain.target_curve.clone())
                    .map(roomeq_model::Curve::from)
                    .map(|mut target| {
                        // Target curves are serialized at the optimizer's display
                        // level. Align their absolute level to the measured channel
                        // before using them for runtime residual metrics, matching
                        // the per-channel acceptance gate above.
                        align_target_level(&channel.initial_curve, &mut target);
                        target
                    })
            });
        let post = result
            .channels
            .get(name)
            .and_then(|chain| {
                let baseline = routed_baseline_curve(chain, &channel.initial_curve, sample_rate)?;
                remove_routing_transfer(&channel.initial_curve, &baseline, &channel.final_curve)
            })
            .unwrap_or_else(|| channel.final_curve.clone());
        let passband = if let Some(chain) = result.channels.get(name) {
            passband_curves(
                chain,
                &[&channel.initial_curve, &post],
                excursion_aware_band(chain, evaluation_band),
            )?
        } else {
            // Keep the safety gate active even when graph assembly failed for
            // one channel. Realization evidence will mark that channel failed;
            // the acoustic side can still be evaluated from its result curves.
            vec![
                crop_curve_to_band(&channel.initial_curve, evaluation_band.0, evaluation_band.1)?,
                crop_curve_to_band(&post, evaluation_band.0, evaluation_band.1)?,
            ]
        };
        training_pre.push(roomeq_engine::smooth_one_over_n_octave(
            &passband[0],
            smoothing_n,
        ));
        training_post.push(roomeq_engine::smooth_one_over_n_octave(
            &passband[1],
            smoothing_n,
        ));
        training_targets.push(target);
    }
    let min_freq_hz = training_pre
        .iter()
        .chain(&training_post)
        .map(|curve| curve.freq[0])
        .fold(f64::INFINITY, f64::min);
    let max_freq_hz = training_pre
        .iter()
        .chain(&training_post)
        .filter_map(|curve| curve.freq.last().copied())
        .fold(0.0, f64::max);
    if max_freq_hz <= min_freq_hz {
        return None;
    }
    let temporal = runtime_temporal_quality_evidence(
        result,
        &names,
        &training_pre,
        &training_post,
        sample_rate,
        processing_mode.clone(),
    );
    let mut channel_quality = Vec::with_capacity(names.len());
    for (name, ((pre, post), target)) in names.iter().zip(
        training_pre
            .iter()
            .zip(&training_post)
            .zip(&training_targets),
    ) {
        let channel_temporal = runtime_temporal_quality_evidence(
            result,
            std::slice::from_ref(name),
            std::slice::from_ref(pre),
            std::slice::from_ref(post),
            sample_rate,
            processing_mode.clone(),
        );
        let mut scorecard = roomeq_engine::quality::evaluate_acoustic_quality(
            std::slice::from_ref(pre),
            std::slice::from_ref(post),
            &[],
            &[],
            target.as_ref(),
            roomeq_engine::quality::QualityEvaluationConfig {
                min_freq_hz: pre.freq[0].max(post.freq[0]),
                max_freq_hz: pre.freq.last().copied()?.min(post.freq.last().copied()?),
                schroeder_hz: None,
                normalize_level: result
                    .channels
                    .get(name)
                    .is_none_or(|chain| chain.physical_correction_target.is_none()),
            },
            channel_temporal,
        )
        .ok()?;
        for reference in &mut scorecard.training.frozen_grid_residual {
            reference.logical_input = Some(name.clone());
        }
        log::debug!(
            "Runtime acoustic quality '{}': RMS {:.4} -> {:.4} dB, p95 {:.4} dB, worst {:.4} dB",
            name,
            scorecard.training.pre_weighted_rms_median_db,
            scorecard.training.post_weighted_rms_median_db,
            scorecard.training.post_p95_abs_residual_db,
            scorecard.training.post_worst_abs_residual_db,
        );
        channel_quality.push(scorecard);
    }
    let quality = aggregate_runtime_quality(&channel_quality, temporal, min_freq_hz, max_freq_hz)?;
    let realization =
        runtime_realization_quality(result, &names, sample_rate, evaluation_band, sidecar_dir);
    let has_fir = result
        .channel_results
        .values()
        .any(|channel| channel.fir_coeffs.is_some())
        || result.channels.values().any(|chain| {
            chain
                .plugins
                .iter()
                .any(|plugin| plugin.plugin_type == "convolution")
        });
    let has_partial_band_fir = result.channels.values().any(|chain| {
        chain.plugins.iter().any(|plugin| {
            if plugin.plugin_type != "convolution" {
                return false;
            }
            plugin
                .parameters
                .get("ir_file")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|path| {
                    path.contains("_residual_fir_")
                        || path.contains("_excess_phase_fir_")
                        || path.contains("_band_fir_")
                })
        })
    });
    let mut output_class = processing_mode.runtime_output_class();
    if matches!(
        output_class,
        roomeq_engine::quality::RuntimeOutputClass::LowLatencyIir
    ) && has_fir
    {
        output_class = if has_partial_band_fir {
            roomeq_engine::quality::RuntimeOutputClass::Hybrid
        } else {
            // A low-latency request that actually contains a full-band FIR
            // must be judged by the realized graph, not by its request label.
            roomeq_engine::quality::RuntimeOutputClass::Fir
        };
    }
    let mut policy =
        roomeq_engine::quality::RuntimeAcceptancePolicy::for_output_class(output_class);
    if let Some(budget_ms) = group_delay_budget_ms {
        // GD-Opt deliberately adds inter-channel alignment delay and all-pass
        // phase within its configured `max_delay_ms` budget. The default
        // induced-GD limit guards against *unintentional* correction side
        // effects; it must not veto an explicitly enabled alignment stage
        // below its own user-sanctioned budget.
        policy.max_induced_group_delay_rms_ms =
            policy.max_induced_group_delay_rms_ms.max(budget_ms);
    }
    Some((
        quality,
        realization,
        policy_for_delivered_graph(result, policy),
    ))
}

pub(super) fn runtime_realization_quality(
    result: &RoomOptimizationResult,
    names: &[String],
    sample_rate: f64,
    evaluation_band: (f64, f64),
    sidecar_dir: &Path,
) -> roomeq_engine::quality::RealizationQualityEvidence {
    let mut evaluated_channels = 0;
    let mut max_abs_error_db = 0.0_f64;
    let mut failed_channels = Vec::new();
    for name in names {
        let channel = &result.channel_results[name];
        let Some(chain) = result.channels.get(name) else {
            failed_channels.push(name.clone());
            continue;
        };
        let realized = match apply_logical_channel_chain(
            chain,
            &channel.initial_curve,
            sample_rate,
            sidecar_dir,
        ) {
            Ok(realized) => realized,
            Err(error) => {
                log::debug!("Runtime realization '{}' failed: {}", name, error);
                failed_channels.push(name.clone());
                continue;
            }
        };
        if realized.freq.len() != channel.final_curve.freq.len()
            || realized.spl.len() != channel.final_curve.spl.len()
            || realized
                .freq
                .iter()
                .zip(&channel.final_curve.freq)
                .any(|(left, right)| (left - right).abs() > 1e-9)
        {
            failed_channels.push(name.clone());
            continue;
        }
        let Some((low, high)) = route_passband(
            chain,
            &channel.initial_curve,
            excursion_aware_band(chain, evaluation_band),
        ) else {
            failed_channels.push(name.clone());
            continue;
        };
        let (error_frequency, realized_at_error, expected_at_error, channel_error) = realized
            .spl
            .iter()
            .zip(&channel.final_curve.spl)
            .zip(&realized.freq)
            .filter(|(_, frequency)| **frequency >= low && **frequency <= high)
            .map(|((left, right), frequency)| (*frequency, *left, *right, (left - right).abs()))
            .max_by(|left, right| left.3.total_cmp(&right.3))
            .unwrap_or((0.0, 0.0, 0.0, 0.0));
        log::debug!(
            "Runtime realization '{}': max error {:.4} dB at {:.1} Hz (graph {:.4}, reported {:.4})",
            name,
            channel_error,
            error_frequency,
            realized_at_error,
            expected_at_error,
        );
        if !channel_error.is_finite() {
            failed_channels.push(name.clone());
            continue;
        }
        evaluated_channels += 1;
        max_abs_error_db = max_abs_error_db.max(channel_error);
    }
    roomeq_engine::quality::RealizationQualityEvidence {
        evaluated_channels,
        max_abs_error_db: (evaluated_channels > 0).then_some(max_abs_error_db),
        failed_channels,
    }
}

pub(in super::super) fn runtime_temporal_quality_evidence(
    result: &RoomOptimizationResult,
    names: &[String],
    pre: &[roomeq_model::Curve],
    post: &[roomeq_model::Curve],
    sample_rate: f64,
    _processing_mode: roomeq_model::ProcessingMode,
) -> roomeq_engine::quality::TemporalQualityEvidence {
    // Measured temporal facts are mode-independent (F11): a precursor measured
    // at -8.7 dB is -8.7 dB whether the FIR label says phase-linear or
    // mixed-phase. An intentional excess-phase correction may still create
    // audible precursors, so its measured value must reach the acceptance
    // policy unchanged; design-time suppression is enforced separately by the
    // mixed-phase config, never by substituting an inaudible sentinel here.
    // The mode parameter is retained so future mode-specific policies can be
    // applied transparently to identical evidence.
    let channels: Vec<_> = names
        .iter()
        .map(|name| {
            let masking = result
                .channels
                .get(name)
                .and_then(|chain| chain.fir_temporal_masking.as_ref());
            roomeq_engine::quality::TemporalChannelEvidence {
                pre_ringing_audible_db: masking.map(|metrics| metrics.pre_ringing_audible_db),
                main_time_ms: masking.map(|metrics| metrics.main_time_ms),
                fir_taps: result.channel_results[name]
                    .fir_coeffs
                    .as_ref()
                    .map(Vec::len)
                    .or_else(|| {
                        result
                            .channels
                            .get(name)
                            .and_then(|chain| chain.drivers.as_ref())
                            .into_iter()
                            .flatten()
                            .flat_map(|driver| &driver.plugins)
                            .filter_map(|p| p.parameters.get("fir_taps").and_then(|v| v.as_u64()))
                            .max()
                            .map(|n| n as usize)
                    }),
            }
        })
        .collect();
    let mut evidence =
        roomeq_engine::quality::derive_temporal_quality_evidence(&channels, pre, post, sample_rate);
    let unresolved_fir = names.iter().any(|name| {
        result.channels.get(name).is_some_and(|chain| {
            chain.fir_temporal_masking.is_none()
                && chain
                    .plugins
                    .iter()
                    .chain(
                        chain
                            .drivers
                            .iter()
                            .flatten()
                            .flat_map(|driver| &driver.plugins),
                    )
                    .any(|plugin| plugin.plugin_type == "convolution")
        })
    });
    if unresolved_fir {
        // Serialized convolution establishes that FIR evidence is required,
        // even when missing resources also removed the tap-count metadata.
        // A maximum over the remaining channels is not complete evidence.
        evidence.temporal_evidence_available = false;
        evidence.pre_ringing_audible_db = None;
        evidence.latency_ms = None;
    }
    evidence
}
