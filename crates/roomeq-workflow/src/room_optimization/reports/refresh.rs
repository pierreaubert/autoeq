
use super::super::room_optimization_result::RoomOptimizationResult;
use super::super::*;
use super::build::build_bootstrap_uncertainty_report;
use super::build::build_perceptual_policy_report;
use super::helpers::applied_bass_crossover_hz;
use super::helpers::direct_early_late_correction_metrics;
use super::helpers::final_score_band_for_channel;
use super::helpers::recompute_curve_flatness_score;
use super::role::update_perceptual_metrics;
use crate::chain_realization::excursion_hpf_hz_from_chain;
#[cfg(test)]
use roomeq_model::SpeakerConfig;

#[path = "refresh/helpers.rs"]
mod helpers;
#[cfg(test)]
#[path = "refresh/tests.rs"]
mod tests;

use helpers::deployed_fir_coefficients;
use helpers::stamp_convolution_identities;
use helpers::waveform_basis_curve;

pub(in super::super) fn refresh_final_reports(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
) {
    let applied_crossover_hz = applied_bass_crossover_hz(result);
    let excursion_floors: HashMap<String, f64> = result
        .channels
        .iter()
        .filter_map(|(name, chain)| excursion_hpf_hz_from_chain(chain).map(|hz| (name.clone(), hz)))
        .collect();
    for ch_result in result.channel_results.values_mut() {
        let (mut score_min_freq, score_max_freq) =
            final_score_band_for_channel(config, &ch_result.name, applied_crossover_hz);
        if let Some(hpf_hz) = excursion_floors.get(&ch_result.name) {
            score_min_freq = score_min_freq.max(*hpf_hz).min(score_max_freq);
        }
        let (topology_pre, topology_post) = (ch_result.pre_score, ch_result.post_score);
        // Report an honest improvement baseline: raw input versus final
        // deployed response, evaluated over the same role-aware band. Routed
        // pre-EQ/alignment must not be folded into the reported "before".
        ch_result.pre_score = recompute_curve_flatness_score(
            &ch_result.initial_curve,
            score_min_freq,
            score_max_freq,
        );
        // Symmetrically, routing-only transfers (crossover high-pass, gain,
        // delays) must not be folded into the reported "after": they are
        // deployment, not correction. Evaluate the de-routed final curve, the
        // same basis the acceptance gate uses, so an identity fallback scores
        // post == pre instead of showing a phantom routing regression.
        let post_basis = result
            .channels
            .get(&ch_result.name)
            .and_then(|chain| {
                crate::chain_realization::correction_only_curve(
                    chain,
                    &ch_result.initial_curve,
                    &ch_result.final_curve,
                    sample_rate,
                    sidecar_dir,
                )
            })
            .unwrap_or_else(|| ch_result.final_curve.clone());
        ch_result.post_score =
            recompute_curve_flatness_score(&post_basis, score_min_freq, score_max_freq);
        log::debug!(
            "refresh_final_reports '{}': band=[{:.0},{:.0}] topology {:.4}->{:.4}, refreshed {:.4}->{:.4}",
            ch_result.name,
            score_min_freq,
            score_max_freq,
            topology_pre,
            topology_post,
            ch_result.pre_score,
            ch_result.post_score,
        );
        if let Some(chain) = result.channels.get_mut(&ch_result.name) {
            let reported = super::super::reported_curve_with_user_preferences(
                &ch_result.final_curve,
                chain,
                sample_rate,
            );
            chain.final_curve = Some((&reported).into());
        }
    }

    let (avg_pre, avg_post) =
        crate::chain_realization::mean_channel_scores(&result.channel_results);
    result.combined_pre_score = avg_pre;
    result.combined_post_score = avg_post;
    result.metadata.pre_score = avg_pre;
    result.metadata.post_score = avg_post;
    result.metadata.home_cinema_layout = Some(roomeq_engine::home_cinema::analyze_layout(config));
    result.metadata.multi_seat_coverage = Some(crate::home_cinema::multi_seat_coverage(config));
    if result.metadata.multi_seat_correction.is_none() && config.optimizer.multi_seat.is_some() {
        // Non-HomeCinema topology routes (e.g. Generic multi-sub) run the
        // multi-seat objective but never built the correction report; derive
        // it from the optimized channel results here.
        result.metadata.multi_seat_correction = Some(
            crate::home_cinema::multi_seat_correction_report(config, &result.channel_results, None),
        );
    }
    let existing_bass_management = result.metadata.bass_management.clone();
    result.metadata.bass_management = if let Some(existing) = existing_bass_management {
        let mut refreshed =
            roomeq_engine::home_cinema::bass_management_report_with_optimization_and_sample_rate(
                config,
                existing.applied_sub_gain_db,
                existing.gain_limited,
                existing.optimization.clone(),
                sample_rate,
            );
        // Topology workflows may calibrate the finalized per-input routing
        // graph after optimization. Rebuilding from the optimization summary
        // loses those source-specific trims, so preserve authoritative graph
        // and headroom evidence across report refresh.
        if let Some(report) = refreshed.as_mut() {
            if existing.routing_graph.is_some() {
                report.routing_graph = existing.routing_graph;
            }
            if existing.headroom_simulation.is_some() {
                report.headroom_simulation = existing.headroom_simulation;
            }
            report.advisory = existing.advisory;
        }
        refreshed
    } else {
        roomeq_engine::home_cinema::bass_management_report(config, None, false)
    };

    let epa_cfg = config.optimizer.epa_config.clone().unwrap_or_default();
    result.metadata.epa_per_channel =
        roomeq_engine::output::compute_epa_per_channel(&result.channels, &epa_cfg);
    result.metadata.epa_multichannel =
        roomeq_engine::output::compute_epa_multichannel(&result.channels, &epa_cfg);

    refresh_temporal_ir_evidence(result, config, sample_rate, sidecar_dir);

    refresh_direct_early_late_reports(result, config);
    refresh_perceptual_policy_reports(result, config);

    update_perceptual_metrics(&mut result.metadata, Some(&result.channels), Some(config));
}

/// (Re)compute per-channel impulse-response waveforms and FIR temporal
/// masking evidence from the currently deployed chains.
///
/// This must run *before* `apply_final_correction_safety_gate`: the runtime
/// acceptance policy reads `fir_temporal_masking`, and stages that add FIR
/// taps late in the pipeline (e.g. redirected bass) otherwise reach the gate
/// with `pre_ringing_evidence_missing`. `refresh_final_reports` calls it again
/// after the gate so the published evidence reflects any reverted stages.
pub(in super::super) fn refresh_temporal_ir_evidence(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &Path,
) {
    let epa_cfg = config.optimizer.epa_config.clone().unwrap_or_default();
    let runtime_epa_cfg = roomeq_engine::config_adapter::to_optimizer_epa(&epa_cfg);
    let mut waveform_errors = std::collections::BTreeMap::new();

    // Evidence describes the currently deployed chain. Clear values left by
    // an earlier pre-gate refresh before rebuilding them; otherwise a safety
    // revert can leave a channel claiming FIR latency/pre-ringing even after
    // its convolution stage has been removed.
    for chain in result.channels.values_mut() {
        chain.fir_temporal_masking = None;
        chain.pre_ir = None;
        chain.post_ir = None;
        chain.direct_early_late_correction = None;
    }

    // Waveform views need measured phase. A spatial (power-RMS) average
    // never carries phase, so fall back to the channel's first measurement
    // (the primary seat) when it is phase-bearing: the view then shows the
    // impulse response at that reference microphone, before and after the
    // deployed correction, instead of reporting the view unavailable.
    let waveform_basis: std::collections::BTreeMap<String, autoeq_core::Curve> = result
        .channel_results
        .keys()
        .filter_map(|name| {
            // Channel results are keyed by role ("L"), speaker configs by
            // speaker key ("left"): resolve through the system mapping or
            // every mapped config silently loses its waveform basis.
            let source = crate::evidence_intake::resolve_channel_source(config, name)?;
            waveform_basis_curve(source).map(|curve| (name.clone(), curve))
        })
        .collect();

    let ir_inputs: Vec<_> = result
        .channel_results
        .iter()
        .map(|(name, ch)| {
            let fir_coeffs = deployed_fir_coefficients(
                result.channels.get(name),
                ch.fir_coeffs.as_deref(),
                sidecar_dir,
                sample_rate,
            );
            let basis = waveform_basis
                .get(name)
                .cloned()
                .unwrap_or_else(|| ch.initial_curve.clone());
            (name.clone(), basis, fir_coeffs)
        })
        .collect();
    let waveform_phase: std::collections::BTreeSet<String> = ir_inputs
        .iter()
        .filter(|(_, curve, _)| curve.phase.is_some())
        .map(|(name, _, _)| name.clone())
        .collect();

    for (channel_name, initial_curve, fir_coeffs) in ir_inputs {
        if result
            .channels
            .get(&channel_name)
            .is_some_and(crate::chain_realization::has_physical_fir)
        {
            // There is no common FIR to multiply onto the summed capture.
            // Render the acoustic post IR from the replayed complex response;
            // use the worst physical FIR for conservative temporal acceptance.
            let chain = result.channels.get(&channel_name).unwrap();
            let mut metrics = Vec::new();
            for driver in chain.drivers.as_deref().unwrap_or_default() {
                for plugin in &driver.plugins {
                    if plugin.plugin_type != "convolution" {
                        continue;
                    }
                    if let Some(path) = plugin.parameters.get("ir_file").and_then(|v| v.as_str())
                        && let Ok(wav) = crate::wav::decode_first_channel(&sidecar_dir.join(path))
                        && wav.sample_rate == sample_rate.round() as u32
                    {
                        let taps: Vec<f64> = wav.samples.into_iter().map(f64::from).collect();
                        if let Some(m) =
                            roomeq_engine::loss::epa::score::temporal_ir_masking_metrics(
                                &taps,
                                sample_rate,
                                &runtime_epa_cfg.temporal_masking,
                            )
                        {
                            metrics.push(roomeq_engine::report_adapter::to_temporal_ir_masking(m));
                        }
                    }
                }
            }
            let timing = super::super::parallel_timing::validate(chain, config, &initial_curve);
            let timing_available = timing.is_ok();
            let post = timing
                .map_err(|message| AutoeqError::InvalidConfiguration { message })
                .and_then(|()| {
                    crate::chain_realization::replay(
                        chain,
                        &initial_curve,
                        sample_rate,
                        sidecar_dir,
                    )
                })
                .inspect_err(|error| {
                    waveform_errors.insert(channel_name.clone(), error.to_string());
                })
                .ok();
            // The group reference may itself be a synthesized coherent sum.
            // Without timing provenance, it is not an independent fallback.
            let pre_ir = timing_available
                .then(|| {
                    roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms(
                        &initial_curve,
                        &[],
                        None,
                        0.0,
                        sample_rate,
                    )
                })
                .flatten()
                .map(|pair| pair.0);
            let pair = post.and_then(|curve| {
                roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms_from_curves(
                    &initial_curve,
                    &curve,
                    sample_rate,
                )
            });
            let chain = result.channels.get_mut(&channel_name).unwrap();
            if let Some((pre, post)) = pair {
                chain.pre_ir = Some(pre);
                chain.post_ir = Some(post);
            } else {
                chain.pre_ir = pre_ir;
                chain.post_ir = None;
            }
            // This branch does not rebuild direct/early/late decomposition.
            // Never retain a result from a previous serial-chain realization.
            chain.direct_early_late_correction = None;
            chain.fir_temporal_masking = metrics.into_iter().max_by(|a, b| {
                a.pre_ringing_audible_db
                    .total_cmp(&b.pre_ringing_audible_db)
            });
            continue;
        }
        // Rebuild this channel's waveform pair or report it as unavailable.
        // In particular, missing phase must not retain an earlier pre/post IR
        // as if it were evidence for the current measurement and correction.
        if let Some(chain) = result.channels.get_mut(&channel_name) {
            chain.pre_ir = None;
            chain.post_ir = None;
            chain.direct_early_late_correction = None;
        }
        let waveforms = result.channels.get(&channel_name).and_then(|chain| {
            if chain
                .drivers
                .as_ref()
                .is_some_and(|drivers| !drivers.is_empty())
            {
                // Branch gains, delays, and EQ cannot be recovered from a PEQ
                // summary applied to a combined reference. Replay each capture
                // through its actual branch, then the common chain, exactly once.
                let post = super::super::parallel_timing::validate(
                    chain, config, &initial_curve,
                ).map_err(|message| AutoeqError::InvalidConfiguration { message }).and_then(|()| crate::chain_realization::replay(
                    chain,
                    &initial_curve,
                    sample_rate,
                    sidecar_dir,
                ))
                .inspect_err(|error| {
                    waveform_errors.insert(channel_name.clone(), error.to_string());
                })
                .ok()?;
                return roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms_from_curves(
                    &initial_curve,
                    &post,
                    sample_rate,
                );
            }
            let mut embedded = HashMap::new();
            let convolutions: Vec<_> = chain
                .plugins
                .iter()
                .filter(|plugin| plugin.plugin_type == "convolution")
                .collect();
            // A retained common kernel has an unambiguous owner only for a
            // single convolution. Otherwise resolve each emitted resource.
            if convolutions.len() == 1
                && let Some(taps) = fir_coeffs.as_ref()
                && let Some(path) = convolutions[0]
                    .parameters
                    .get("ir_file")
                    .and_then(|value| value.as_str())
            {
                embedded.insert(path.to_owned(), taps.clone());
            }
            roomeq_engine::analysis::ir_waveform::compute_channel_ir_waveforms_with_transfer(
                &initial_curve,
                sample_rate,
                |frequencies| match crate::ctc::channel_electrical_response_with_embedded_irs(
                    chain,
                    frequencies,
                    sample_rate,
                    sidecar_dir,
                    &embedded,
                ) {
                    Ok(response) => Some(response),
                    Err(error) => {
                        log::warn!("Serialized waveform unavailable for {channel_name}: {error}");
                        waveform_errors.insert(channel_name.clone(), error.to_string());
                        None
                    }
                },
            )
        });
        if let Some((pre_ir, post_ir)) = waveforms
            && let Some(chain) = result.channels.get_mut(&channel_name)
        {
            chain.pre_ir = Some(pre_ir);
            chain.post_ir = Some(post_ir);
        }

        if let Some(coeffs) = fir_coeffs.as_deref()
            && let Some(metrics) = roomeq_engine::loss::epa::score::temporal_ir_masking_metrics(
                coeffs,
                sample_rate,
                &runtime_epa_cfg.temporal_masking,
            )
            && let Some(chain) = result.channels.get_mut(&channel_name)
        {
            chain.fir_temporal_masking = Some(
                roomeq_engine::report_adapter::to_temporal_ir_masking(metrics),
            );
        }
    }
    stamp_convolution_identities(result, sidecar_dir);
    super::waveform_status::record(result, &waveform_errors, &waveform_phase);
}

pub(in super::super) fn refresh_direct_early_late_reports(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
) {
    let Some(early_late_cfg) = config.optimizer.early_late_correction_config() else {
        return;
    };
    for chain in result.channels.values_mut() {
        chain.direct_early_late_correction = match (&chain.pre_ir, &chain.post_ir) {
            (Some(pre), Some(post)) => {
                direct_early_late_correction_metrics(pre, post, &early_late_cfg)
            }
            _ => None,
        };
    }
}

pub(in super::super) fn refresh_perceptual_policy_reports(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
) {
    result.metadata.perceptual_policy = build_perceptual_policy_report(config);
    result.metadata.bootstrap_uncertainty = build_bootstrap_uncertainty_report(config);
}

#[cfg(test)]
mod routing_basis_tests {
    use super::*;
    use crate::test_fixtures::single_channel_room_result;

    #[test]
    fn refreshed_post_score_excludes_routing_transfer() {
        // Routing-only transfers (here an excursion-protection high-pass)
        // are deployment, not correction: an identity correction must report
        // post == pre instead of a phantom routing regression.
        let mut result = single_channel_room_result("L");
        let initial = result.channel_results["L"].initial_curve.clone();
        let chain = result.channels.get_mut("L").unwrap();
        chain.plugins = vec![roomeq_model::PluginConfigWrapper {
            plugin_type: "eq".to_string(),
            parameters: serde_json::json!({
            "label": "excursion_protection",
                "filters": [{"filter_type": "highpass", "freq": 80.0, "q": 0.707, "db_gain": 0.0}],
            }),
        }];
        let routed = crate::ctc::apply_channel_dsp_chain_to_curve(
            result.channels.get("L").unwrap(),
            &initial,
            48_000.0,
        )
        .expect("routed curve");
        // Identity correction: deployed final curve is exactly the routed
        // input, so pre and post must agree after the refresh.
        result.channel_results.get_mut("L").unwrap().final_curve = routed;

        refresh_final_reports(
            &mut result,
            &RoomConfig::default(),
            48_000.0,
            Path::new("."),
        );

        let ch = &result.channel_results["L"];
        assert!(
            (ch.post_score - ch.pre_score).abs() < 1e-9,
            "identity correction must score post == pre, got {} -> {}",
            ch.pre_score,
            ch.post_score
        );
    }
}
