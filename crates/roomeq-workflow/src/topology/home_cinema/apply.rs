
use super::helpers::average_spl;
use super::helpers::canonical_main_roles;
use super::helpers::embedded_convolution_irs;
use super::helpers::shift_curve_level;
use super::reconstruct::reconstruct_deployed_source_curves_unenforced;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_engine::topology::mark_plugin_stage;
use roomeq_engine::{Curve, home_cinema as engine_home_cinema, output};
use roomeq_model::{BassManagementRoutingGraph, ChannelDspChain, CurveData, RoomConfig};
use std::collections::HashMap;

/// Apply one serialized chain using frozen caller-owned IR evidence when present.
/// The injected-provider path never derives a filesystem path or embedded-FIR association.
pub(super) fn apply_reconstruction_chain<
    P: roomeq_engine::dsp_realization::ConvolutionIrProvider,
>(
    chain: &ChannelDspChain,
    curve: &Curve,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    fir_coeffs: Option<&[f64]>,
    provider: &mut Option<&mut P>,
) -> Result<Curve> {
    if let Some(provider) = provider.as_deref_mut() {
        return crate::ctc::apply_channel_dsp_chain_to_curve_with_provider(
            chain,
            curve,
            sample_rate,
            provider,
        );
    }

    if let Some(fir_coeffs) = fir_coeffs {
        let embedded_irs = embedded_convolution_irs(&chain.plugins, Some(fir_coeffs))?;
        crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
            chain,
            curve,
            sample_rate,
            sidecar_dir,
            &embedded_irs,
        )
    } else {
        crate::ctc::apply_channel_dsp_chain_to_curve_with_sidecar_dir(
            chain,
            curve,
            sample_rate,
            sidecar_dir,
        )
    }
}

pub(super) fn apply_gain_to_main_chain(chain: &mut ChannelDspChain, gain_db: f64) {
    if gain_db.abs() <= 0.01 {
        return;
    }
    // Per-source calibration belongs before the route split so the main and
    // its redirected bass retain the same level relationship.
    let mut plugin = mark_plugin_stage(output::create_gain_plugin(gain_db), "pre_route");
    if let Some(parameters) = plugin.parameters.as_object_mut() {
        parameters.insert(
            "label".to_string(),
            serde_json::Value::String("post_dsp_input_level_alignment".to_string()),
        );
    }
    let route_owned_index = chain
        .plugins
        .iter()
        .position(|plugin| {
            plugin
                .parameters
                .get("room_eq_stage")
                .and_then(|value| value.as_str())
                == Some("route_owned")
        })
        .unwrap_or(chain.plugins.len());
    chain.plugins.insert(route_owned_index, plugin);

    if let Some(final_curve) = chain.final_curve.take() {
        let mut curve: Curve = final_curve.into();
        shift_curve_level(&mut curve, gain_db);
        let final_data: CurveData = (&curve).into();
        chain.eq_response = chain
            .initial_curve
            .as_ref()
            .map(|initial| output::compute_eq_response(initial, &final_data));
        chain.final_curve = Some(final_data);
    }
}

pub(super) fn apply_output_safety_gain(chain: &mut ChannelDspChain, gain_db: f64) {
    if gain_db.abs() <= 0.01 {
        return;
    }
    let mut plugin = mark_plugin_stage(output::create_gain_plugin(gain_db), "post_route");
    if let Some(parameters) = plugin.parameters.as_object_mut() {
        parameters.insert(
            "label".to_string(),
            serde_json::Value::String("post_dsp_output_headroom_safety".to_string()),
        );
    }
    chain.plugins.push(plugin);
    if let Some(final_curve) = chain.final_curve.take() {
        let mut curve: Curve = final_curve.into();
        shift_curve_level(&mut curve, gain_db);
        let final_data: CurveData = (&curve).into();
        chain.eq_response = chain
            .initial_curve
            .as_ref()
            .map(|initial| output::compute_eq_response(initial, &final_data));
        chain.final_curve = Some(final_data);
    }
}

/// Align main inputs at the microphone after the complete routed DSP graph.
///
/// LFE keeps its separately configured cinema playback gain; treating its
/// band-limited mean as another main-channel reference would cancel that gain.
/// Trims are down-only so calibration cannot consume headroom.
#[allow(clippy::too_many_arguments)]
pub(super) fn calibrate_post_dsp_input_levels(
    config: &RoomConfig,
    main_roles: &[String],
    lfe_role: &str,
    main_band: (f64, f64),
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    channels: &mut HashMap<String, ChannelDspChain>,
    graph: &mut BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
) -> Result<(HashMap<String, f64>, HashMap<String, Curve>)> {
    // Calibration uses the same per-input acoustic graph as final replay.
    // The splice gate runs after correction rollback; this step only selects
    // common logical-input level trims and must never sum unrelated inputs.
    let before = reconstruct_deployed_source_curves_unenforced(
        channels,
        fir_coeffs_by_channel,
        graph,
        optimization,
        sample_rate,
        sidecar_dir,
    )?;
    let means: HashMap<String, f64> = main_roles
        .iter()
        .filter_map(|role| {
            before
                .get(role)
                .map(|curve| (role.clone(), average_spl(curve, main_band)))
        })
        .collect();
    let target = means.values().copied().fold(f64::INFINITY, f64::min);
    if !target.is_finite() || means.len() != main_roles.len() {
        return Ok((HashMap::new(), before));
    }
    let mut trims: HashMap<String, f64> = means
        .into_iter()
        .map(|(role, mean)| (role, (target - mean).min(0.0)))
        .collect();
    trims.insert(lfe_role.to_string(), 0.0);
    // Re-anchor the aligned mains to the calibrated target level. Down-only
    // alignment preserves inter-channel relationships but can leave every
    // main below the absolute target level the native seat gate scores
    // against; restoring a common gain (never above any main's pre-alignment
    // level, so no channel is boosted past its measured state) keeps the
    // relative alignment while removing that broadband penalty. The
    // programme-headroom simulation below and the final electrical and
    // replay gates still bound the result.
    let deepest_trim = main_roles
        .iter()
        .filter_map(|role| trims.get(role))
        .copied()
        .fold(0.0_f64, f64::min);
    let anchor_db = main_roles
        .iter()
        .filter_map(|role| {
            let deployed = before.get(role)?;
            let target_curve = channels
                .get(role)
                .and_then(|chain| chain.target_curve.clone())
                .map(Curve::from)?;
            let (mut sum, mut count) = (0.0_f64, 0usize);
            for (freq, level) in deployed.freq.iter().zip(deployed.spl.iter()) {
                if *freq < main_band.0 || *freq > main_band.1 {
                    continue;
                }
                let target_level = target_curve
                    .freq
                    .iter()
                    .zip(target_curve.spl.iter())
                    .min_by(|a, b| {
                        (a.0 - freq)
                            .abs()
                            .partial_cmp(&(b.0 - freq).abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(_, value)| *value)?;
                sum += target_level - level;
                count += 1;
            }
            (count > 0).then(|| sum / count as f64)
        })
        .reduce(f64::min)
        .map(|gain| gain.min(-deepest_trim).max(0.0))
        .unwrap_or(0.0);
    if anchor_db > 0.01 {
        for role in main_roles {
            if let Some(trim) = trims.get_mut(role) {
                *trim += anchor_db;
            }
        }
        graph
            .advisories
            .push(format!("post_dsp_level_reanchor_db:{anchor_db:.3}"));
    }
    let logical_input_trims = trims.clone();
    // The correlated-bus simulator reads these source trims from the graph.
    // Publish the freshly computed pre-route values before invoking it so a
    // repeated finalizer trial cannot reuse the previous trial's route basis.
    graph.input_trim_db.clone_from(&logical_input_trims);
    graph.post_dsp_main_alignment_band_hz = Some([main_band.0, main_band.1]);

    for role in main_roles {
        if let Some(chain) = channels.get_mut(role) {
            apply_gain_to_main_chain(chain, *trims.get(role).unwrap_or(&0.0));
        }
    }

    let policy = &config.optimizer.finalization;
    let maximum_input_peak = graph
        .input_channels
        .iter()
        .try_fold(0.0_f64, |maximum, input| {
            let peak = policy
                .input_peak_limits
                .get(input)
                .copied()
                .unwrap_or(policy.default_input_peak);
            if !peak.is_finite() || peak <= 0.0 || peak > 1.0 {
                return Err(AutoeqError::InvalidConfiguration {
                    message: format!("invalid declared input peak for '{input}': {peak}"),
                });
            }
            Ok(maximum.max(peak))
        })?;
    // The programme model bounds peaks with a sum of route magnitudes for
    // unit inputs. Scaling that sum by the largest declared peak bounds every
    // independently phased input combination;
    // a single full-scale input prevents credit for quieter inputs. Missing
    // input membership cannot establish reserve. Final electrical replay still
    // checks each source's own bound independently.
    let maximum_input_peak = if maximum_input_peak > 0.0 {
        maximum_input_peak
    } else {
        1.0
    };
    let input_level_db = 20.0 * maximum_input_peak.log10();
    graph
        .advisories
        .retain(|entry| !entry.starts_with("programme_headroom_max_input_peak:"));
    graph.advisories.push(format!(
        "programme_headroom_max_input_peak:{maximum_input_peak:.9}; normalized_model_scaled_by_db:{input_level_db:.6}"
    ));

    // Only the configured correlated-bus headroom model may aggregate
    // independent logical inputs. Preserve all source relationships with one
    // common down-only safety trim if that model predicts overload.
    if let Some(effective) = engine_home_cinema::effective_bass_management(config)
        && let Some(headroom) = engine_home_cinema::simulate_bass_bus_headroom(
            Some(graph),
            &effective.config.headroom_model,
            effective.config.headroom_margin_db,
            sample_rate,
        )
    {
        let safety_trim_db = (-headroom.margin_db + input_level_db + 0.1).max(0.0);
        if safety_trim_db > 0.0 {
            for role in main_roles {
                if let Some(chain) = channels.get_mut(role) {
                    apply_output_safety_gain(chain, -safety_trim_db);
                }
            }
            if let Some(chain) = channels.get_mut(lfe_role) {
                apply_output_safety_gain(chain, -safety_trim_db);
            }
            for trim_db in trims.values_mut() {
                *trim_db -= safety_trim_db;
            }
            graph.advisories.push(format!(
                "common_input_headroom_safety_trim_db:{safety_trim_db:.3}"
            ));
        }
    }
    if let Some(matrix) = graph.matrix.as_mut() {
        matrix.matrix = graph
            .routes
            .iter()
            .filter(|route| {
                matches!(
                    route.route_kind.as_str(),
                    "redirected_bass_lowpass_to_sub" | "lfe_lowpass_to_sub"
                )
            })
            .map(|route| route.matrix_gain as f32)
            .collect();
        matrix.route_count = matrix.matrix.len();
    }
    graph
        .advisories
        .push("post_dsp_input_levels_aligned_down".to_string());

    let deployed_source_curves = reconstruct_deployed_source_curves_unenforced(
        channels,
        fir_coeffs_by_channel,
        graph,
        optimization,
        sample_rate,
        sidecar_dir,
    )?;
    if let (Some(curve), Some(chain)) = (
        deployed_source_curves.get(lfe_role),
        channels.get_mut(lfe_role),
    ) {
        chain.final_curve = Some(curve.into());
    }
    Ok((trims, deployed_source_curves))
}

/// Recompute Home Cinema post-DSP level gains for a finalizer trial.
///
/// This removes only gains and routing-graph state generated by the original
/// post-DSP calibration pass. The measured calibration band is retained on the
/// routing graph so candidate rebuilding does not infer it from an expanded
/// response grid or held-out measurements.
pub(crate) fn recalibrate_post_dsp_levels(
    result: &mut RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
) -> Result<bool> {
    let Some(bass_report) = result.metadata.bass_management.as_ref() else {
        return Ok(false);
    };
    let Some(mut graph) = bass_report.routing_graph.clone() else {
        if bass_report.enabled {
            return Err(AutoeqError::InvalidConfiguration {
                message: "cannot recalculate Home Cinema level gains without a routing graph"
                    .into(),
            });
        }
        return Ok(false);
    };

    let has_alignment_marker = graph
        .advisories
        .iter()
        .any(|advisory| advisory == "post_dsp_input_levels_aligned_down");
    let has_derived_gain = result.channels.values().any(|chain| {
        chain.plugins.iter().any(|plugin| {
            matches!(
                plugin
                    .parameters
                    .get("label")
                    .and_then(serde_json::Value::as_str),
                Some("post_dsp_input_level_alignment" | "post_dsp_output_headroom_safety")
            )
        })
    });
    let has_derived_graph_state = !graph.input_trim_db.is_empty()
        || graph
            .advisories
            .iter()
            .any(|advisory| advisory.starts_with("common_input_headroom_safety_trim_db:"));
    if !has_alignment_marker && !has_derived_gain && !has_derived_graph_state {
        return Ok(false);
    }
    let Some([band_low_hz, band_high_hz]) = graph.post_dsp_main_alignment_band_hz else {
        return Err(AutoeqError::InvalidConfiguration {
            message: "cannot recalculate Home Cinema level gains: original measured alignment band is unavailable"
                .into(),
        });
    };
    if !band_low_hz.is_finite()
        || !band_high_hz.is_finite()
        || band_low_hz <= 0.0
        || band_low_hz >= band_high_hz
    {
        return Err(AutoeqError::InvalidConfiguration {
            message:
                "cannot recalculate Home Cinema level gains: recorded alignment band is invalid"
                    .into(),
        });
    }

    let system = config
        .system
        .as_ref()
        .ok_or_else(|| AutoeqError::InvalidConfiguration {
            message: "cannot resolve Home Cinema level-gain roles without a system config".into(),
        })?;
    let sub_role = engine_home_cinema::bass_output_role(config, system);
    if graph.physical_sub_output != sub_role
        || !graph.physical_sub_outputs.contains(&sub_role)
        || !result.channels.contains_key(&sub_role)
    {
        return Err(AutoeqError::InvalidConfiguration {
            message: "Home Cinema routing graph does not match the configured physical sub output"
                .into(),
        });
    }
    let main_roles = canonical_main_roles(system, &sub_role);
    let graph_main_roles: std::collections::BTreeSet<_> = graph
        .routes
        .iter()
        .filter(|route| route.route_kind == "main_highpass_to_self")
        .map(|route| route.source_channel.as_str())
        .collect();
    if main_roles.is_empty()
        || main_roles
            .iter()
            .any(|role| !graph.input_channels.contains(role))
        || main_roles
            .iter()
            .any(|role| !graph_main_roles.contains(role.as_str()))
        || main_roles
            .iter()
            .any(|role| !result.channels.contains_key(role))
    {
        return Err(AutoeqError::InvalidConfiguration {
            message: "Home Cinema level-gain roles do not match the retained routing graph".into(),
        });
    }

    let mut invalid_derived_gain = None;
    for (channel, chain) in &mut result.channels {
        chain.plugins.retain(|plugin| {
            let label = plugin
                .parameters
                .get("label")
                .and_then(serde_json::Value::as_str);
            // The final channel alignment is recomputed after every level
            // recalibration from stage-free curves. A stale copy left in
            // the chains would be re-absorbed by the input alignment as a
            // uniform cut instead of removing inter-channel spread. It is
            // staged pre-route for routed inputs and unstaged otherwise.
            if label == Some("final_channel_level_alignment") {
                return false;
            }
            let expected_stage = match label {
                Some("post_dsp_input_level_alignment") => Some("pre_route"),
                Some("post_dsp_output_headroom_safety") => Some("post_route"),
                _ => None,
            };
            let Some(expected_stage) = expected_stage else {
                return true;
            };
            let actual_stage = plugin
                .parameters
                .get("room_eq_stage")
                .and_then(serde_json::Value::as_str);
            if actual_stage != Some(expected_stage) {
                invalid_derived_gain = Some(channel.clone());
                return true;
            }
            false
        });
        if let Some(drivers) = &chain.drivers
            && drivers.iter().any(|driver| {
                driver.plugins.iter().any(|plugin| {
                    matches!(
                        plugin
                            .parameters
                            .get("label")
                            .and_then(serde_json::Value::as_str),
                        Some("post_dsp_input_level_alignment" | "post_dsp_output_headroom_safety")
                    )
                })
            })
        {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!(
                    "derived Home Cinema level gain is on unsupported driver chain '{channel}'"
                ),
            });
        }
    }
    if let Some(channel) = invalid_derived_gain {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "derived Home Cinema level gain on '{channel}' has an unexpected route stage"
            ),
        });
    }

    graph.input_trim_db.clear();
    graph.advisories.retain(|advisory| {
        advisory != "post_dsp_input_levels_aligned_down"
            && !advisory.starts_with("common_input_headroom_safety_trim_db:")
    });
    let optimization = bass_report.optimization.clone();
    let fir_coeffs_by_channel: HashMap<_, _> = result
        .channel_results
        .iter()
        .filter_map(|(role, channel)| {
            channel
                .fir_coeffs
                .clone()
                .map(|coefficients| (role.clone(), coefficients))
        })
        .collect();
    let (_, deployed_source_curves) = calibrate_post_dsp_input_levels(
        config,
        &main_roles,
        &sub_role,
        (band_low_hz, band_high_hz),
        sample_rate,
        sidecar_dir,
        &fir_coeffs_by_channel,
        &mut result.channels,
        &mut graph,
        optimization.as_ref(),
    )?;
    result.deployed_source_curves = deployed_source_curves;

    let effective = engine_home_cinema::effective_bass_management(config).ok_or_else(|| {
        AutoeqError::InvalidConfiguration {
            message: "cannot recalculate Home Cinema level gains without effective bass management"
                .into(),
        }
    })?;
    let headroom_simulation = engine_home_cinema::simulate_bass_bus_headroom(
        Some(&graph),
        &effective.config.headroom_model,
        effective.config.headroom_margin_db,
        sample_rate,
    );
    // This is the correlated-bus margin before the separate post-route safety
    // gains. Those gains remain explicit in the channel chains and are checked
    // by the final electrical/replay gates.
    let report = result
        .metadata
        .bass_management
        .as_mut()
        .expect("report was present while rebuilding Home Cinema levels");
    report.routing_graph = Some(graph);
    report.headroom_simulation = headroom_simulation;
    let mut advisory_parts: Vec<_> = report
        .advisory
        .split(';')
        .filter(|part| {
            *part != "post_dsp_input_levels_aligned_down"
                && !part.starts_with("common_input_headroom_safety_trim_db:")
        })
        .filter(|part| !part.is_empty())
        .collect();
    advisory_parts.push("post_dsp_input_levels_aligned_down");
    report.advisory = advisory_parts.join(";");
    Ok(true)
}
