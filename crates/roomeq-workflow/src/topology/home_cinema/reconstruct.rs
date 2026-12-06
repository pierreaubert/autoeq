
use super::apply::apply_reconstruction_chain;
use super::consts::BASS_MANAGEMENT_LOG_TARGET;
use super::consts::crossover_timing_refused;
use super::is::is_source_post_route_plugin;
use super::is::is_source_pre_route_plugin;
use super::is::strip_next_splice_breaking_stage;
use super::helpers::embedded_convolution_irs;
use super::helpers::validate_routed_plugin_stage_ownership;
use super::realize::source_pre_route_transfers;
use super::splice_safety::SpliceSafety;
use super::types::RoleSpliceOutcome;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::room_result::ChannelOptimizationResult;
use roomeq_engine::topology::{
    apply_crossover_response_to_curve, complex_sum_mains, compute_flat_loss, curve_has_usable_phase,
};
use roomeq_engine::{
    Curve, bass_management as engine_bass_management, home_cinema as engine_home_cinema, output,
};
use roomeq_model::{BassManagementRoutingGraph, ChannelDspChain, CurveData};
use std::collections::HashMap;

/// Rebuild per-logical-input deployed curves from the final serialized DSP
/// chains and routing graph.
///
/// Workflow-wide safety stages may remove or append correction plugins after
/// topology optimization. The authoritative curves must describe the graph
/// that is actually exported, not that earlier intermediate state.
pub(crate) fn reconstruct_deployed_source_curves(
    channels: &HashMap<String, ChannelDspChain>,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
) -> Result<HashMap<String, Curve>> {
    reconstruct_deployed_source_curves_impl(
        channels,
        fir_coeffs_by_channel,
        graph,
        optimization,
        sample_rate,
        sidecar_dir,
        SpliceSafety::Strict,
    )
}

/// Ungated deployed reconstruction for calibration and diagnostic callers.
/// The returned curves describe the graph, but do not establish splice safety.
/// Acceptance callers use numeric source-specific baseline comparisons.
pub(crate) fn reconstruct_deployed_source_curves_unenforced(
    channels: &HashMap<String, ChannelDspChain>,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
) -> Result<HashMap<String, Curve>> {
    reconstruct_deployed_source_curves_impl(
        channels,
        fir_coeffs_by_channel,
        graph,
        optimization,
        sample_rate,
        sidecar_dir,
        SpliceSafety::Unenforced,
    )
}

/// Return the assessed splices even when strict reconstruction rejects a role.
pub(crate) fn reconstruct_deployed_source_curves_with_evidence(
    channels: &HashMap<String, ChannelDspChain>,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
) -> (
    Result<HashMap<String, Curve>>,
    Vec<roomeq_model::CrossoverCancellationEvidence>,
) {
    let mut evidence = Vec::new();
    let curves = reconstruct_deployed_source_curves_impl(
        channels,
        fir_coeffs_by_channel,
        graph,
        optimization,
        sample_rate,
        sidecar_dir,
        SpliceSafety::Record(&mut evidence),
    );
    evidence.sort_by(|a, b| a.source_channel.cmp(&b.source_channel));
    (curves, evidence)
}

/// Reconstruct deployed routed curves using caller-owned frozen convolution IRs.
///
/// Every serialized convolution plugin is resolved by its exact `ir_file`
/// through `provider`; this route never falls back to a sidecar path or a
/// channel-level single-FIR association. The sample rate must be the explicit
/// DSP playback rate for the saved graph.
///
/// # Errors
/// Returns an error when routed topology, stage ownership, required measured
/// phase, or any referenced convolution resource is unavailable or invalid.
pub fn reconstruct_deployed_source_curves_with_ir_provider<
    P: roomeq_engine::dsp_realization::ConvolutionIrProvider,
>(
    channels: &HashMap<String, ChannelDspChain>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    provider: &mut P,
) -> Result<HashMap<String, Curve>> {
    let mut provider = Some(provider);
    reconstruct_deployed_source_curves_impl_with_provider(
        channels,
        &HashMap::new(),
        graph,
        optimization,
        sample_rate,
        std::path::Path::new("."),
        &mut provider,
        SpliceSafety::Strict,
    )
}

/// Reconstruct deployed curves and strict crossover evidence from frozen IRs.
///
/// This uses the same strict topology and splice assessment as the legacy
/// evidence entrypoint, while resolving FIRs only through `provider`.
///
/// # Errors
/// Returns an error when routed topology, stage ownership, required measured
/// phase, or any referenced convolution resource is unavailable or invalid.
pub fn reconstruct_deployed_source_curves_with_ir_provider_and_evidence<
    P: roomeq_engine::dsp_realization::ConvolutionIrProvider,
>(
    channels: &HashMap<String, ChannelDspChain>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    provider: &mut P,
) -> Result<(
    HashMap<String, Curve>,
    Vec<roomeq_model::CrossoverCancellationEvidence>,
)> {
    let mut provider = Some(provider);
    let mut evidence = Vec::new();
    let curves = reconstruct_deployed_source_curves_impl_with_provider(
        channels,
        &HashMap::new(),
        graph,
        optimization,
        sample_rate,
        std::path::Path::new("."),
        &mut provider,
        SpliceSafety::Record(&mut evidence),
    )?;
    evidence.sort_by(|a, b| a.source_channel.cmp(&b.source_channel));
    Ok((curves, evidence))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn reconstruct_deployed_source_curves_impl(
    channels: &HashMap<String, ChannelDspChain>,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    splice_safety: SpliceSafety<'_>,
) -> Result<HashMap<String, Curve>> {
    let mut provider: Option<&mut roomeq_engine::dsp_realization::NoConvolutionIr> = None;
    reconstruct_deployed_source_curves_impl_with_provider(
        channels,
        fir_coeffs_by_channel,
        graph,
        optimization,
        sample_rate,
        sidecar_dir,
        &mut provider,
        splice_safety,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "explicit provider and splice-safety parameters mirror the deployed reconstruction contract"
)]
pub(super) fn reconstruct_deployed_source_curves_impl_with_provider<
    P: roomeq_engine::dsp_realization::ConvolutionIrProvider,
>(
    channels: &HashMap<String, ChannelDspChain>,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    provider: &mut Option<&mut P>,
    mut splice_safety: SpliceSafety<'_>,
) -> Result<HashMap<String, Curve>> {
    // Stage ownership is part of the emitted routing contract. Fail closed
    // before reconstructing a graph whose untagged correction could belong
    // either before the source split or after a physical output sum.
    validate_routed_plugin_stage_ownership(channels, graph)?;
    let lfe_role = &graph.physical_sub_output;
    let mut common_sub_chain =
        channels
            .get(lfe_role)
            .cloned()
            .ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: format!("missing physical sub chain '{lfe_role}' for reconstruction"),
            })?;
    common_sub_chain.plugins.retain(|plugin| {
        plugin
            .parameters
            .get("room_eq_stage")
            .and_then(serde_json::Value::as_str)
            == Some("post_route")
    });
    // Realize drivers once against their own measurements. The common transfer
    // must not multiply the acoustic array by another electrical driver sum.
    let sub_driver_chains = common_sub_chain.drivers.take();
    let sub_initial: Curve = common_sub_chain
        .initial_curve
        .clone()
        .ok_or_else(|| AutoeqError::InvalidMeasurement {
            message: format!("physical sub chain '{lfe_role}' has no initial curve"),
        })?
        .into();
    let common_sub_curve = apply_reconstruction_chain(
        &common_sub_chain,
        &sub_initial,
        sample_rate,
        sidecar_dir,
        fir_coeffs_by_channel.get(lfe_role).map(Vec::as_slice),
        provider,
    )?;
    let redirected_destinations = graph
        .routes
        .iter()
        .filter(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
        .map(|route| route.destination.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    // Sum and filter on the receiving main's grid. Interpolating a previously
    // summed dB/phase curve across a sub cancellation changes the acoustic model.
    let realize_sub_on_grid = |frequencies: &ndarray::Array1<f64>,
                               provider: &mut Option<&mut P>|
     -> Result<Curve> {
        let input = roomeq_engine::topology::interpolate_bass_response(frequencies, &sub_initial);
        let common_sub_curve = apply_reconstruction_chain(
            &common_sub_chain,
            &input,
            sample_rate,
            sidecar_dir,
            fir_coeffs_by_channel.get(lfe_role).map(Vec::as_slice),
            provider,
        )?;
        Ok(if redirected_destinations.len() > 1 {
            let optimization = optimization.ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: "missing multi-sub optimization metadata for deployed reconstruction"
                    .to_string(),
            })?;
            let drivers =
                sub_driver_chains
                    .as_ref()
                    .ok_or_else(|| AutoeqError::InvalidConfiguration {
                        message: "missing multi-sub driver chains for deployed reconstruction"
                            .to_string(),
                    })?;
            let mut realized_outputs = Vec::with_capacity(drivers.len());
            for driver in drivers {
                let initial = driver.initial_curve.clone().ok_or_else(|| {
                    AutoeqError::InvalidMeasurement {
                        message: format!(
                            "multi-sub driver '{}' has no initial curve for reconstruction",
                            driver.name
                        ),
                    }
                })?;
                let mut curve = roomeq_engine::topology::interpolate_bass_response(
                    &common_sub_curve.freq,
                    &Curve::from(initial),
                );
                let output = optimization
                    .sub_output_results
                    .iter()
                    .find(|output| output.output_role == driver.name)
                    .ok_or_else(|| AutoeqError::InvalidConfiguration {
                        message: format!(
                            "missing multi-sub output settings for driver '{}'",
                            driver.name
                        ),
                    })?;
                let mut filter_chain = common_sub_chain.clone();
                filter_chain.drivers = None;
                filter_chain.plugins = driver
                    .plugins
                    .iter()
                    .filter(|plugin| {
                        (plugin.plugin_type != "gain"
                            || plugin
                                .parameters
                                .get("room_eq_correction_gain")
                                .and_then(|v| v.as_bool())
                                == Some(true))
                            && plugin.plugin_type != "delay"
                            && plugin.plugin_type != "crossover"
                    })
                    .cloned()
                    .collect();
                curve = apply_reconstruction_chain(
                    &filter_chain,
                    &curve,
                    sample_rate,
                    sidecar_dir,
                    None,
                    provider,
                )?;
                curve.spl.mapv_inplace(|level| level + output.gain_db);
                let mut curve = roomeq_engine::topology::apply_delay_and_polarity_to_curve(
                    &curve,
                    output.delay_ms,
                    output.polarity_inverted,
                );
                // Realize each physical driver's low-pass before the sum.
                // Redirected routes omit a second group LP; LFE retains its
                // independent cutoff, exactly as in the exported graph.
                if let Some((frequency, crossover_type)) = output::driver_low_pass(driver) {
                    curve = apply_crossover_response_to_curve(
                        &curve,
                        &crossover_type,
                        frequency,
                        sample_rate,
                        true,
                    );
                }
                realized_outputs.push(curve);
            }
            let output_refs = realized_outputs.iter().collect::<Vec<_>>();
            // The multi-output replay is a coherent sum and needs measured
            // phase on every driver. Genuinely phaseless measurements must
            // fail here with a descriptive error, never a rayon panic.
            if let Some(driver) = drivers
                .iter()
                .zip(output_refs.iter())
                .find_map(|(driver, curve)| (!curve_has_usable_phase(curve)).then_some(driver))
            {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "multi-sub driver '{}' has no usable phase for deployed reconstruction; \
                         coherent replay of {} sub outputs requires measured phase on every driver",
                        driver.name,
                        output_refs.len(),
                    ),
                });
            }
            let mut combined = complex_sum_mains(&output_refs);
            let initial_on_grid = &input;
            combined.spl = &combined.spl + &common_sub_curve.spl - &initial_on_grid.spl;
            if let (Some(combined_phase), Some(common_phase), Some(initial_phase)) = (
                combined.phase.as_mut(),
                common_sub_curve.phase.as_ref(),
                initial_on_grid.phase.as_ref(),
            ) {
                *combined_phase = &*combined_phase + common_phase - initial_phase;
            }
            combined
        } else {
            common_sub_curve.clone()
        })
    };
    let realize_sub_outputs_on_grid = |frequencies: &ndarray::Array1<f64>,
                                       provider: &mut Option<&mut P>|
     -> Result<(HashMap<String, Curve>, Curve)> {
        let single_output_fallback = (graph.physical_sub_outputs.len() <= 1)
            .then(|| realize_sub_on_grid(frequencies, provider))
            .transpose()?;
        let input = roomeq_engine::topology::interpolate_bass_response(frequencies, &sub_initial);
        let common = apply_reconstruction_chain(
            &common_sub_chain,
            &input,
            sample_rate,
            sidecar_dir,
            fir_coeffs_by_channel.get(lfe_role).map(Vec::as_slice),
            provider,
        )?;
        let Some(drivers) = sub_driver_chains.as_ref() else {
            return Ok((HashMap::new(), single_output_fallback.unwrap_or(common)));
        };
        let mut outputs = HashMap::with_capacity(drivers.len());
        for driver in drivers {
            let initial = driver.initial_curve.clone().ok_or_else(|| {
                AutoeqError::InvalidMeasurement {
                    message: format!(
                        "multi-sub driver '{}' has no initial curve for deployed reconstruction",
                        driver.name
                    ),
                }
            })?;
            let mut curve = roomeq_engine::topology::interpolate_bass_response(
                &common.freq,
                &Curve::from(initial),
            );
            let mut filter_chain = common_sub_chain.clone();
            filter_chain.drivers = None;
            filter_chain.plugins = driver
                .plugins
                .iter()
                .filter(|plugin| {
                    (plugin.plugin_type != "gain"
                        || plugin
                            .parameters
                            .get("room_eq_correction_gain")
                            .and_then(|value| value.as_bool())
                            == Some(true))
                        && plugin.plugin_type != "delay"
                        && plugin.plugin_type != "crossover"
                })
                .cloned()
                .collect();
            curve = apply_reconstruction_chain(
                &filter_chain,
                &curve,
                sample_rate,
                sidecar_dir,
                None,
                provider,
            )?;
            if let Some((frequency, crossover_type)) = output::driver_low_pass(driver) {
                curve = apply_crossover_response_to_curve(
                    &curve,
                    &crossover_type,
                    frequency,
                    sample_rate,
                    true,
                );
            }
            if !curve_has_usable_phase(&curve) {
                return Err(AutoeqError::InvalidMeasurement {
                    message: format!(
                        "multi-sub driver '{}' has no usable phase for deployed reconstruction",
                        driver.name
                    ),
                });
            }
            // The common post-route transfer belongs to every physical
            // output, but route gain/delay/polarity remain owned by the
            // matrix edge and are applied by the replay function below.
            curve.spl = &curve.spl + &common.spl - &input.spl;
            if let (Some(phase), Some(common_phase), Some(input_phase)) = (
                curve.phase.as_mut(),
                common.phase.as_ref(),
                input.phase.as_ref(),
            ) {
                *phase = &*phase + common_phase - input_phase;
            }
            outputs.insert(driver.name.clone(), curve);
        }
        Ok((outputs, single_output_fallback.unwrap_or(common)))
    };
    let source_roles = graph
        .routes
        .iter()
        .filter(|route| {
            matches!(
                route.route_kind.as_str(),
                "redirected_bass_lowpass_to_sub" | "lfe_lowpass_to_sub"
            )
        })
        .map(|route| route.source_channel.clone())
        .collect::<std::collections::BTreeSet<_>>();
    source_roles
        .into_iter()
        .map(|role| {
            let main_curve = if role == *lfe_role
            || engine_home_cinema::role_for_channel(&role)
                == roomeq_model::HomeCinemaRole::Lfe
        {
                None
            } else {
                let chain =
                    channels
                        .get(&role)
                        .ok_or_else(|| AutoeqError::InvalidConfiguration {
                            message: format!("missing main channel chain '{role}'"),
                        })?;
                let initial: Curve = chain
                    .initial_curve
                    .clone()
                    .ok_or_else(|| AutoeqError::InvalidMeasurement {
                        message: format!("main channel '{role}' has no initial curve"),
                    })?
                    .into();
                // The physical routing contract places source `pre_route`
                // processing before the route matrix and output `post_route`
                // processing after it. A main channel's correction EQ is
                // output-owned: realize the direct high-pass branch first,
                // then apply only its output stage before summing redirected
                // bass below.
                let main_routes: Vec<_> = graph.routes.iter().filter(|route| {
                    route.source_channel == role
                        && route.destination == role
                }).collect();
                let mut branches = Vec::with_capacity(main_routes.len().max(1));
                for main_route in main_routes.iter().copied().map(Some).chain(
                    main_routes.is_empty().then_some(None)
                ) {
                    let mut main_route_chain = chain.clone();
                    main_route_chain.plugins.retain(|plugin| {
                        is_source_pre_route_plugin(plugin)
                            || (main_route.is_none() && plugin
                                .parameters
                                .get("room_eq_stage")
                                .and_then(serde_json::Value::as_str)
                                == Some("route_owned"))
                    });
                    if let Some(route) = main_route {
                        main_route_chain.plugins.push(output::create_gain_plugin_with_invert(
                            route.gain_db,
                            route.polarity_inverted,
                        ));
                        if let Some(frequency) = route.high_pass_hz.or(route.low_pass_hz) {
                            main_route_chain.plugins.push(output::create_crossover_plugin(
                                &route.crossover_type,
                                frequency,
                                if route.high_pass_hz.is_some() { "high" } else { "low" },
                            ));
                        }
                        if route.delay_ms != 0.0 {
                            main_route_chain.plugins.push(output::create_delay_plugin(route.delay_ms));
                        }
                    }
                    branches.push(apply_reconstruction_chain(
                        &main_route_chain,
                        &initial,
                        sample_rate,
                        sidecar_dir,
                        fir_coeffs_by_channel.get(&role).map(Vec::as_slice),
                        provider,
                    )?);
                }
                let direct_main = if branches.len() == 1 {
                    branches.pop().expect("one main branch")
                } else {
                    if branches.iter().any(|curve| !curve_has_usable_phase(curve)) {
                        return Err(AutoeqError::InvalidMeasurement {
                            message: format!("main channel '{role}' needs phase to sum physical routes"),
                        });
                    }
                    complex_sum_mains(&branches.iter().collect::<Vec<_>>())
                };
                let mut main_output_chain = chain.clone();
                main_output_chain
                    .plugins
                    .retain(is_source_post_route_plugin);
                Some(apply_reconstruction_chain(
                    &main_output_chain,
                    &direct_main,
                    sample_rate,
                    sidecar_dir,
                    fir_coeffs_by_channel.get(&role).map(Vec::as_slice),
                    provider,
                )?)
            };
            let frequencies = main_curve.as_ref().map(|main| &main.freq).unwrap_or(&common_sub_curve.freq);
            let (sub_output_curves, routed_common_sub_curve) =
                realize_sub_outputs_on_grid(frequencies, provider)?;
            let source_transfers = source_pre_route_transfers(
                channels, fir_coeffs_by_channel, [role.clone()], &routed_common_sub_curve,
                sample_rate, sidecar_dir, provider,
            )?;
            let bass = engine_bass_management::predict_bass_source_curve_from_output_routes(
                &routed_common_sub_curve,
                &sub_output_curves,
                &routed_common_sub_curve,
                source_transfers.get(&role),
                graph,
                &role,
                sample_rate,
            )
            .ok_or_else(|| AutoeqError::InvalidMeasurement {
                message: format!("could not reconstruct routed bass branch '{role}'"),
            })?;
            let deployed = main_curve
                .as_ref()
                .map(|main| complex_sum_mains(&[main, &bass]))
                .unwrap_or_else(|| bass.clone());
            if let Some(main) = main_curve.as_ref() && splice_safety.enforces(&role) {
                let crossover_lookup = graph
                    .routes
                    .iter()
                    .find(|route| {
                        route.source_channel == role
                            && route.route_kind == "redirected_bass_lowpass_to_sub"
                    })
                    .and_then(|route| route.low_pass_hz)
                    .or_else(|| graph.routes.iter().find(|route| route.source_channel == role && route.route_kind == "main_highpass_to_self").and_then(|route| route.high_pass_hz));
                let assessed: std::result::Result<
                    (f64, roomeq_model::CrossoverCancellationEvidence),
                    AutoeqError,
                > = (|| {
                    let crossover_hz = crossover_lookup.ok_or_else(|| {
                        AutoeqError::InvalidConfiguration {
                            message: format!("missing routed crossover frequency for '{role}'"),
                        }
                    })?;
                    let main_on_deployed_grid =
                        autoeq_core::curve_transforms::interpolate_log_space(&deployed.freq, main);
                    let bass_on_deployed_grid =
                        autoeq_core::curve_transforms::interpolate_log_space(&deployed.freq, &bass);
                    let reconstructed =
                        complex_sum_mains(&[&main_on_deployed_grid, &bass_on_deployed_grid]);
                    let cancellation =
                        roomeq_engine::topology::assess_crossover_cancellation(
                            &role,
                            &main_on_deployed_grid,
                            &bass_on_deployed_grid,
                            &reconstructed,
                            crossover_hz,
                            optimization.and_then(|o| o.crossover_cancellation.as_ref()),
                        )
                            .ok_or_else(|| AutoeqError::InvalidMeasurement {
                                message: format!("mismatched crossover reconstruction grid for '{role}'"),
                            })?;
                    Ok((crossover_hz, cancellation))
                })();
                // Collect mode records every role (computed or hard-failed)
                // without aborting its siblings; all other modes keep their
                // exact first-failure behavior.
                if let SpliceSafety::Collect(outcomes) = &mut splice_safety {
                    outcomes.push(RoleSpliceOutcome {
                        role: role.clone(),
                        assessed: assessed
                            .map(|(_, cancellation)| cancellation)
                            .map_err(|error| error.to_string()),
                    });
                } else {
                    let (crossover_hz, cancellation) = assessed?;
                    let underfill_db = cancellation.final_db;
                    let worst_frequency_hz = cancellation.final_worst_frequency_hz;
                    let rejection = (!cancellation.accepted).then(|| AutoeqError::OptimizationFailed {
                        message: format!(
                                "final routed crossover underfill for '{role}' is \
                                 {underfill_db:.3} dB at {worst_frequency_hz:.1} Hz (crossover {crossover_hz:.1} Hz; limit {:.1} dB; baseline {:?} dB; improvement {:?} dB required >0.05 dB; {})",
                                cancellation.limit_db, cancellation.baseline_db, cancellation.improvement_db, cancellation.reason
                            ),
                    });
                    if cancellation.reason == "improved_residual_cancellation" {
                        log::warn!(target: BASS_MANAGEMENT_LOG_TARGET, "Crossover cancellation for '{role}' accepted as improved residual: baseline={:?} dB, final={underfill_db:.3} dB, limit={:.3} dB", cancellation.baseline_db, cancellation.limit_db);
                    }
                    if let SpliceSafety::Record(evidence) = &mut splice_safety {
                        evidence.push(cancellation);
                    }
                    if let Some(error) = rejection {
                        return Err(error);
                    }
                }
            if let Some(crossover_hz) = crossover_lookup
                && let Some(target) = channels
                    .get(&role)
                    .and_then(|chain| chain.target_curve.clone())
                    .map(Curve::from)
                && let Some(target_underfill_db) =
                    roomeq_engine::topology::bass_management_max_underfill_db_with_target(
                        Some(&deployed),
                        Some(&target),
                        crossover_hz,
                    )
                && !roomeq_engine::topology::bass_management_underfill_is_acceptable(
                    target_underfill_db,
                )
            {
                // Target mismatch is a correction-quality limitation, not a
                // routing-safety failure. Deep measured room nulls can remain
                // after bounded EQ even when the main/sub crossover sums
                // safely. Keep the truthful deployed curve and surface the
                // residual instead of suppressing the complete DSP artifact.
                log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                    "  Final routed target underfill for '{}' is {:.3} dB at {:.1} Hz (quality target {:.1} dB)",
                    role,
                    target_underfill_db,
                    crossover_hz,
                    roomeq_engine::topology::MAX_ACCEPTED_CROSSOVER_UNDERFILL_DB,
                );
            }
        }
            Ok((role, deployed))
        })
        .collect()
}

/// Read-only snapshot using the same baseline policy as final replay.
/// Publish residual advisories only after every source has passed.
pub(crate) fn reconstruct_deployed_snapshot_best_effort(
    channels: &HashMap<String, ChannelDspChain>,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    degraded: &mut Vec<String>,
) -> Result<HashMap<String, Curve>> {
    let (curves, evidence) = reconstruct_deployed_source_curves_with_evidence(
        channels,
        fir_coeffs_by_channel,
        graph,
        optimization,
        sample_rate,
        sidecar_dir,
    );
    let curves = curves?;
    degraded.extend(
        evidence
            .iter()
            .filter(|e| e.reason == "improved_residual_cancellation")
            .map(|e| format!("{}:improved_residual_cancellation", e.source_channel)),
    );
    Ok(curves)
}

/// Replay every mains splice, reverting offending post-route FIR/EQ stages.
///
/// Improved residuals require numeric baseline evidence at every stage.
/// Failure without removable correction is an error, regardless of old advisories.
#[allow(clippy::too_many_arguments)]
pub(crate) fn replay_until_splice_safe(
    channel_chains: &mut HashMap<String, ChannelDspChain>,
    channel_results: &mut HashMap<String, ChannelOptimizationResult>,
    splice_reverted: &mut Vec<String>,
    fir_coeffs_by_channel: &HashMap<String, Vec<f64>>,
    graph: &BassManagementRoutingGraph,
    optimization: Option<&engine_home_cinema::BassManagementOptimizationReport>,
    sample_rate: f64,
    sidecar_dir: &std::path::Path,
    role_crossover_hz: &dyn Fn(&str) -> f64,
    sub_role: &str,
    sub_min_score: f64,
    bass_route_upper_hz: f64,
    max_freq: f64,
) -> Result<HashMap<String, Curve>> {
    if crossover_timing_refused(optimization) {
        // Uncalibrated main/sub phase makes every coherent splice verdict
        // arbitrary. Never strip correction stages on such verdicts; the
        // final selection records the skipped assessment explicitly.
        return reconstruct_deployed_source_curves_unenforced(
            channel_chains,
            fir_coeffs_by_channel,
            graph,
            optimization,
            sample_rate,
            sidecar_dir,
        );
    }
    loop {
        let (replay, cancellation_evidence) = reconstruct_deployed_source_curves_with_evidence(
            channel_chains,
            fir_coeffs_by_channel,
            graph,
            optimization,
            sample_rate,
            sidecar_dir,
        );
        let error = match replay {
            Ok(curves) => {
                splice_reverted.extend(
                    cancellation_evidence
                        .iter()
                        .filter(|e| e.reason == "improved_residual_cancellation")
                        .map(|e| format!("{}:improved_residual_cancellation", e.source_channel)),
                );

                return Ok(curves);
            }
            Err(error) => error,
        };
        let Some(rejected) = cancellation_evidence
            .into_iter()
            .find(|splice| !splice.accepted)
        else {
            return Err(error);
        };
        let role = rejected.source_channel;
        let Some(chain) = channel_chains.get_mut(&role) else {
            return Err(error);
        };
        let Some(stage) = strip_next_splice_breaking_stage(chain) else {
            return Err(error);
        };
        log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
            "  Final routed replay for '{role}' cancels at the crossover; reverting {stage} and replaying: {error}"
        );
        let initial: Curve = chain
            .initial_curve
            .clone()
            .ok_or_else(|| AutoeqError::InvalidMeasurement {
                message: format!("channel '{role}' has no initial curve for splice revert"),
            })?
            .into();
        let embedded_irs = embedded_convolution_irs(
            &chain.plugins,
            fir_coeffs_by_channel.get(&role).map(Vec::as_slice),
        )?;
        let realized = crate::ctc::apply_channel_dsp_chain_to_curve_with_embedded_irs(
            chain,
            &initial,
            sample_rate,
            sidecar_dir,
            &embedded_irs,
        )?;
        let realized_data: CurveData = (&realized).into();
        chain.eq_response = chain
            .initial_curve
            .as_ref()
            .map(|initial| output::compute_eq_response(initial, &realized_data));
        chain.final_curve = Some(realized_data);
        if let Some(channel_result) = channel_results.get_mut(&role) {
            channel_result.final_curve = realized.clone();
            if stage == "fir" {
                channel_result.fir_coeffs = None;
            } else {
                channel_result.biquads.clear();
            }
            channel_result.post_score = if role == sub_role {
                compute_flat_loss(&realized, sub_min_score, bass_route_upper_hz)
            } else {
                compute_flat_loss(&realized, role_crossover_hz(&role), max_freq)
            };
        }
        splice_reverted.push(format!("{role}:{stage}"));
    }
}
