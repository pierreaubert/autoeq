//! Stage 1 (Level Alignment) and Stage 2 (Pre-EQ) for home-cinema with subwoofer.

use super::super::bass_management::*;
use super::super::run::run_channel_via_generic_path_with_frequency_samples;
use super::super::types::WorkflowAssembly;
use super::super::workflow::workflow_stage_event;
use super::consts::BASS_MANAGEMENT_LOG_TARGET;
use super::main::{main_level_alignment_band, main_preeq_lower_bound};
use super::helpers::embedded_convolution_irs;
use super::realize::{realize_plugins_on_curve, realize_source_pre_route_transfer};
use super::stage::{stage_main_correction_plugins, stage_sub_correction_plugins};
use log::info;
use rayon::prelude::*;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::topology::{align_channels_to_lowest, mark_plugin_stage};
use roomeq_engine::{Curve, OptimizerRunEvidence, PipelineStepId, PipelineStepStatus, output};
use roomeq_model::{CurveData, MeasurementSource, PluginConfigWrapper, RoomConfig, SystemConfig};
use std::collections::HashMap;

pub(super) struct HomeCinemaPreEqRequest<'a, 'cfg, 'p, 's> {
    pub config: &'a RoomConfig,
    pub sys: &'a SystemConfig,
    pub main_roles: &'a [String],
    pub sub_role: &'a str,
    pub curves: &'a HashMap<String, Curve>,
    pub sub_preprocess: &'a SubPreprocessResult,
    pub post_eq_resources: &'a roomeq_engine::eq::EqResources,
    pub max_xo: f64,
    pub est_xo: f64,
    pub sample_rate: f64,
    pub output_dir: &'a std::path::Path,
    pub assembly: &'a mut WorkflowAssembly<'cfg, 'p, 's>,
    pub total_channels: usize,
}

pub(super) struct HomeCinemaPreEqOutput {
    pub main_alignment_band: (f64, f64),
    pub gains: HashMap<String, f64>,
    pub aligned_curves: HashMap<String, Curve>,
    pub pre_eq_plugins: HashMap<String, Vec<PluginConfigWrapper>>,
    pub pre_eq_fir_coeffs: HashMap<String, Vec<f64>>,
    pub pre_eq_target_curves: HashMap<String, CurveData>,
    pub pre_eq_initial_curves: HashMap<String, Curve>,
    pub main_conditioning:
        HashMap<String, roomeq_engine::channel_measurements::MeasurementConditioningReceipt>,
    pub fir_output_alignment: Option<Vec<(String, f64)>>,
    pub optimizer_evidence_by_channel: HashMap<String, Vec<OptimizerRunEvidence>>,
    pub multi_seat_rejections: HashMap<String, Vec<String>>,
    pub aligned_pre_eq_curves: HashMap<String, Curve>,
    pub optimizer_pre_eq_curves: HashMap<String, Curve>,
    pub optimizer_source_pre_route_transfers: HashMap<String, Curve>,
}

pub(super) fn run_level_align_and_pre_eq(
    req: HomeCinemaPreEqRequest<'_, '_, '_, '_>,
) -> Result<HomeCinemaPreEqOutput> {
    let HomeCinemaPreEqRequest {
        config,
        sys,
        main_roles,
        sub_role,
        curves,
        sub_preprocess,
        post_eq_resources,
        max_xo,
        est_xo,
        sample_rate,
        output_dir,
        assembly,
        total_channels,
    } = req;
    let sub_role = sub_role.to_string();
    // 1. Level alignment
    let mut ranges = HashMap::new();
    let main_alignment_band = main_level_alignment_band(curves, main_roles, max_xo)?;
    for role in main_roles {
        ranges.insert(role.clone(), main_alignment_band);
    }
    let sub_min_align = config.optimizer.min_freq.max(20.0);
    ranges.insert(sub_role.clone(), (sub_min_align, max_xo));

    let gains = align_channels_to_lowest(curves, &ranges);

    let mut aligned_curves = HashMap::new();
    for (role, curve) in curves {
        let mut c = curve.clone();
        let g = *gains.get(role).unwrap_or(&0.0);
        for s in c.spl.iter_mut() {
            *s += g;
        }
        aligned_curves.insert(role.clone(), c);
    }

    // 2. Pre-EQ
    let mut pre_eq_plugins: HashMap<String, Vec<PluginConfigWrapper>> = HashMap::new();
    let mut pre_eq_fir_coeffs: HashMap<String, Vec<f64>> = HashMap::new();
    // Freeze the main target's grid and physical level before mode-specific
    // correction. A target fitted to the corrected route sum would hide
    // broadband loss and make cross-mode comparisons use different references.
    let mut pre_eq_target_curves: HashMap<String, CurveData> = main_roles
        .iter()
        .map(|role| {
            let measurement =
                aligned_curves
                    .get(role)
                    .ok_or_else(|| AutoeqError::InvalidMeasurement {
                        message: format!("missing raw main target reference for '{role}'"),
                    })?;
            let mut target = roomeq_engine::fir::prepared_fir_target_curve(
                measurement,
                config.optimizer.active_correction_band(),
                post_eq_resources,
            );
            roomeq_engine::fir::apply_neutral_target_tilt(
                &mut target,
                measurement,
                &config.optimizer,
                role,
            );
            Ok((role.clone(), (&target).into()))
        })
        .collect::<Result<_>>()?;
    let mut pre_eq_initial_curves: HashMap<String, Curve> = HashMap::new();
    let mut main_conditioning = HashMap::new();
    let mut optimizer_evidence_by_channel: HashMap<String, Vec<OptimizerRunEvidence>> =
        HashMap::new();
    let mut multi_seat_rejections: HashMap<String, Vec<String>> = HashMap::new();

    let max_iterations = config.optimizer.max_iter;
    let progress_factory = assembly.progress_factory;
    let probe_arrival_overrides = assembly.probe_arrival_overrides;
    let frequency_samples = assembly.frequency_samples;
    let (pre_eq_outputs, sub_pre_eq_output) = rayon::join(
        || {
            main_roles
                .par_iter()
                .enumerate()
                .map(|(channel_index, role)| {
                    let source = resolve_single_source(role, config, sys)?;
                    let mut per_config = config.clone();
                    let (main_min, overlaps) = main_preeq_lower_bound(
                        per_config.optimizer.min_freq,
                        est_xo,
                        per_config.optimizer.max_freq,
                    );
                    if overlaps {
                        per_config.optimizer.min_freq = main_min;
                    } else {
                        log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                            "  Main Pre-EQ crossover lower bound {:.1} Hz does not overlap configured optimization band [{:.1}, {:.1}] Hz; retaining the configured band",
                            est_xo,
                            per_config.optimizer.min_freq,
                            per_config.optimizer.max_freq
                        );
                    }
                    info!(target: BASS_MANAGEMENT_LOG_TARGET,
                        "  Pre-EQ via generic path for '{}' (min_freq={:.1} Hz)",
                        role, per_config.optimizer.min_freq
                    );
                    let (chain, ch_result, _pre, _post, _fir, multiseat_rejection) =
                        run_channel_via_generic_path_with_frequency_samples(
                            role,
                            source,
                            &per_config,
                            0.0,
                            sample_rate,
                            output_dir,
                            &progress_factory,
                            channel_index,
                            total_channels,
                            max_iterations,
                            probe_arrival_overrides,
                            frequency_samples,
                        )?;
                    Ok((role.clone(), chain, ch_result, multiseat_rejection))
                })
                .collect::<Result<Vec<_>>>()
        },
        || {
            let sub_source = match &sub_preprocess.shared_eq_seats {
                Some(seats) => MeasurementSource::InMemoryMultiple(seats.clone()),
                None => MeasurementSource::InMemory(sub_preprocess.combined_curve.clone()),
            };
            let mut sub_config = config.clone();
            if sub_preprocess.common_eq_complete {
                // The dedicated engine already applied the configured spatial
                // PEQ/global-EQ policy. Keep its IIR result, but realize a
                // requested residual FIR before crossover search, not in the
                // generic post-workflow upgrade after routes have been chosen.
                sub_config.optimizer.num_filters = 0;
                sub_config.optimizer.processing_mode = if matches!(
                    config.optimizer.processing_mode,
                    roomeq_model::ProcessingMode::PhaseLinear
                        | roomeq_model::ProcessingMode::Hybrid
                ) {
                    // A main's high/low hybrid split is not a subwoofer band.
                    // The completed shared IIR leaves only its residual FIR.
                    sub_config.optimizer.mixed_config = None;
                    roomeq_model::ProcessingMode::PhaseLinear
                } else {
                    roomeq_model::ProcessingMode::LowLatency
                };
                sub_config.optimizer.phase_correction = None;
            }
            if max_xo > sub_config.optimizer.min_freq {
                sub_config.optimizer.max_freq = sub_config.optimizer.max_freq.min(max_xo);
            } else {
                log::warn!(target: BASS_MANAGEMENT_LOG_TARGET,
                    "  Sub Pre-EQ crossover upper bound {:.1} Hz does not overlap configured optimization band [{:.1}, {:.1}] Hz; retaining the configured band",
                    max_xo,
                    sub_config.optimizer.min_freq,
                    sub_config.optimizer.max_freq
                );
            }
            info!(target: BASS_MANAGEMENT_LOG_TARGET,
                "  Pre-EQ via generic path for '{}' (max_freq={:.1} Hz)",
                sub_role, max_xo
            );
            let (chain, ch_result, _pre, _post, _fir, multiseat_rejection) =
                run_channel_via_generic_path_with_frequency_samples(
                    &sub_role,
                    &sub_source,
                    &sub_config,
                    0.0,
                    sample_rate,
                    output_dir,
                    &progress_factory,
                    main_roles.len(),
                    total_channels,
                    max_iterations,
                    probe_arrival_overrides,
                    frequency_samples,
                )?;
            Ok::<_, AutoeqError>((chain, ch_result, multiseat_rejection))
        },
    );
    for (role, chain, ch_result, multiseat_rejection) in pre_eq_outputs? {
        if let Some(advisories) = multiseat_rejection {
            multi_seat_rejections.insert(role.clone(), advisories);
        }
        if let Some(fir_coeffs) = ch_result.fir_coeffs.clone() {
            pre_eq_fir_coeffs.insert(role.clone(), fir_coeffs);
        }
        pre_eq_plugins.insert(role.clone(), stage_main_correction_plugins(chain.plugins));
        // The EQ solve uses every configured seat, but physical route timing
        // must use one synchronous complex capture. Its magnitude-only
        // multi-seat summary is not a measured transfer function.
        let source = resolve_single_source(&role, config, sys)?;
        let primary_seat = config
            .optimizer
            .multi_seat
            .as_ref()
            .map(|seat| seat.primary_seat)
            .unwrap_or(0);
        let primary = crate::measurement::load_primary_source_with_conditioning(
            source,
            primary_seat,
            assembly.frequency_samples,
        )
        .map_err(|error| AutoeqError::InvalidMeasurement {
            message: error.to_string(),
        })?;
        main_conditioning.insert(role.clone(), primary.conditioning_receipt()?);
        pre_eq_initial_curves.insert(role.clone(), primary.representative().clone());
        optimizer_evidence_by_channel.insert(role.clone(), ch_result.optimizer_evidence);
    }

    // Main and sub Pre-EQ are independent after level alignment. Both branches
    // join before crossover selection and bass-management routing.
    {
        let (chain, ch_result, multiseat_rejection) = sub_pre_eq_output?;
        if let Some(advisories) = multiseat_rejection {
            multi_seat_rejections.insert(sub_role.clone(), advisories);
        }
        pre_eq_plugins.insert(
            sub_role.clone(),
            stage_sub_correction_plugins(chain.plugins),
        );
        if let Some(target) = chain.target_curve {
            pre_eq_target_curves.insert(sub_role.clone(), target);
        }
        if let Some(fir_coeffs) = ch_result.fir_coeffs.clone() {
            pre_eq_fir_coeffs.insert(sub_role.clone(), fir_coeffs);
        }
        // Spatial EQ inputs must not replace routing's complex representative.
        pre_eq_initial_curves.insert(
            sub_role.clone(),
            if sub_preprocess.shared_eq_seats.is_some() {
                sub_preprocess.combined_curve.clone()
            } else {
                ch_result.initial_curve
            },
        );
        let mut sub_evidence = sub_preprocess.optimizer_evidence.clone();
        sub_evidence.extend(ch_result.optimizer_evidence);
        optimizer_evidence_by_channel.insert(sub_role.clone(), sub_evidence);
    }
    let fir_output_alignment = super::fir_latency::align(&mut pre_eq_plugins, sample_rate);
    workflow_stage_event(
        &mut assembly.stage_callback,
        PipelineStepId::GenericChannelOptimization,
        PipelineStepStatus::Completed,
        "Optimized home-cinema channels",
        0.90,
    )?;
    workflow_stage_event(
        &mut assembly.stage_callback,
        PipelineStepId::TopologyWorkflowExecution,
        PipelineStepStatus::InProgress,
        "Optimizing bass-management crossover and routing",
        0.91,
    )?;

    // Include every native sub frequency before realizing main filters. The
    // receiving main retains its full measured span, even for a short sub file.
    let bass_samples = sub_preprocess
        .drivers
        .as_ref()
        .map(|drivers| {
            drivers
                .iter()
                .filter_map(|driver| driver.initial_curve.as_ref())
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec![&sub_preprocess.combined_curve]);
    for role in main_roles {
        let initial = &pre_eq_initial_curves[role];
        let grid =
            roomeq_engine::topology::bass_management_measurement_grid(initial, &bass_samples);
        let expanded = crate::measurement::resample_primary_with_conditioning(
            initial,
            &grid,
            main_conditioning
                .get_mut(role)
                .expect("main preparation recorded above"),
        )
        .map_err(|error| AutoeqError::InvalidMeasurement {
            message: error.to_string(),
        })?;
        pre_eq_initial_curves.insert(role.clone(), expanded);
        if let Some(aligned) = aligned_curves.get_mut(role) {
            *aligned = autoeq_core::interpolate_log_space(&grid, aligned);
        }
    }

    let mut aligned_pre_eq_curves: HashMap<String, Curve> = HashMap::new();
    for role in main_roles {
        let mut plugins = pre_eq_plugins.get(role).cloned().unwrap_or_default();
        let align_gain = *gains.get(role).unwrap_or(&0.0);
        if align_gain.abs() > 0.01 {
            plugins.insert(
                0,
                mark_plugin_stage(output::create_gain_plugin(align_gain), "pre_route"),
            );
        }
        let embedded_irs =
            embedded_convolution_irs(&plugins, pre_eq_fir_coeffs.get(role).map(Vec::as_slice))?;
        let realized = realize_plugins_on_curve(
            role,
            plugins,
            &pre_eq_initial_curves[role],
            sample_rate,
            output_dir,
            &embedded_irs,
        )?;
        aligned_pre_eq_curves.insert(role.clone(), realized);
    }
    // Bass-route optimization models the physical sub output shared by every
    // redirected main. The LFE logical-input alignment gain is applied only on
    // the LFE pre-route path and must not be folded into this common transfer.
    let sub_plugins = pre_eq_plugins.get(&sub_role).cloned().unwrap_or_default();
    let sub_embedded_irs = embedded_convolution_irs(
        &sub_plugins,
        pre_eq_fir_coeffs.get(&sub_role).map(Vec::as_slice),
    )?;
    let realized_sub = realize_plugins_on_curve(
        &sub_role,
        sub_plugins,
        &pre_eq_initial_curves[&sub_role],
        sample_rate,
        output_dir,
        &sub_embedded_irs,
    )?;
    aligned_pre_eq_curves.insert(sub_role.clone(), realized_sub);

    // Interpolate residual acoustic phase, not aliased rotations from a long
    // FIR scheduling delay common to every output. Emitted/replayed curves
    // retain the complete delay; only relative-phase optimization uses this gauge.
    let optimizer_pre_eq_curves =
        super::fir_latency::optimizer_curves(&aligned_pre_eq_curves, &pre_eq_plugins, sample_rate)
            .unwrap_or_else(|| aligned_pre_eq_curves.clone());

    let optimizer_source_pre_route_transfers = main_roles
        .iter()
        .map(|role| {
            let mut plugins = pre_eq_plugins.get(role).cloned().unwrap_or_default();
            let align_gain = *gains.get(role).unwrap_or(&0.0);
            if align_gain.abs() > 0.01 {
                plugins.insert(
                    0,
                    mark_plugin_stage(output::create_gain_plugin(align_gain), "pre_route"),
                );
            }
            let embedded_irs =
                embedded_convolution_irs(&plugins, pre_eq_fir_coeffs.get(role).map(Vec::as_slice))?;
            let transfer = realize_source_pre_route_transfer(
                role,
                plugins,
                &aligned_pre_eq_curves[&sub_role],
                sample_rate,
                output_dir,
                &embedded_irs,
            )?;
            Ok::<_, AutoeqError>((role.clone(), transfer))
        })
        .collect::<Result<HashMap<_, _>>>()?;

    Ok(HomeCinemaPreEqOutput {
        main_alignment_band,
        gains,
        aligned_curves,
        pre_eq_plugins,
        pre_eq_fir_coeffs,
        pre_eq_target_curves,
        pre_eq_initial_curves,
        main_conditioning,
        fir_output_alignment,
        optimizer_evidence_by_channel,
        multi_seat_rejections,
        aligned_pre_eq_curves,
        optimizer_pre_eq_curves,
        optimizer_source_pre_route_transfers,
    })
}
