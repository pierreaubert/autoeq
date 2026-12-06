use super::types::WorkflowProgressCallback;
use super::types::WorkflowProgressCallbackFactory;
use super::workflow::workflow_progress_callback;
use super::workflow::workflow_progress_stopped;
use crate::eq;
use log::warn;
#[cfg(test)]
use math_audio_iir_fir::Biquad;
use roomeq_engine::Curve;
use roomeq_engine::error::{AutoeqError, Result};
use roomeq_engine::output;
use roomeq_engine::room_result::ChannelOptimizationResult;
use roomeq_model::{
    ChannelDspChain, MeasurementSource, OptimizerConfig, RoomConfig, TargetCurveConfig,
};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Run a Post-EQ pass with optional per-iteration progress feedback.
///
/// The bass-management workflows run `eq::optimize_channel_eq` once for
/// each role (L, R, sub) after the per-channel Pre-EQ has finished. Each
/// pass is a full DE run that can take several seconds, so the workflow
/// hands it a callback derived from the same `WorkflowProgressCallback`
/// factory that drives Pre-EQ iteration reporting. The UI ends up
/// receiving the same iteration / loss / EPA stream during Post-EQ that
/// it gets during Pre-EQ — without it the progress bar appears frozen
/// for the duration of each pass.
pub(crate) fn run_post_eq(
    curve: &Curve,
    opt_config: &OptimizerConfig,
    target: Option<&TargetCurveConfig>,
    sample_rate: f64,
    progress: Option<WorkflowProgressCallback>,
) -> Result<eq::EqOptimizationResult> {
    let data_min_freq = curve.freq.first().copied().unwrap_or(f64::INFINITY);
    let data_max_freq = curve.freq.last().copied().unwrap_or(f64::NEG_INFINITY);
    let effective_min_freq = opt_config.min_freq.max(data_min_freq);
    let effective_max_freq = opt_config.max_freq.min(data_max_freq);
    if !effective_min_freq.is_finite()
        || !effective_max_freq.is_finite()
        || effective_min_freq >= effective_max_freq
    {
        warn!(
            "Skipping Post-EQ: empty frequency band after intersecting configured [{:.1}, {:.1}] Hz with measurement [{:.1}, {:.1}] Hz",
            opt_config.min_freq, opt_config.max_freq, data_min_freq, data_max_freq
        );
        return Ok(eq::EqOptimizationResult {
            filters: Vec::new(),
            loss: 0.0,
            optimizer_evidence: Vec::new(),
            audibility_veto: Vec::new(),
            veto_adjudication: None,
            search_checkpoints: Vec::new(),
        });
    }

    let result = if let Some(WorkflowProgressCallback { callback, stopped }) = progress {
        let res = eq::optimize_channel_eq_with_callback_detailed(
            curve,
            opt_config,
            target,
            sample_rate,
            callback,
        );
        workflow_progress_stopped(&Some(stopped), "Post-EQ")?;
        res
    } else {
        eq::optimize_channel_eq_detailed(curve, opt_config, target, sample_rate)
    };
    result.map_err(|e| AutoeqError::OptimizationFailed {
        message: e.to_string(),
    })
}

/// Optimize one common pre-route correction against the routed training seats.
///
/// The input curves are coherent, fixed-route responses for training seats.
/// Held-out seats are deliberately not accepted by this helper; they remain
/// part of the caller's independent acceptance pass.
pub(crate) fn run_routed_training_post_eq(
    _role: &str,
    curves: &[Curve],
    opt_config: &OptimizerConfig,
    target: Option<&TargetCurveConfig>,
    sample_rate: f64,
    progress: Option<WorkflowProgressCallback>,
) -> Result<eq::EqOptimizationResult> {
    if curves.is_empty() {
        return Err(AutoeqError::OptimizationFailed {
            message: "routed training Post-EQ has no training-seat curves".into(),
        });
    }
    let data_min_freq = curves
        .iter()
        .map(|curve| curve.freq.first().copied().unwrap_or(f64::INFINITY))
        .fold(f64::NEG_INFINITY, f64::max);
    let data_max_freq = curves
        .iter()
        .map(|curve| curve.freq.last().copied().unwrap_or(f64::NEG_INFINITY))
        .fold(f64::INFINITY, f64::min);
    let effective_min_freq = opt_config.min_freq.max(data_min_freq);
    let effective_max_freq = opt_config.max_freq.min(data_max_freq);
    if !effective_min_freq.is_finite()
        || !effective_max_freq.is_finite()
        || effective_min_freq >= effective_max_freq
    {
        warn!(
            "Skipping routed Post-EQ: empty frequency band after intersecting configured [{:.1}, {:.1}] Hz with common training support [{:.1}, {:.1}] Hz",
            opt_config.min_freq, opt_config.max_freq, data_min_freq, data_max_freq
        );
        return Ok(eq::EqOptimizationResult {
            filters: Vec::new(),
            loss: 0.0,
            optimizer_evidence: Vec::new(),
            audibility_veto: Vec::new(),
            veto_adjudication: None,
            search_checkpoints: Vec::new(),
        });
    }

    let (callback, stopped) = progress
        .map(|state| (Some(state.callback), Some(state.stopped)))
        .unwrap_or((None, None));
    let result = eq::optimize_channel_eq_multi_for_routed_training_detailed(
        curves,
        opt_config,
        &opt_config.multi_measurement.clone().unwrap_or_default(),
        target,
        sample_rate,
        callback,
    );
    workflow_progress_stopped(&stopped, "routed training Post-EQ")?;
    let result = result.map_err(|error| AutoeqError::OptimizationFailed {
        message: error.to_string(),
    })?;
    Ok(result)
}

/// Runs a single channel through `roomeq_workflow::process_single_channel` and prepends an
/// alignment-gain plugin to the returned DSP chain.
///
/// This is the Phase 3 feature-parity bridge: the generic per-channel path
/// honours every `OptimizerConfig` feature (excursion protection, target
/// tilt/response, broadband matching, CEA2034 correction). Workflows that
/// used to call `eq::optimize_channel_eq` directly bypassed all of them.
/// By routing each channel through the crate workflow with the
/// original `MeasurementSource` (so `speaker_name` propagates to CEA2034)
/// and a config clone carrying any workflow-specific frequency overrides,
/// the workflow inherits the full feature matrix.
///
/// The alignment gain is added after the channel workflow has made its
/// internal decisions (F3 detection, passband estimation, target tilt, etc.),
/// which all use gain-invariant relative-to-peak thresholds. The same gain is
/// then applied to the reported final curve so it remains the canonical
/// response of the serialized DSP chain.
#[allow(clippy::type_complexity)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_channel_via_generic_path_with_frequency_samples(
    role: &str,
    source: &MeasurementSource,
    config: &RoomConfig,
    alignment_gain_db: f64,
    sample_rate: f64,
    output_dir: &Path,
    progress_factory: &Option<&WorkflowProgressCallbackFactory<'_>>,
    channel_index: usize,
    total_channels: usize,
    max_iterations: usize,
    probe_arrival_overrides: Option<&HashMap<String, f64>>,
    frequency_samples: usize,
) -> Result<(
    ChannelDspChain,
    ChannelOptimizationResult,
    f64,
    f64,
    Option<Vec<f64>>,
    Option<Vec<String>>,
)> {
    let derived_multiseat_config =
        crate::home_cinema::derive_all_channel_multiseat_config_with_frequency_samples(
            config,
            role,
            source,
            frequency_samples,
        );
    let derived_config;
    let effective_config = if let Some(multi_config) = derived_multiseat_config.clone() {
        derived_config = {
            let mut cloned = config.clone();
            cloned.optimizer.multi_measurement = Some(multi_config);
            cloned
        };
        &derived_config
    } else {
        config
    };

    let progress = workflow_progress_callback(
        progress_factory,
        role,
        channel_index,
        total_channels,
        max_iterations,
    );
    let stopped = progress
        .as_ref()
        .map(|progress| Arc::clone(&progress.stopped));
    let processed = crate::channel::process_single_channel_with_frequency_samples(
        role,
        source,
        effective_config,
        sample_rate,
        output_dir,
        progress.map(|progress| progress.callback),
        probe_arrival_overrides.and_then(|overrides| overrides.get(role).copied()),
        None,
        frequency_samples,
    );
    workflow_progress_stopped(&stopped, "TopologyWorkflowExecution")?;
    let mut processed = processed?;

    let mut multiseat_rejection = None;
    if derived_multiseat_config.is_some() {
        let acceptance =
            crate::home_cinema::all_channel_multiseat_acceptance_with_frequency_samples(
                config,
                role,
                source,
                &processed.3,
                &processed.4,
                frequency_samples,
            );
        if !acceptance.accepted {
            warn!(
                "All-channel multi-seat correction rejected for '{}': {}. Re-running without derived multi-seat correction.",
                role,
                acceptance.advisories.join(", ")
            );
            multiseat_rejection = Some(acceptance.advisories);
            let progress = workflow_progress_callback(
                progress_factory,
                role,
                channel_index,
                total_channels,
                max_iterations,
            );
            let stopped = progress
                .as_ref()
                .map(|progress| Arc::clone(&progress.stopped));
            let retry = crate::channel::process_single_channel_with_frequency_samples(
                role,
                source,
                config,
                sample_rate,
                output_dir,
                progress.map(|progress| progress.callback),
                probe_arrival_overrides.and_then(|overrides| overrides.get(role).copied()),
                None,
                frequency_samples,
            );
            workflow_progress_stopped(&stopped, "TopologyWorkflowExecution")?;
            processed = retry?;
        }
    }

    let (
        raw_chain,
        pre_score,
        post_score,
        initial_curve,
        mut final_curve,
        biquads,
        _mean_spl,
        _arrival_ms,
        fir_coeffs,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        measurement_conditioning,
        // Multi-segment authorization is enforced in-engine; the per-segment
        // report is visible at the single-channel boundary and is not
        // re-published through the topology result chain.
        _segment_support,
    ) = processed;

    // Prepend the alignment gain plugin without touching the inner chain's
    // existing plugins (excursion HPF, broadband shelf, CEA2034 PEQ, fine EQ).
    let mut plugins: Vec<_> = Vec::with_capacity(raw_chain.plugins.len() + 1);
    if alignment_gain_db.abs() > 0.01 {
        let mut gain = output::create_gain_plugin(alignment_gain_db);
        gain.parameters["label"] = serde_json::json!("automatic_input_level_alignment");
        plugins.push(gain);
        final_curve.spl.mapv_inplace(|spl| spl + alignment_gain_db);
    }
    plugins.extend(raw_chain.plugins);

    let chain = ChannelDspChain {
        physical_correction_target: None,
        channel: role.to_string(),
        plugins,
        drivers: raw_chain.drivers,
        initial_curve: raw_chain.initial_curve,
        final_curve: Some((&final_curve).into()),
        eq_response: raw_chain.eq_response,
        pre_ir: raw_chain.pre_ir,
        post_ir: raw_chain.post_ir,
        fir_temporal_masking: raw_chain.fir_temporal_masking,
        direct_early_late_correction: raw_chain.direct_early_late_correction,
        joint_sub: raw_chain.joint_sub,
        // Measured-room acoustics carry through alignment: the prepended
        // gain changes routing level, not the measured IR.
        early_late_curves: raw_chain.early_late_curves,
        early_reflections: raw_chain.early_reflections,
        t60_octaves: raw_chain.t60_octaves,
        speech_transmission: raw_chain.speech_transmission,
        waterfall: raw_chain.waterfall,
        resonance_decays: raw_chain.resonance_decays,
        wavelet: raw_chain.wavelet,
        target_curve: raw_chain.target_curve,
    };

    let channel_result = ChannelOptimizationResult {
        name: role.to_string(),
        pre_score,
        post_score,
        initial_curve,
        final_curve,
        biquads,
        fir_coeffs: fir_coeffs.clone(),
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        measurement_conditioning,
    };

    Ok((
        chain,
        channel_result,
        pre_score,
        post_score,
        fir_coeffs,
        multiseat_rejection,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::executor_tests::{base_optimizer, flat_curve};
    use super::*;
    use roomeq_model::{
        MeasurementSource, OptimizerConfig, ProcessingMode, RoomConfig, SpeakerConfig,
        SystemConfig, SystemModel, TargetCurveConfig, default_config_version,
    };
    use std::collections::HashMap;
    use std::path::Path;
    use std::sync::{Arc, atomic::AtomicBool};

    fn tiny_optimizer() -> OptimizerConfig {
        OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            num_filters: 1,
            max_iter: 20,
            population: 6,
            seed: Some(1),
            ..Default::default()
        }
    }

    fn room_config(optimizer: OptimizerConfig) -> RoomConfig {
        RoomConfig {
            version: default_config_version(),
            system: Some(SystemConfig {
                model: SystemModel::Custom,
                speakers: HashMap::from([("Left".to_string(), "left".to_string())]),
                subwoofers: None,
                bass_management: None,
                ..Default::default()
            }),
            speakers: HashMap::from([(
                "left".to_string(),
                SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
            )]),
            crossovers: None,
            target_curve: None,
            optimizer,
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: None,
            reporting: None,
            cea2034_cache: None,
        }
    }

    #[test]
    fn run_post_eq_without_callback_runs() {
        let opt = tiny_optimizer();
        let curve = flat_curve();
        let result = run_post_eq(&curve, &opt, None, 48_000.0, None).unwrap();
        assert_valid_post_eq_result(&result.filters, result.loss);
    }

    #[test]
    fn run_post_eq_with_callback_runs() {
        let opt = tiny_optimizer();
        let curve = flat_curve();
        let stopped = Arc::new(AtomicBool::new(false));
        let progress = WorkflowProgressCallback {
            callback: Box::new(|_, _, _| roomeq_engine::CallbackAction::Continue),
            stopped: Arc::clone(&stopped),
        };
        let result = run_post_eq(&curve, &opt, None, 48_000.0, Some(progress)).unwrap();
        assert!(!stopped.load(std::sync::atomic::Ordering::SeqCst));
        assert_valid_post_eq_result(&result.filters, result.loss);
    }

    #[test]
    fn run_post_eq_with_target_curve_runs() {
        let opt = tiny_optimizer();
        let curve = flat_curve();
        let target = TargetCurveConfig::Predefined("flat".to_string());
        let result = run_post_eq(&curve, &opt, Some(&target), 48_000.0, None).unwrap();
        assert_valid_post_eq_result(&result.filters, result.loss);
    }

    #[test]
    fn run_post_eq_skips_an_inverted_frequency_band() {
        let mut opt = tiny_optimizer();
        opt.min_freq = 400.0;
        opt.max_freq = 80.0;
        let curve = flat_curve();
        let result = run_post_eq(&curve, &opt, None, 48_000.0, None).unwrap();
        assert!(result.filters.is_empty());
        assert_eq!(result.loss, 0.0);
    }

    fn assert_valid_post_eq_result(filters: &[Biquad], loss: f64) {
        assert!(loss.is_finite(), "post-EQ loss must be finite");
        for filter in filters {
            assert!(filter.freq.is_finite() && filter.freq > 0.0);
            assert!(filter.q.is_finite() && filter.q > 0.0);
            assert!(filter.db_gain.is_finite());
        }
    }

    #[test]
    fn run_channel_via_generic_path_runs() {
        let config = room_config(base_optimizer());
        let source = MeasurementSource::InMemory(flat_curve());
        let factory: Option<&WorkflowProgressCallbackFactory<'_>> = None;
        let result = run_channel_via_generic_path_with_frequency_samples(
            "Left",
            &source,
            &config,
            0.0,
            48_000.0,
            Path::new("."),
            &factory,
            0,
            1,
            config.optimizer.max_iter,
            None,
            crate::DEFAULT_FREQUENCY_SAMPLES,
        );
        assert!(result.is_ok(), "generic path failed: {:?}", result.err());
        let (chain, channel_result, pre_score, post_score, _, _) = result.unwrap();
        assert_eq!(chain.channel, "Left");
        assert!(pre_score.is_finite() && post_score.is_finite());
        assert_eq!(channel_result.name, "Left");
        assert_eq!(
            channel_result.initial_curve.freq.len(),
            channel_result.final_curve.freq.len()
        );
        assert!(channel_result.biquads.iter().all(|filter| {
            filter.freq.is_finite() && filter.q.is_finite() && filter.db_gain.is_finite()
        }));
    }

    #[test]
    fn run_channel_via_generic_path_with_alignment_gain() {
        let mut optimizer = base_optimizer();
        optimizer.max_freq = 500.0;
        let config = room_config(optimizer);
        let source = MeasurementSource::InMemory(flat_curve());
        let factory: Option<&WorkflowProgressCallbackFactory<'_>> = None;
        let result = run_channel_via_generic_path_with_frequency_samples(
            "Left",
            &source,
            &config,
            2.5,
            48_000.0,
            Path::new("."),
            &factory,
            0,
            1,
            config.optimizer.max_iter,
            None,
            crate::DEFAULT_FREQUENCY_SAMPLES,
        );
        assert!(
            result.is_ok(),
            "generic path with gain failed: {:?}",
            result.err()
        );
        let (chain, channel_result, _, _, _, _) = result.unwrap();
        let has_gain = chain.plugins.iter().any(|p| p.plugin_type == "gain");
        assert!(has_gain, "alignment gain plugin should be present");
        assert!(chain.plugins.iter().any(|plugin| {
            plugin.parameters["label"] == "automatic_input_level_alignment"
                && plugin.parameters.get("room_eq_correction_gain").is_none()
        }));
        let realized = crate::ctc::apply_channel_dsp_chain_to_curve(
            &chain,
            &channel_result.initial_curve,
            48_000.0,
        )
        .unwrap();
        let max_realization_error = realized
            .spl
            .iter()
            .zip(&channel_result.final_curve.spl)
            .map(|(realized, reported)| (realized - reported).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_realization_error < 1e-9,
            "reported final curve must include the alignment gain; max error was {max_realization_error}"
        );
    }

    #[test]
    fn run_channel_via_generic_path_multiseat_rejected_recovers() {
        use roomeq_model::{MultiMeasurementStrategy, MultiSeatConfig, SystemConfig, SystemModel};

        let mut optimizer = base_optimizer();
        optimizer.max_freq = 500.0;
        optimizer.multi_seat = Some(MultiSeatConfig {
            all_channel_enabled: true,
            all_channel_strategy: MultiMeasurementStrategy::SpatialRobustness,
            max_deviation_db: 0.001,
            ..Default::default()
        });
        let config = RoomConfig {
            version: default_config_version(),
            system: Some(SystemConfig {
                model: SystemModel::HomeCinema,
                speakers: HashMap::from([("Left".to_string(), "left".to_string())]),
                subwoofers: None,
                bass_management: None,
                ..Default::default()
            }),
            speakers: HashMap::from([(
                "left".to_string(),
                SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
            )]),
            crossovers: None,
            target_curve: None,
            optimizer,
            provenance: Default::default(),
            recording_config: None,
            measured_impulse_responses: Default::default(),
            ctc: None,
            reporting: None,
            cea2034_cache: None,
        };
        let seat0 = flat_curve();
        let mut seat1 = flat_curve();
        for (f, spl) in seat1.freq.iter().zip(seat1.spl.iter_mut()) {
            let d = (f.log2() - 100.0_f64.log2()) / 0.25;
            *spl += 5.0 + 6.0 * (-0.5 * d * d).exp();
        }
        let source = MeasurementSource::InMemoryMultiple(vec![seat0, seat1]);
        let factory: Option<&WorkflowProgressCallbackFactory<'_>> = None;
        let result = run_channel_via_generic_path_with_frequency_samples(
            "Left",
            &source,
            &config,
            0.0,
            48_000.0,
            Path::new("."),
            &factory,
            0,
            1,
            config.optimizer.max_iter,
            None,
            crate::DEFAULT_FREQUENCY_SAMPLES,
        );
        assert!(
            result.is_ok(),
            "generic path should recover from multiseat rejection: {:?}",
            result.err()
        );
        let (_, _, _, _, _, multiseat_rejection) = result.unwrap();
        assert!(
            multiseat_rejection.is_some(),
            "multiseat rejection should be reported"
        );
    }
}
