use super::consts::backward_eliminate;
use super::misc::build_optim_params;
use super::misc::{adaptive_budget_for_step, adaptive_total_budget};
use super::multi_eq_auto_optimizer_context::MultiEqAutoOptimizerContext;
use super::multi_eq_auto_optimizer_context::resolve_multi_measurement_auto_optimizer_config;
use super::prepared_single_channel_eq::prepare_single_channel_eq_with_normalization;
use super::prepared_single_channel_eq::prepare_single_channel_eq_with_spin;
#[cfg(test)]
use super::prepared_single_channel_eq::run_optimization_pass_with_context;
use super::prepared_single_channel_eq::run_optimization_pass_with_context_and_exact_checkpoint;
use super::prepared_single_channel_eq::{
    OptimizationPassContext, OptimizationPassExecution, OptimizationPassNormalization,
};
use super::prepared_single_channel_eq::{
    run_optimization_pass, run_optimization_pass_with_exact_checkpoint,
};
use super::resources::{self, EqResources};
use super::run_control::{
    ControlledEqError, ControlledEqOptimizationResult, EqBudgetRefusal, EqRunControl,
    EqSpacingRefusal, no_search_remaining, run_optimizer, validation_objective,
};
use super::search_checkpoint::{BindingConstraint, SearchCheckpoint, candidate_fingerprint};
use crate::Curve;
use crate::PeqModel;
use autoeq_optim::loss::LossType;
use autoeq_optim::optim::run_control::OptimizerRunControl;
use autoeq_optim::optim::setup::setup_objective_data;
use autoeq_optim::optim::{MultiObjectiveData, OptimizerBackend, RealOptimizerBackend};
use math_audio_iir_fir::Biquad;
use roomeq_analysis::rir_prototype::build_weighted_prototype_with_capture;
use roomeq_analysis::spatial_robustness::{self, SpatialRobustnessConfig};
use roomeq_model::{MultiMeasurementConfig, MultiMeasurementStrategy, OptimizerConfig};
use std::collections::HashMap;
use std::error::Error;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

#[derive(Debug)]
pub(super) struct OptimizerStopped;

impl std::fmt::Display for OptimizerStopped {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("optimization stopped by progress observer")
    }
}

impl Error for OptimizerStopped {}

pub(super) type LatchedOptimizerCallback = (
    Option<autoeq_optim::optim::OptimProgressCallback>,
    Arc<AtomicBool>,
);

pub(super) fn latch_observer_stop(
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
) -> LatchedOptimizerCallback {
    let stopped = Arc::new(AtomicBool::new(false));
    let callback = callback.map(|mut observer| {
        let stopped = Arc::clone(&stopped);
        Box::new(move |iteration, loss, epa| {
            let action = observer(iteration, loss, epa);
            if !matches!(&action, autoeq_optim::de::CallbackAction::Continue) {
                stopped.store(true, std::sync::atomic::Ordering::Release);
            }
            action
        }) as autoeq_optim::optim::OptimProgressCallback
    });
    (callback, stopped)
}

/// Derive audibility-veto modal evidence for one measurement using the same
/// decomposition thresholds as the single-channel path.  Multi-measurement
/// optimization must not silently lose this evidence: otherwise the shared
/// post-pass would claim that a boost is safe merely because the first
/// channel happened not to carry the decomposition metadata.
fn mode_proximity_evidence_for_curve(
    curve: &Curve,
    config: &OptimizerConfig,
    effective_min_freq: f64,
    effective_max_freq: f64,
) -> Vec<autoeq_optim::roomeq::ModeProximityEvidence> {
    let Some(dc) = config
        .decomposed_correction
        .as_ref()
        .filter(|dc| dc.enabled)
    else {
        return Vec::new();
    };

    let (sum, count) = curve
        .freq
        .iter()
        .zip(curve.spl.iter())
        .filter(|(frequency, level)| {
            **frequency >= effective_min_freq
                && **frequency <= effective_max_freq
                && level.is_finite()
        })
        .fold((0.0, 0usize), |(sum, count), (_, level)| {
            (sum + *level, count + 1)
        });
    if count == 0 {
        return Vec::new();
    }

    // Keep the mode detector level-independent, matching the normalized
    // single-channel preparation.  No temporal severity is inferred here;
    // only an IR-backed path may populate that field.
    let normalized_spl = curve.spl.mapv(|level| level - sum / count as f64);
    let analysis_config = roomeq_analysis::impulse_analysis::DecomposedCorrectionConfig {
        schroeder_freq: dc
            .room_dimensions
            .as_ref()
            .map(|dimensions| dimensions.schroeder_frequency())
            .unwrap_or(dc.schroeder_freq),
        transition_width_oct: dc.transition_width_oct,
        min_mode_q: dc.min_mode_q,
        min_mode_prominence_db: dc.min_mode_prominence_db,
        mode_correction_weight: dc.mode_correction_weight,
        early_reflection_weight: dc.early_reflection_weight,
        steady_state_weight: dc.steady_state_weight,
        fdw_enabled: dc.fdw_enabled,
        fdw_cycles: dc.fdw_cycles,
        fdw_min_window_ms: dc.fdw_min_window_ms,
        fdw_max_window_ms: dc.fdw_max_window_ms,
        fdw_smoothing_octaves: dc.fdw_smoothing_octaves,
    };
    roomeq_analysis::impulse_analysis::analyze_decomposed_correction(
        &curve.freq,
        &normalized_spl,
        &analysis_config,
    )
    .room_modes
    .into_iter()
    .filter(|mode| {
        mode.frequency.is_finite()
            && mode.frequency > 0.0
            && mode.q.is_finite()
            && mode.q > 0.0
            && mode.prominence_db.is_finite()
            && mode.prominence_db >= dc.min_mode_prominence_db
    })
    .map(|mode| autoeq_optim::roomeq::ModeProximityEvidence {
        frequency_hz: mode.frequency,
        q: mode.q,
        prominence_db: mode.prominence_db,
        temporal_severity_db: None,
    })
    .collect()
}

/// Put all seats on one explicitly measured common grid before any
/// multi-objective or spatial statistic is computed. A newly added
/// measurement often has a different FFT density or end points; rejecting it
/// at a later `zip`/percentile call makes the workflow appear flaky. The
/// common span is an intersection (never extrapolation), and the first
/// measurement supplies the native grid density for deterministic results.
fn align_multi_measurement_curves(curves: &[Curve]) -> Result<Vec<Curve>, Box<dyn Error>> {
    let (common_min, common_max) = roomeq_analysis::frequency_grid::common_frequency_range(curves)
        .ok_or_else(|| {
            "multi-measurement curves have no common measured frequency span".to_string()
        })?;
    if !common_min.is_finite() || !common_max.is_finite() || common_max <= common_min {
        return Err("multi-measurement curves have invalid common frequency span".into());
    }
    let reference = &curves[0];
    if reference.freq.len() != reference.spl.len() {
        return Err(
            "multi-measurement reference curve has mismatched frequency/SPL lengths".into(),
        );
    }
    let grid = ndarray::Array1::from_iter(
        reference
            .freq
            .iter()
            .copied()
            .filter(|frequency| *frequency >= common_min && *frequency <= common_max),
    );
    if grid.len() < 2 {
        return Err("multi-measurement common span has fewer than two reference samples".into());
    }
    curves
        .iter()
        .enumerate()
        .map(|(index, curve)| {
            if curve.freq.len() != curve.spl.len() {
                return Err(format!(
                    "multi-measurement curve {index} has mismatched frequency/SPL lengths"
                )
                .into());
            }
            Ok(autoeq_core::interpolate_log_space(&grid, curve))
        })
        .collect()
}

/// Prepare the shared per-seat objective independently of its PEQ solver.
/// FIR consumers must evaluate these same targets, masks and risk policy.
#[cfg(test)]
pub(crate) fn prepare_multi_measurement_objective(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<
    (
        autoeq_optim::optim::ObjectiveData,
        autoeq_optim::OptimParams,
        OptimizerConfig,
    ),
    Box<dyn Error>,
> {
    let (objective, params, config, _) = prepare_multi_measurement_objective_recorded(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
    )?;
    Ok((objective, params, config))
}

/// Prepare objective curves and retain their actual analysis normalization.
pub(crate) fn prepare_multi_measurement_objective_recorded(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<
    (
        autoeq_optim::optim::ObjectiveData,
        autoeq_optim::OptimParams,
        OptimizerConfig,
        roomeq_model::MultiInputNormalizationEvidence,
    ),
    Box<dyn Error>,
> {
    if curves.is_empty() {
        return Err("no_measurements".into());
    }
    // Validate user weights against the physical measurement set before any
    // RIR-prototype collapse or bootstrap resampling changes the objective
    // count.  Those transforms either own their weighting or deliberately
    // create a new sample population.
    if let Some(weights) = multi_config.weights.as_ref()
        && weights.len() != curves.len()
    {
        return Err(format!(
            "multi_measurement.weights has {} entries, expected {} measurements",
            weights.len(),
            curves.len()
        )
        .into());
    }
    let ignore_configured_weights = multi_config.rir_prototype.is_some()
        || multi_config.strategy == MultiMeasurementStrategy::MinimaxUncertainty;
    // Align before quality assessment as well as prototype/bootstrap/spatial
    // processing: the quality assessor otherwise rejects a valid seat solely
    // because it was captured with a different FFT grid.
    let aligned_curves = align_multi_measurement_curves(curves)?;
    let curves = aligned_curves.as_slice();

    let measurement_quality =
        autoeq_optim::measurements::assess_multiple_measurement_quality(curves);
    if measurement_quality.quality == autoeq_optim::measurements::MeasurementQuality::Unusable {
        return Err(format!(
            "unusable multi-measurement input: {}",
            measurement_quality.advisories.join(", ")
        )
        .into());
    }
    let mut uncertainty_scaled_config =
        uncertainty_scaled_optimizer_config(config, &measurement_quality);
    apply_noise_aware_filter_threshold(&mut uncertainty_scaled_config, curves, Some(multi_config));
    // Capture the bound before prototype collapse discards position-specific
    // companions; retain evidence separately from the magnitude-only prototype.
    let prototype_noise_bound = multi_config
        .rir_prototype
        .as_ref()
        .and_then(|_| power_average_loss_noise_floor(curves, &uncertainty_scaled_config))
        .map(|floor| floor * 0.5);
    let config = &uncertainty_scaled_config;

    // Optionally collapse multiple measurements into a distance- and
    // directivity-weighted prototype before applying the chosen strategy.
    let mut prototype_holder: Vec<Curve> = Vec::with_capacity(1);
    let curves: &[Curve] = if let Some(rir_cfg) = &multi_config.rir_prototype {
        if multi_config.weights.is_some() {
            log::warn!(
                "multi_measurement.weights is ignored when rir_prototype is enabled; \
                 the prototype builder has already collapsed the measurements into a single curve"
            );
        }
        log::info!(
            "Building RIR prototype from {} measurements (distance_mode={:?}, directivity={:?})",
            curves.len(),
            rir_cfg.distance_mode,
            rir_cfg.directivity,
        );
        let prototype = build_weighted_prototype_with_capture(
            curves,
            rir_cfg,
            resources.and_then(|resources| resources.capture.as_ref()),
        )
        .map_err(|e| format!("Failed to build RIR prototype: {}", e))?;
        log::info!(
            "RIR prototype measured-direction bins per microphone: {:?} (remaining bins use geometric weights)",
            prototype.measured_direction_bins
        );
        if matches!(
            multi_config.strategy,
            MultiMeasurementStrategy::SpatialRobustness
                | MultiMeasurementStrategy::MinimaxUncertainty
        ) {
            log::warn!(
                "rir_prototype collapses {} measurements into one curve; \
                 {:?} strategy will operate on the prototype only",
                curves.len(),
                multi_config.strategy
            );
        }
        prototype_holder.push(prototype.curve);
        &prototype_holder
    } else {
        curves
    };

    // =========================================================================
    // SpatialRobustness remains in the shared direct per-seat objective path;
    // its spatial and optional bootstrap masks are prepared below.
    // =========================================================================
    // =========================================================================
    // MinimaxUncertainty strategy: materialise B bootstrap-resampled curves at
    // setup time, then run the standard multi-objective machinery over the
    // resampled bank. The MinimaxUncertainty arm in `compute_multi_objective_fitness`
    // takes max (or CVaR mean of the worst α-tail) across the B resampled losses.
    // =========================================================================
    let bootstrap_storage: Option<Vec<Curve>>;
    let uncertainty_cvar_alpha: Option<f64>;
    if multi_config.strategy == MultiMeasurementStrategy::MinimaxUncertainty {
        let boot_cfg = multi_config
            .bootstrap_uncertainty
            .clone()
            .unwrap_or_default();
        log::info!(
            "  MinimaxUncertainty: generating {} bootstrap resamples (seed {}, scalarisation {:?})",
            boot_cfg.num_resamples,
            boot_cfg.seed,
            boot_cfg.scalarisation
        );
        let resampled = roomeq_analysis::spatial_robustness::bootstrap_resampled_curves(
            curves,
            &roomeq_analysis::spatial_robustness::BootstrapConfig {
                effective_sample_size: boot_cfg.effective_spatial_sample_size,
                num_resamples: boot_cfg.num_resamples,
                alpha: boot_cfg.alpha,
                seed: boot_cfg.seed,
            },
            (!ignore_configured_weights)
                .then_some(multi_config.weights.as_deref())
                .flatten(),
        )
        .map_err(|e| -> Box<dyn Error> { Box::new(e) })?;
        uncertainty_cvar_alpha = match boot_cfg.scalarisation {
            roomeq_model::BootstrapScalarisation::WorstCase => None,
            roomeq_model::BootstrapScalarisation::Cvar => Some(boot_cfg.cvar_alpha),
        };
        bootstrap_storage = Some(resampled);
    } else {
        bootstrap_storage = None;
        uncertainty_cvar_alpha = None;
    }
    let curves: &[Curve] = match &bootstrap_storage {
        Some(v) => v.as_slice(),
        None => curves,
    };

    // Clamp optimizer frequency range to the measurement data range of the first curve
    let data_min_freq = curves[0].freq[0];
    let data_max_freq = curves[0].freq[curves[0].freq.len() - 1];
    let [configured_min_freq, configured_max_freq] = config.active_correction_band();
    let effective_min_freq = configured_min_freq.max(data_min_freq);
    let effective_max_freq = configured_max_freq.min(data_max_freq);
    if effective_max_freq <= effective_min_freq {
        return Err(format!(
            "active correction band [{effective_min_freq:.1}, {effective_max_freq:.1}] Hz has no common measured support"
        )
        .into());
    }

    if effective_max_freq < config.max_freq || effective_min_freq > config.min_freq {
        log::warn!(
            "  Clamping optimizer freq range [{:.1}, {:.1}] to measurement data range [{:.1}, {:.1}]",
            configured_min_freq,
            configured_max_freq,
            effective_min_freq,
            effective_max_freq
        );
    }

    // Parse PEQ model
    let peq_model = config
        .peq_model
        .parse::<PeqModel>()
        .map_err(|e| format!("Invalid PEQ model '{}': {}", config.peq_model, e))?;

    // Parse loss type
    let loss_type = match config.loss_type.as_str() {
        "flat" => {
            if config.asymmetric_loss {
                log::info!("  Using asymmetric loss (peaks penalized 2x more than dips)");
                LossType::SpeakerFlatAsymmetric
            } else {
                LossType::SpeakerFlat
            }
        }
        "headphone_flat" => LossType::HeadphoneFlat,
        "score" => LossType::SpeakerScore,
        "epa" => LossType::Epa,
        _ => return Err(format!("Unknown loss type: {}", config.loss_type).into()),
    };

    // Spatial robustness still uses the cross-seat variance mask to limit
    // correction depth at inconsistent frequencies, but the objective below
    // evaluates every seat directly instead of optimizing a power average.
    let spatial_correction_depth =
        if multi_config.strategy == MultiMeasurementStrategy::SpatialRobustness {
            let spatial_config = multi_config
                .spatial_robustness
                .as_ref()
                .map(|config| SpatialRobustnessConfig {
                    variance_threshold_db: config.variance_threshold_db,
                    transition_width_db: config.transition_width_db,
                    min_correction_depth: config.min_correction_depth,
                    mask_smoothing_octaves: config.mask_smoothing_octaves,
                })
                .unwrap_or_default();
            let mut analysis = if let Some(boot_cfg) = multi_config.bootstrap_uncertainty.as_ref() {
                let bootstrap = spatial_robustness::BootstrapConfig {
                    effective_sample_size: boot_cfg.effective_spatial_sample_size,
                    num_resamples: boot_cfg.num_resamples,
                    alpha: boot_cfg.alpha,
                    seed: boot_cfg.seed,
                };
                spatial_robustness::analyze_spatial_robustness_with_bootstrap(
                    curves,
                    &spatial_config,
                    &bootstrap,
                    (!ignore_configured_weights)
                        .then_some(multi_config.weights.as_deref())
                        .flatten(),
                )?
            } else {
                spatial_robustness::try_analyze_spatial_robustness_weighted(
                    curves,
                    &spatial_config,
                    (!ignore_configured_weights)
                        .then_some(multi_config.weights.as_deref())
                        .flatten(),
                )?
            };
            if let Some(bootstrap) = analysis.bootstrap.as_ref() {
                let uncertainty_depth = bootstrap_uncertainty_depth(
                    &analysis.averaged_curve.freq,
                    bootstrap,
                    &spatial_config,
                );
                analysis.correction_depth = &analysis.correction_depth * &uncertainty_depth;
            }
            Some(analysis.correction_depth)
        } else {
            None
        };

    // Build one ObjectiveData per curve
    let mut objectives = Vec::with_capacity(curves.len());
    let mut normalizations = Vec::with_capacity(curves.len());
    // We'll use the first curve to build Args and as the "primary"
    let mut primary_objective: Option<autoeq_optim::optim::ObjectiveData> = None;

    for (i, curve) in curves.iter().enumerate() {
        // Normalize each curve independently
        // The optimization target is calibrated against the historical
        // arithmetic-bin reference level. Keep it separate from reporting's
        // log-frequency-weighted mean so the objective does not change when
        // metric presentation is made grid-aware.
        let (sum, count) = curve
            .freq
            .iter()
            .zip(curve.spl.iter())
            .filter(|(frequency, _)| {
                **frequency >= effective_min_freq && **frequency <= effective_max_freq
            })
            .fold((0.0, 0usize), |(sum, count), (_, level)| {
                (sum + *level, count + 1)
            });
        let mean_spl = if count > 0 { sum / count as f64 } else { 0.0 };
        if !mean_spl.is_finite() {
            return Err("multi-objective normalization reference must be finite".into());
        }
        let mut normalized_curve = Curve {
            freq: curve.freq.clone(),
            spl: &curve.spl - mean_spl,
            phase: curve.phase.clone(),
            resolution: Some(curve.retained_resolution()),
            ..Default::default()
        };
        normalizations.push(roomeq_model::InputNormalizationEvidence {
            input_curve_identity: roomeq_model::decision_ledger::canonical_value_identity(
                &serde_json::to_value(curve)?,
            )
            .fingerprint,
            normalized_curve_identity: roomeq_model::decision_ledger::canonical_value_identity(
                &serde_json::to_value(&normalized_curve)?,
            )
            .fingerprint,
            applied_gain_db: -mean_spl,
            reference_policy:
                roomeq_model::NormalizationReferencePolicy::CorrectionBandArithmeticMean,
            correction_band_hz: [effective_min_freq, effective_max_freq],
            reference_target_identity: None,
        });

        // Apply psychoacoustic smoothing if enabled
        if config.psychoacoustic {
            if i == 0 {
                log::info!(
                    "  Applying psychoacoustic smoothing to {} curves",
                    curves.len()
                );
            }
            let smoothing_config = crate::config_adapter::to_measurement_smoothing(
                config.psychoacoustic_smoothing_config(),
            );
            normalized_curve =
                autoeq_optim::read::smooth_psychoacoustic(&normalized_curve, &smoothing_config);
        }

        // Create target curve
        let target_curve = resources::target_curve(&normalized_curve, resources);

        let deviation_curve = Curve {
            freq: normalized_curve.freq.clone(),
            spl: &target_curve.spl - &normalized_curve.spl,
            phase: None,
            ..Default::default()
        };

        let optim_params_multi = build_optim_params(
            config,
            effective_min_freq,
            effective_max_freq,
            sample_rate,
            loss_type,
            peq_model,
        );
        let (mut objective_data, _use_cea) = setup_objective_data(
            &optim_params_multi,
            &normalized_curve,
            &target_curve,
            &deviation_curve,
            &None,
        )?;

        super::misc::apply_q_rail_penalty(&mut objective_data, config);
        super::misc::apply_resolution_guard(&mut objective_data, &normalized_curve, config);
        if multi_config.rir_prototype.is_some() {
            objective_data.captured_loss_perturbation_bound = prototype_noise_bound;
        } else if matches!(
            multi_config.strategy,
            MultiMeasurementStrategy::VariancePenalized
                | MultiMeasurementStrategy::SpatialRobustness
        ) {
            // Cache original capture evidence before normalized/smoothed curves
            // lose their noise companion. One comparison floor bounds two losses.
            objective_data.captured_loss_perturbation_bound =
                captured_loss_noise_floor(curve, config).map(|floor| floor * 0.5);
        }

        // Propagate EPA configuration from OptimizerConfig into the
        // ObjectiveData so `compute_base_fitness` uses the user-provided
        // weights when `loss_type == LossType::Epa`.
        objective_data.epa_config = config
            .epa_config
            .as_ref()
            .map(crate::config_adapter::to_optimizer_epa);
        objective_data.asymmetric_loss_config =
            crate::config_adapter::to_optimizer_asymmetric_loss(config.asymmetric_loss_config());
        objective_data.smoothness_penalty = optim_params_multi.smoothness_penalty.clone();
        objective_data.max_boost_envelope = config.max_boost_envelope.clone();
        objective_data.min_cut_envelope = config.min_cut_envelope.clone();
        objective_data.mode_proximity_evidence = mode_proximity_evidence_for_curve(
            curve,
            config,
            effective_min_freq,
            effective_max_freq,
        );
        if let Some(depth) = spatial_correction_depth.as_ref() {
            if depth.len() != objective_data.deviation.len() {
                return Err("spatial correction-depth grid does not match objective grid".into());
            }
            objective_data.deviation = Arc::new(objective_data.deviation.as_ref() * depth);
        }
        objective_data.objective = Some(objective_data.build_objective());

        // Aligned multi-position curves normally share an identical frequency
        // grid and target. Canonicalize those immutable arrays once so objective
        // evaluation can reuse the candidate PEQ response across positions.
        if let Some(primary) = primary_objective.as_ref() {
            if primary.freqs.as_ref() == objective_data.freqs.as_ref() {
                objective_data.freqs = primary.freqs.clone();
            }
            if primary.target.as_ref() == objective_data.target.as_ref() {
                objective_data.target = primary.target.clone();
            }
        }

        if i == 0 {
            primary_objective = Some(objective_data.clone());
        }
        objectives.push(objective_data);
    }

    // Normalize weights
    let n = objectives.len();
    if !multi_config.variance_lambda.is_finite() || multi_config.variance_lambda < 0.0 {
        return Err(format!(
            "multi_measurement.variance_lambda must be finite and nonnegative, got {}",
            multi_config.variance_lambda
        )
        .into());
    }
    if multi_config.weights.is_some()
        && matches!(
            multi_config.strategy,
            MultiMeasurementStrategy::Average | MultiMeasurementStrategy::Minimax
        )
    {
        log::warn!(
            "multi_measurement.weights is ignored by {:?}; use weighted_sum or variance_penalized to apply measurement weights",
            multi_config.strategy
        );
    }

    let weights = match (!ignore_configured_weights)
        .then_some(multi_config.weights.as_ref())
        .flatten()
    {
        Some(weights) => {
            if weights.len() != n {
                return Err(format!(
                    "multi_measurement.weights has {} entries but there are {n} measurements",
                    weights.len()
                )
                .into());
            }
            if let Some((index, weight)) = weights
                .iter()
                .enumerate()
                .find(|(_, weight)| !weight.is_finite() || **weight < 0.0)
            {
                return Err(format!(
                    "multi_measurement.weights[{index}] must be finite and nonnegative, got {weight}"
                )
                .into());
            }
            let sum: f64 = weights.iter().sum();
            if !sum.is_finite() || sum <= 0.0 {
                return Err(format!(
                    "multi_measurement.weights must have a finite, strictly positive total, got {sum}"
                )
                .into());
            }
            weights.iter().map(|weight| weight / sum).collect()
        }
        None => vec![1.0 / n as f64; n],
    };

    let multi_data = MultiObjectiveData {
        objectives,
        strategy: crate::config_adapter::to_optimizer_multi_measurement(multi_config.strategy),
        weights,
        variance_lambda: multi_config.variance_lambda,
        uncertainty_cvar_alpha,
    };

    // Wrap multi-objective data into the primary ObjectiveData
    let Some(mut primary) = primary_objective else {
        return Err("multi-measurement optimization requires at least one objective".into());
    };
    primary.multi_objective = Some(multi_data);

    let optim_params = build_optim_params(
        config,
        effective_min_freq,
        effective_max_freq,
        sample_rate,
        loss_type,
        peq_model,
    );

    use roomeq_model::NormalizationPopulation;
    let population = match (
        multi_config.rir_prototype.is_some(),
        multi_config.strategy == MultiMeasurementStrategy::MinimaxUncertainty,
    ) {
        (false, false) => NormalizationPopulation::AlignedMeasurements,
        (true, false) => NormalizationPopulation::RirPrototype,
        (false, true) => NormalizationPopulation::BootstrapResamples,
        (true, true) => NormalizationPopulation::BootstrapOfRirPrototype,
    };
    Ok((
        primary,
        optim_params,
        config.clone(),
        roomeq_model::MultiInputNormalizationEvidence {
            population,
            objectives: normalizations,
        },
    ))
}

fn bootstrap_uncertainty_depth(
    frequencies: &ndarray::Array1<f64>,
    bootstrap: &spatial_robustness::BootstrapBand,
    config: &SpatialRobustnessConfig,
) -> ndarray::Array1<f64> {
    spatial_robustness::correction_depth_mask(frequencies, &bootstrap.per_bin_std, config)
}

#[derive(Debug, Clone)]
pub struct EqOptimizationResult {
    pub filters: Vec<Biquad>,
    pub loss: f64,
    pub optimizer_evidence: Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    /// Reason-coded per-filter audibility verdicts (Phase A). Empty unless
    /// `OptimizerConfig.filter_audibility` is set. In report-only mode the
    /// verdicts are recorded without removing filters; `into_legacy`
    /// drops them along with the other structured evidence.
    pub audibility_veto: Vec<roomeq_model::FilterVetoVerdict>,
    /// Stage 1 adjudication record: F0 reference identity, removed filters
    /// with stable indices for rollback, and cumulative drift stats.
    /// `None` unless the veto post-pass ran. `into_legacy` drops it along
    /// with the other structured evidence.
    pub veto_adjudication: Option<super::audibility_veto::VetoAdjudicationSummary>,
    /// Per-search-unit observation checkpoints from the adaptive search,
    /// for would-stop counterfactual replay. Empty on non-adaptive paths.
    /// Observation only: recording them never changes live stopping.
    pub search_checkpoints: Vec<SearchCheckpoint>,
}

impl EqOptimizationResult {
    fn into_legacy(self) -> (Vec<Biquad>, f64) {
        (self.filters, self.loss)
    }
}

/// Revert shared EQ that regresses any retained seat against its frozen target.
///
/// Uses the optimizer's prepared target and normalization, never a separate
/// normalization per seat. This stage check does not certify later routing.
///
/// # Errors
/// Returns preparation errors or a nonfinite identity objective.
pub(crate) fn protect_shared_eq_seats(
    result: &mut EqOptimizationResult,
    combined: &Curve,
    seats: &[Curve],
    config: &OptimizerConfig,
    resources: &EqResources,
    sample_rate: f64,
) -> Result<Option<String>, Box<dyn Error>> {
    if result.filters.is_empty() {
        return Ok(None);
    }
    let prep = super::prepared_single_channel_eq::prepare_single_channel_eq_with_normalization(
        combined,
        config,
        Some(resources),
        sample_rate,
        None,
    )?;
    // Preparation uses the canonical optimization grid; assess the retained
    // measurement bins without inventing calibration or renormalizing seats.
    // Interpolation is explicit and no endpoint extrapolation is permitted.
    if combined.freq.first() < prep.acceptance_target.freq.first()
        || combined.freq.last() > prep.acceptance_target.freq.last()
    {
        return Err("shared-EQ target does not cover the retained measurement support".into());
    }
    let target = autoeq_core::interpolate_log_space(&combined.freq, &prep.acceptance_target);
    let post: Vec<_> = seats
        .iter()
        .map(|seat| {
            let transfer = crate::response::compute_peq_complex_response(
                &result.filters,
                &seat.freq,
                sample_rate,
            );
            crate::response::apply_complex_response(seat, &transfer)
        })
        .collect();
    let reason =
        match roomeq_quality::evaluate_multi_seat_acceptance(seats, &post, &[], &[], &target) {
            Ok(assessment) if assessment.accepted() => return Ok(None),
            Ok(assessment) => format!(
                "shared EQ reverted: protected-seat runtime acceptance failed: {:?}",
                assessment
                    .training
                    .seats
                    .iter()
                    .filter(|seat| !seat.accepted)
                    .collect::<Vec<_>>()
            ),
            Err(reason) => format!("shared EQ reverted: seat acceptance unavailable: {reason}"),
        };
    let identity_loss = recompiled_loss(&[], &prep);
    if !identity_loss.is_finite() {
        return Err("shared-EQ identity objective is nonfinite".into());
    }
    result.filters.clear();
    result.loss = identity_loss;
    result.audibility_veto.clear();
    result.veto_adjudication = None;
    log::warn!("{reason}");
    Ok(Some(reason))
}

#[cfg(test)]
mod shared_eq_acceptance_tests {
    use super::*;

    fn fixture(levels: &[f64]) -> (Curve, Vec<Curve>, EqOptimizationResult, OptimizerConfig) {
        let freq =
            ndarray::Array1::from_iter((0..100).map(|i| 20.0 * 25.0_f64.powf(i as f64 / 99.0)));
        let seats: Vec<_> = levels
            .iter()
            .map(|gain| {
                let filter = Biquad::new(
                    math_audio_iir_fir::BiquadFilterType::Peak,
                    65.0,
                    48_000.0,
                    2.0,
                    *gain,
                );
                let flat = Curve {
                    freq: freq.clone(),
                    spl: ndarray::Array1::from_elem(freq.len(), 80.0),
                    ..Default::default()
                };
                let transfer =
                    crate::response::compute_peq_complex_response(&[filter], &freq, 48_000.0);
                crate::response::apply_complex_response(&flat, &transfer)
            })
            .collect();
        let mut combined = seats[0].clone();
        for i in 0..freq.len() {
            combined.spl[i] =
                seats.iter().map(|seat| seat.spl[i]).sum::<f64>() / seats.len() as f64;
        }
        let result = EqOptimizationResult {
            filters: vec![Biquad::new(
                math_audio_iir_fir::BiquadFilterType::Peak,
                65.0,
                48_000.0,
                2.0,
                -4.0,
            )],
            loss: 42.0,
            optimizer_evidence: Vec::new(),
            audibility_veto: Vec::new(),
            veto_adjudication: None,
            search_checkpoints: Vec::new(),
        };
        let config = OptimizerConfig {
            min_freq: 30.0,
            max_freq: 120.0,
            num_filters: 1,
            ..Default::default()
        };
        (combined, seats, result, config)
    }

    #[test]
    fn roadmap_correction_shared_eq_retains_common_improvement() {
        let (combined, seats, mut result, config) = fixture(&[6.0, 6.0, 6.0]);
        let reason = protect_shared_eq_seats(
            &mut result,
            &combined,
            &seats,
            &config,
            &EqResources::default(),
            48_000.0,
        )
        .unwrap();
        assert!(reason.is_none(), "{reason:?}");
        assert_eq!(result.filters.len(), 1);
        assert_eq!(result.loss, 42.0);
    }

    #[test]
    fn roadmap_correction_shared_eq_reverts_and_recomputes_identity_score() {
        let (combined, seats, mut result, config) = fixture(&[0.0, 6.0, 6.0]);
        let resources = EqResources::default();
        let reason = protect_shared_eq_seats(
            &mut result,
            &combined,
            &seats,
            &config,
            &resources,
            48_000.0,
        )
        .unwrap();
        assert!(
            reason
                .unwrap()
                .contains("seat_target_weighted_rms_regressed")
        );
        assert!(result.filters.is_empty());
        let prep =
            super::super::prepared_single_channel_eq::prepare_single_channel_eq_with_normalization(
                &combined,
                &config,
                Some(&resources),
                48_000.0,
                None,
            )
            .unwrap();
        assert_eq!(result.loss, recompiled_loss(&[], &prep));
        assert_ne!(result.loss, 42.0);
    }
}

/// Optimize EQ filters for a single channel using autoeq's workflow
///
/// # Arguments
/// * `curve` - Frequency response curve to optimize (on-axis measurement)
/// * `config` - Optimizer configuration
/// * `resources` - Optional target and impulse-response resources prepared by the workflow
/// * `sample_rate` - Sample rate for filter design
///
/// # Returns
/// * Tuple of (optimized Biquad filters, final loss value)
pub fn optimize_channel_eq(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_detailed(curve, config, resources, sample_rate)
        .map(EqOptimizationResult::into_legacy)
}

/// Detailed variant of [`optimize_channel_eq`] retaining termination,
/// evaluation-budget, seed, constraint, restart, and confidence evidence.
pub fn optimize_channel_eq_detailed(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        None,
        None,
        None,
        &RealOptimizerBackend::new(),
    )
}

pub(super) fn optimize_channel_eq_detailed_with_normalization_mean(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: f64,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        Some(normalization_mean_spl),
        None,
        None,
        &RealOptimizerBackend::new(),
    )
}

/// Optimize one channel with the CEA-2034 spinorama curves required by the
/// speaker-score objective.
pub fn optimize_channel_eq_with_spin_detailed(
    curve: &Curve,
    spin_data: &HashMap<String, Curve>,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        None,
        Some(spin_data),
        None,
        &RealOptimizerBackend::new(),
    )
}

/// Optimize EQ filters for a single channel with per-iteration progress callback
#[allow(dead_code)]
pub fn optimize_channel_eq_with_callback(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_with_callback_detailed(curve, config, resources, sample_rate, callback)
        .map(EqOptimizationResult::into_legacy)
}

/// Callback variant retaining structured optimizer evidence.
pub fn optimize_channel_eq_with_callback_detailed(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        None,
        None,
        Some(callback),
        &RealOptimizerBackend::new(),
    )
}

/// Optimize a combined speaker group against one bass/treble target reference.
pub(crate) fn optimize_group_eq_with_upper_reference(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    // Only the combined main+sub response owns the broadband target. Individual
    // band-limited drivers must not use their out-of-passband noise as an anchor.
    let target = resources::target_curve(curve, resources);
    let reference =
        crate::spectral_align::upper_band_target_reference(curve, &target, config.max_freq);
    optimize_channel_eq_inner(
        curve,
        config,
        resources,
        sample_rate,
        reference,
        None,
        callback,
        &RealOptimizerBackend::new(),
    )
}

/// Absolute target for a combined response with a measured uncorrected upper band.
pub(crate) fn group_upper_reference_target(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
) -> Option<Curve> {
    let mut target = resources::target_curve(curve, resources);
    let reference =
        crate::spectral_align::upper_band_target_reference(curve, &target, config.max_freq)?;
    target.spl += reference;
    Some(target)
}

/// Compare candidates using the same target and level anchor as group EQ.
pub(crate) fn group_upper_reference_scores(
    before: &Curve,
    after: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
) -> Option<(f64, f64)> {
    let target = group_upper_reference_target(before, config, resources)?;
    let score = |curve: &Curve| {
        crate::group::target_error_score(curve, &target, config.min_freq, config.max_freq)
    };
    Some((score(before), score(after)))
}

/// Forward iterative optimization: try 1..=max_filters, stop when improvement stalls.
#[expect(
    clippy::too_many_arguments,
    reason = "preserves preparation and optimizer inputs"
)]
fn optimize_channel_eq_adaptive(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: Option<f64>,
    spin_data: Option<&HashMap<String, Curve>>,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let mut prep = if let Some(spin_data) = spin_data {
        prepare_single_channel_eq_with_spin(
            curve,
            config,
            resources,
            sample_rate,
            Some(spin_data),
            normalization_mean_spl,
        )?
    } else {
        prepare_single_channel_eq_with_normalization(
            curve,
            config,
            resources,
            sample_rate,
            normalization_mean_spl,
        )?
    };
    prep.objective_data = validation_objective(&prep.objective_data, control);
    let context = OptimizationPassContext {
        objective_data: &prep.objective_data,
        args_template: &prep.args_template,
        peq_model: prep.peq_model,
        sample_rate: prep.sample_rate,
        normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
    };
    let selection = adaptive_filter_search(&context, config, callback, backend, control)?;

    // Per-filter audibility veto (Stage 1 adjudication). Report-only by
    // default, so merely enabling the config records verdicts without
    // changing output.
    let (filters, loss, audibility_veto, veto_adjudication) = apply_veto_postpass(
        selection.filters,
        selection.loss,
        &prep,
        config,
        std::slice::from_ref(curve),
    );
    let (filters, loss) = apply_total_boost_postpass(filters, loss, &prep);
    log::info!(
        "  Adaptive EQ optimization: {} filters, final loss={:.6}",
        filters.len(),
        loss
    );
    Ok(EqOptimizationResult {
        filters,
        loss,
        optimizer_evidence: selection.optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        search_checkpoints: selection.search_checkpoints,
    })
}

struct AdaptiveSelection {
    filters: Vec<Biquad>,
    loss: f64,
    optimizer_evidence: Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    /// Per-pass observation record for would-stop replay. Recorded only:
    /// the stall decision still uses the existing scalar threshold.
    search_checkpoints: Vec<SearchCheckpoint>,
}

/// Return the largest requested filter count that can fit the spacing constraint.
///
/// This is only a necessary global-bandwidth preflight. The exact projector
/// remains authoritative for every attempted pass and emitted candidate.
fn max_spacing_feasible_filter_count(
    requested: usize,
    min_freq_hz: f64,
    max_freq_hz: f64,
    min_spacing_oct: f64,
) -> usize {
    if requested == 0
        || requested == 1
        || !min_freq_hz.is_finite()
        || !max_freq_hz.is_finite()
        || min_freq_hz <= 0.0
        || max_freq_hz < min_freq_hz
        || !min_spacing_oct.is_finite()
        || min_spacing_oct <= 0.0
    {
        return requested;
    }

    let available_octaves = (max_freq_hz / min_freq_hz).log2();
    // Preparation moves both Hz endpoints inward by up to eight representable
    // values before log conversion. Admit numerical boundary cases here;
    // actual candidate bounds and spacing remain checked by final projection.
    let rounding_margin = 32.0 * f64::EPSILON * available_octaves.abs().max(1.0);
    (1..=requested)
        .take_while(|&count| {
            let required_octaves = (count - 1) as f64 * min_spacing_oct;
            required_octaves <= available_octaves + rounding_margin
        })
        .last()
        .unwrap_or(1)
}

#[cfg(test)]
mod spacing_feasibility_preflight_tests {
    use super::*;
    use autoeq_optim::OptimParams;
    use autoeq_optim::optim::{ObjectiveData, OptimProgressCallback};
    use ndarray::Array1;
    use std::sync::{Arc, Mutex};

    struct CountingIdentityBackend {
        counts: Arc<Mutex<Vec<usize>>>,
        seeds: Arc<Mutex<Vec<Vec<f64>>>>,
        returned_gain: f64,
    }

    impl CountingIdentityBackend {
        fn run(
            &self,
            x: &mut [f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            self.seeds.lock().expect("test mutex").push(x.to_vec());
            let mut counts = self.counts.lock().expect("test mutex");
            if counts.last() != Some(&params.num_filters) {
                counts.push(params.num_filters);
            }
            let parameters_per_filter =
                autoeq_core::param_utils::params_per_filter(params.peq_model);
            let gain_offset = if parameters_per_filter == 3 { 2 } else { 3 };
            for filter in 0..params.num_filters {
                let gain_index = filter * parameters_per_filter + gain_offset;
                if gain_index < x.len() {
                    x[gain_index] = self.returned_gain;
                }
            }
            let loss = autoeq_optim::optim::compute_fitness_penalties_ref(x, &objective);
            if loss.is_finite() {
                Ok((String::from("identity-test"), loss))
            } else {
                Err((
                    String::from("identity objective is not finite"),
                    f64::INFINITY,
                ))
            }
        }
    }

    impl OptimizerBackend for CountingIdentityBackend {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            self.run(x, objective, params)
        }

        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            mut callback: OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.run(x, objective, params);
            if let Ok((_, loss)) = &result {
                callback(1, *loss, None);
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.run(x, objective, params)
        }
    }

    /// Fails every pass above one filter with a definite spacing refusal.
    struct SpacingRefusalBackend {
        counts: Arc<Mutex<Vec<usize>>>,
    }

    impl SpacingRefusalBackend {
        fn run(
            &self,
            x: &mut [f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            let mut counts = self.counts.lock().expect("test mutex");
            if counts.last() != Some(&params.num_filters) {
                counts.push(params.num_filters);
            }
            if params.num_filters > 1 {
                return Err((
                    String::from("spacing projection: rounded result is infeasible"),
                    f64::INFINITY,
                ));
            }
            let parameters_per_filter =
                autoeq_core::param_utils::params_per_filter(params.peq_model);
            let gain_offset = if parameters_per_filter == 3 { 2 } else { 3 };
            for filter in 0..params.num_filters {
                let gain_index = filter * parameters_per_filter + gain_offset;
                if gain_index < x.len() {
                    x[gain_index] = 0.0;
                }
            }
            let loss = autoeq_optim::optim::compute_fitness_penalties_ref(x, &objective);
            if loss.is_finite() {
                Ok((String::from("identity-test"), loss))
            } else {
                Err((
                    String::from("identity objective is not finite"),
                    f64::INFINITY,
                ))
            }
        }
    }

    impl OptimizerBackend for SpacingRefusalBackend {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            self.run(x, objective, params)
        }

        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            mut callback: OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.run(x, objective, params);
            if let Ok((_, loss)) = &result {
                callback(1, *loss, None);
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.run(x, objective, params)
        }
    }

    fn run_adaptive_search(
        min_hz: f64,
        max_hz: f64,
        requested: usize,
    ) -> (Vec<usize>, AdaptiveSelection) {
        let frequencies = Array1::logspace(10.0, min_hz.log10(), max_hz.log10(), 129);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 0.5 * (-((frequency / 66.0).log2() / 0.3).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            algorithm: String::from("autoeq:cmaes"),
            num_filters: requested,
            min_freq: min_hz,
            max_freq: max_hz,
            min_filter_improvement: 0.0,
            max_iter: 1000,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared test objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let counts = Arc::new(Mutex::new(Vec::new()));
        let backend = CountingIdentityBackend {
            counts: Arc::clone(&counts),
            seeds: Arc::default(),
            returned_gain: 0.0,
        };
        let selection = adaptive_filter_search(&context, &config, None, &backend, None)
            .expect("spacing-feasible passes should retain a winner");
        let counts = counts.lock().expect("test mutex").clone();
        (counts, selection)
    }

    #[test]
    fn narrowband_adaptive_search_skips_only_impossible_counts() {
        let (counts, selection) = run_adaptive_search(60.0, 72.453_964_233, 4);
        assert_eq!(counts, [1, 2]);
        assert!(selection.loss.is_finite());
    }

    #[test]
    fn wideband_adaptive_search_keeps_the_full_attempt_inventory() {
        let (counts, selection) = run_adaptive_search(60.0, 500.0, 4);
        assert_eq!(counts, [1, 2, 3, 4]);
        assert!(selection.loss.is_finite());
    }

    #[test]
    fn adaptive_search_backs_off_when_spacing_refuses_more_filters() {
        let frequencies = Array1::logspace(10.0, 60.0_f64.log10(), 500.0_f64.log10(), 129);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 0.5 * (-((frequency / 66.0).log2() / 0.3).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            algorithm: String::from("autoeq:cmaes"),
            num_filters: 4,
            min_freq: 60.0,
            max_freq: 500.0,
            min_filter_improvement: 0.0,
            max_iter: 1000,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared test objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let counts = Arc::new(Mutex::new(Vec::new()));
        let backend = SpacingRefusalBackend {
            counts: Arc::clone(&counts),
        };
        let selection = adaptive_filter_search(&context, &config, None, &backend, None)
            .expect("spacing refusal must back off, not fail");
        assert_eq!(*counts.lock().expect("test mutex"), [1, 2]);
        // The mock zeroes gains, so the kept k=1 pass prunes to the
        // identity correction; backoff still applies and loss is finite.
        assert!(selection.filters.is_empty());
        assert!(selection.loss.is_finite());
        assert!(
            selection
                .optimizer_evidence
                .iter()
                .any(|evidence| evidence.status.contains("spacing projection")),
            "refusal evidence must be retained"
        );
    }

    #[test]
    fn adaptive_pass_receives_the_previous_backend_solution() {
        let frequencies = Array1::logspace(10.0, 60.0_f64.log10(), 500.0_f64.log10(), 65);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 3.0 * (-((frequency / 150.0).log2() / 0.5).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            num_filters: 2,
            min_freq: 60.0,
            max_freq: 500.0,
            min_filter_improvement: 0.0,
            refine: false,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let seeds = Arc::default();
        let backend = CountingIdentityBackend {
            counts: Arc::default(),
            seeds: Arc::clone(&seeds),
            returned_gain: -0.5,
        };
        adaptive_filter_search(&context, &config, None, &backend, None)
            .expect("warm-started passes");
        let seeds = seeds.lock().expect("test mutex");
        assert_eq!(seeds.len(), 2);
        assert_eq!(&seeds[1][..2], &seeds[0][..2], "retain frequency and Q");
        assert_eq!(seeds[1][2], -0.5, "carry the preceding optimized gain");
        assert_eq!(seeds[1][5], 0.0, "new peak must be neutral");
    }

    #[test]
    fn ordinary_cmaes_and_local_refinement_share_the_pass_evaluation_cap() {
        let frequencies = Array1::logspace(10.0, 60.0_f64.log10(), 500.0_f64.log10(), 65);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 3.0 * (-((frequency / 150.0).log2() / 0.5).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            algorithm: String::from("autoeq:cmaes"),
            num_filters: 1,
            min_freq: 60.0,
            max_freq: 500.0,
            max_iter: 400,
            refine: true,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let (_, loss, parameters, evidence) = run_optimization_pass_with_context(
            &context,
            1,
            config.max_iter,
            &config,
            None,
            &RealOptimizerBackend::new(),
            None,
        )
        .expect("finite budgeted candidate");
        assert!(loss.is_finite());
        assert!(parameters.iter().all(|value| value.is_finite()));
        assert_eq!(evidence.len(), 2, "local search uses the reserved budget");
        let counts: Vec<_> = evidence
            .iter()
            .map(|stage| {
                stage
                    .evaluation_count
                    .expect("typed stage evaluation count")
            })
            .collect();
        assert!(counts.iter().all(|count| *count > 0));
        assert!(
            counts[0] <= 320,
            "global search must reserve local capacity: {counts:?}"
        );
        assert!(
            counts.iter().sum::<usize>() <= config.max_iter,
            "shared cap: {counts:?}"
        );
    }

    #[test]
    fn fixed_count_keeps_the_strict_infeasible_projection_error() {
        let min_hz: f64 = 60.0;
        let max_hz: f64 = 72.453_964_233;
        let frequencies = Array1::logspace(10.0, min_hz.log10(), max_hz.log10(), 129);
        let curve = Curve {
            spl: frequencies
                .mapv(|frequency| 0.5 * (-((frequency / 66.0).log2() / 0.3).powi(2)).exp()),
            freq: frequencies,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            algorithm: String::from("autoeq:cmaes"),
            num_filters: 3,
            min_freq: min_hz,
            max_freq: 500.0,
            min_filter_improvement: 0.0,
            max_iter: 1000,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        let prep =
            prepare_single_channel_eq_with_normalization(&curve, &config, None, 48_000.0, None)
                .expect("prepared test objective");
        let context = OptimizationPassContext {
            objective_data: &prep.objective_data,
            args_template: &prep.args_template,
            peq_model: prep.peq_model,
            sample_rate: prep.sample_rate,
            normalization: OptimizationPassNormalization::Single(&prep.input_normalization),
        };
        let result = run_optimization_pass_with_context(
            &context,
            3,
            100,
            &config,
            None,
            &RealOptimizerBackend::new(),
            None,
        );
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("spacing projection: no ordering satisfies the frequency bounds")
        );
    }

    #[test]
    fn exact_spacing_boundary_is_attempted_and_finalizer_remains_authoritative() {
        let max_hz = 60.0 * 2.0_f64.powf(0.4);
        let (counts, selection) = run_adaptive_search(60.0, max_hz, 3);
        assert_eq!(counts, [1, 2, 3]);
        assert!(selection.loss.is_finite());

        let min_log = 60.0_f64.log10();
        let max_log = max_hz.log10();
        let centers = [min_log, min_log + 0.2 * std::f64::consts::LOG10_2, max_log];
        let parameters = centers
            .into_iter()
            .flat_map(|frequency| [frequency, 1.0, 0.0])
            .collect::<Vec<_>>();
        let lower = (0..3)
            .flat_map(|_| [min_log, 0.5, -6.0])
            .collect::<Vec<_>>();
        let upper = (0..3).flat_map(|_| [max_log, 3.0, 3.0]).collect::<Vec<_>>();
        let projection = autoeq_optim::constraints::project_min_spacing(
            &parameters,
            &lower,
            &upper,
            PeqModel::Pk,
            0.2,
        );
        if let Ok(projected) = projection {
            assert_eq!(
                autoeq_optim::constraints::viol_spacing_from_xs(&projected, PeqModel::Pk, 0.2),
                0.0,
                "the projector may accept only a strictly feasible boundary result"
            );
        }
    }
}

/// Shared pass selection for single- and multi-measurement adaptive EQ.
fn adaptive_filter_search(
    context: &OptimizationPassContext<'_>,
    config: &OptimizerConfig,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<AdaptiveSelection, Box<dyn Error>> {
    let max_filters = config.num_filters;
    let spacing = context
        .args_template
        .min_spacing_oct
        .max(context.objective_data.min_spacing_oct);
    let feasible_max_filters = if context.args_template.peq_model == PeqModel::Pk {
        max_spacing_feasible_filter_count(
            max_filters,
            context.args_template.min_freq,
            context.args_template.max_freq,
            spacing,
        )
    } else {
        max_filters
    };
    if feasible_max_filters < max_filters {
        let available_octaves =
            (context.args_template.max_freq / context.args_template.min_freq).log2();
        log::info!(
            "Skipping adaptive Pk filter counts above {} as spacing-infeasible: available {:.6} octaves, minimum spacing {:.6} octaves",
            feasible_max_filters,
            available_octaves,
            spacing,
        );
    }
    let base_budget_per_step = adaptive_budget_for_step(config.max_iter, max_filters, 1);

    // Ordinary path: cap cumulative work across filter counts at the
    // schedule sum by shrinking later pass budgets as earlier passes
    // spend. (An EqRunControl here would switch DE to the controlled
    // dispatch, which lacks smart initialization and warm starts.)
    let total_adaptive_budget =
        adaptive_total_budget(config.max_iter, max_filters, feasible_max_filters);
    let mut spent_evaluations = 0usize;
    let mut search_checkpoints: Vec<SearchCheckpoint> = Vec::new();
    let mut distinct_candidates: std::collections::HashSet<String> = Default::default();
    let search_started = std::time::Instant::now();

    let mut best_filters: Vec<Biquad> = vec![];
    let mut best_loss = f64::INFINITY;
    let mut best_parameters = Vec::new();
    let mut optimizer_evidence = Vec::new();
    // Each pass owns its callback, while the user's observer spans all passes.
    // Observing progress must not select a different optimization algorithm.
    let callback = callback.map(|callback| std::sync::Arc::new(std::sync::Mutex::new(callback)));
    let stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let last_iteration = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));

    log::info!(
        "  Adaptive filter selection: up to {} requested Pk filters ({} spacing-feasible), threshold={:.6}, base budget/step={}",
        max_filters,
        feasible_max_filters,
        config.min_filter_improvement,
        base_budget_per_step
    );

    for k in 1..=feasible_max_filters {
        if let Some(control) = control {
            control.check_terminal()?;
        }
        if k > 1 && (no_search_remaining(control) || spent_evaluations >= total_adaptive_budget) {
            break;
        }
        let budget_per_step = adaptive_budget_for_step(config.max_iter, max_filters, k);
        // Reserve a bounded cold-start alternative for the first stall,
        // funded from this pass's quota so the root total is unchanged.
        let budget_per_step =
            budget_per_step.min(total_adaptive_budget.saturating_sub(spent_evaluations));
        let alt_reserve = if k > 1 { budget_per_step / 5 } else { 0 };
        let primary_budget = budget_per_step - alt_reserve;
        if let Some(control) = control {
            control.set_stage_budget_for_pass(primary_budget);
        }
        let pass_callback = callback.as_ref().map(|callback| {
            let callback = std::sync::Arc::clone(callback);
            let stopped = std::sync::Arc::clone(&stopped);
            let last_iteration = std::sync::Arc::clone(&last_iteration);
            let offset = last_iteration.load(std::sync::atomic::Ordering::Relaxed);
            Box::new(move |iteration, loss, epa| {
                let iteration = offset.saturating_add(iteration);
                last_iteration.fetch_max(iteration, std::sync::atomic::Ordering::Relaxed);
                let action = callback.lock().expect("progress callback mutex poisoned")(
                    iteration, loss, epa,
                );
                if !matches!(&action, autoeq_optim::de::CallbackAction::Continue) {
                    stopped.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                action
            }) as autoeq_optim::optim::OptimProgressCallback
        });
        let pass = run_optimization_pass_with_context_and_exact_checkpoint(
            context,
            k,
            primary_budget,
            config,
            OptimizationPassExecution {
                callback: pass_callback,
                backend,
                control,
                exact: None,
                initial_parameters: (!best_parameters.is_empty())
                    .then_some(best_parameters.as_slice()),
            },
        );
        let (mut filters, mut loss, mut parameters, mut pass_evidence) = match pass {
            Ok(pass) => pass,
            Err(error) if k > 1 && error.is::<EqBudgetRefusal>() => {
                let mut evidence = error
                    .downcast::<EqBudgetRefusal>()
                    .expect("checked refusal type")
                    .0;
                evidence.selected_for_output = false;
                optimizer_evidence.push(evidence);
                break;
            }
            // Backoff needs only a valid completed pass: an empty best is
            // the identity correction, already reachable via the stall rule.
            Err(error) if k > 1 && error.is::<EqSpacingRefusal>() && best_loss.is_finite() => {
                let mut evidence = error
                    .downcast::<EqSpacingRefusal>()
                    .expect("checked refusal type")
                    .0;
                evidence.selected_for_output = false;
                optimizer_evidence.push(evidence);
                log::warn!(
                    "  Adaptive: {k} filters cannot satisfy minimum spacing; keeping {}",
                    best_filters.len()
                );
                break;
            }
            Err(error) => return Err(error),
        };
        if stopped.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("Adaptive EQ optimization stopped by progress callback".into());
        }

        spent_evaluations = spent_evaluations.saturating_add(
            pass_evidence
                .iter()
                .filter_map(|evidence| evidence.evaluation_count)
                .sum::<usize>(),
        );
        let mut improvement = best_loss - loss;
        log::info!(
            "  Adaptive: k={}/{}, loss={:.6}, improvement={:.6}",
            k,
            max_filters,
            loss,
            improvement
        );

        let mut threshold = config.min_filter_improvement;
        let mut pass_noise_floor: Option<f64> = None;
        if k > 1 {
            match adaptive_variance_noise_floor(
                context.objective_data,
                &best_parameters,
                &parameters,
            ) {
                Some(Ok(floor)) => {
                    pass_noise_floor = Some(floor);
                    threshold = threshold.max(floor);
                    log::info!(
                        "  Adaptive variance noise floor: comparison={floor:.6}, effective={threshold:.6}; not statistical confidence"
                    );
                }
                Some(Err(reason)) => {
                    if let Some(control) = control {
                        control.check_terminal()?;
                    }
                    for evidence in &mut pass_evidence {
                        evidence.selected_for_output = false;
                    }
                    optimizer_evidence.extend(pass_evidence);
                    log::warn!(
                        "  Adaptive variance noise assessment refused: {reason}; keeping previous qualified filter count"
                    );
                    break;
                }
                None => {}
            }
        }
        if k > 1 && improvement < threshold && alt_reserve > 0 && !no_search_remaining(control) {
            // First stall at this count: one bounded cold alternative
            // start, so a poor warm start cannot discard this layout.
            if let Some(control) = control {
                control.set_stage_budget_for_pass(alt_reserve);
            }
            let alt = run_optimization_pass_with_context_and_exact_checkpoint(
                context,
                k,
                alt_reserve.min(total_adaptive_budget.saturating_sub(spent_evaluations)),
                config,
                OptimizationPassExecution {
                    callback: None,
                    backend,
                    control,
                    exact: None,
                    initial_parameters: None,
                },
            );
            match alt {
                Ok((alt_filters, alt_loss, alt_parameters, alt_evidence))
                    if best_loss - alt_loss >= threshold =>
                {
                    log::info!(
                        "  Adaptive: cold alternative at k={k} loss={alt_loss:.6} beats warm stall; keeping it"
                    );
                    for evidence in &mut pass_evidence {
                        evidence.selected_for_output = false;
                    }
                    optimizer_evidence.extend(pass_evidence);
                    spent_evaluations = spent_evaluations.saturating_add(
                        alt_evidence
                            .iter()
                            .filter_map(|evidence| evidence.evaluation_count)
                            .sum::<usize>(),
                    );
                    filters = alt_filters;
                    loss = alt_loss;
                    parameters = alt_parameters;
                    pass_evidence = alt_evidence;
                    improvement = best_loss - loss;
                }
                Ok((_, _, _, mut alt_evidence)) => {
                    spent_evaluations = spent_evaluations.saturating_add(
                        alt_evidence
                            .iter()
                            .filter_map(|evidence| evidence.evaluation_count)
                            .sum::<usize>(),
                    );
                    for evidence in &mut alt_evidence {
                        evidence.selected_for_output = false;
                    }
                    optimizer_evidence.extend(alt_evidence);
                }
                Err(_) => {}
            }
        }
        {
            // Observation checkpoint for this completed search unit. The
            // retained best after this unit is the pass candidate when it
            // clears the stall threshold (or is the first pass), otherwise
            // the previous best that selection keeps.
            let retains_pass_candidate = k == 1 || improvement >= threshold;
            let (retained_loss, retained_parameters) = if retains_pass_candidate {
                (loss, &parameters)
            } else {
                (best_loss, &best_parameters)
            };
            distinct_candidates.insert(candidate_fingerprint(&parameters));
            let previous_cumulative = search_checkpoints
                .last()
                .map_or(0, |checkpoint| checkpoint.cumulative_evaluations);
            let binding_constraint = if k == 1 {
                BindingConstraint {
                    name: "initial_exploration".into(),
                    observed: spent_evaluations as f64,
                    limit: total_adaptive_budget as f64,
                    distance: total_adaptive_budget as f64 - spent_evaluations as f64,
                }
            } else if spent_evaluations >= total_adaptive_budget {
                BindingConstraint {
                    name: "evaluation_budget".into(),
                    observed: spent_evaluations as f64,
                    limit: total_adaptive_budget as f64,
                    distance: total_adaptive_budget as f64 - spent_evaluations as f64,
                }
            } else {
                BindingConstraint {
                    name: "min_filter_improvement".into(),
                    observed: improvement,
                    limit: threshold,
                    distance: improvement - threshold,
                }
            };
            search_checkpoints.push(SearchCheckpoint {
                unit_index: k,
                cumulative_evaluations: spent_evaluations,
                unit_evaluations: spent_evaluations.saturating_sub(previous_cumulative),
                elapsed_ms: u64::try_from(search_started.elapsed().as_millis()).unwrap_or(u64::MAX),
                loss,
                improvement: (k > 1).then_some(improvement),
                best_loss: retained_loss,
                best_fingerprint: candidate_fingerprint(retained_parameters),
                distinct_candidates: distinct_candidates.len(),
                binding_constraint,
                noise_floor: pass_noise_floor,
            });
        }
        if k > 1 && improvement < threshold {
            for evidence in &mut pass_evidence {
                evidence.selected_for_output = false;
            }
            optimizer_evidence.extend(pass_evidence);
            log::info!(
                "  Stopping at {} filters: improvement {:.6} < threshold {:.6}",
                k - 1,
                improvement,
                threshold
            );
            break;
        }

        for evidence in &mut optimizer_evidence {
            evidence.selected_for_output = false;
        }
        optimizer_evidence.extend(pass_evidence);
        best_filters = filters;
        best_loss = loss;
        best_parameters = parameters;
    }

    // Experimental veto removals must all share the postpass's frozen F0.
    // Running a separate loudness eliminator here both erased rollback history
    // and changed report-only output before the advisory postpass could see it.
    // Preserve raw-loss elimination only for legacy or explicit fallback use.
    let uses_veto = config
        .filter_audibility
        .is_some_and(|veto| veto.enabled && !veto.elimination_raw_loss_fallback);
    if !uses_veto && config.elimination_threshold > 0.0 && best_filters.len() > 1 {
        let (pruned, pruned_loss) = backward_eliminate(
            best_filters,
            context.objective_data,
            context.peq_model,
            config.elimination_threshold,
        );
        best_filters = pruned;
        best_loss = pruned_loss;
    }
    for checkpoint in &search_checkpoints {
        log::info!(
            "  Adaptive checkpoint: k={}, loss={:.6}, improvement={:?}, best={:.6}, cumulative_evaluations={}, elapsed_ms={}, distinct={}, binding={} distance={:.6}",
            checkpoint.unit_index,
            checkpoint.loss,
            checkpoint.improvement,
            checkpoint.best_loss,
            checkpoint.cumulative_evaluations,
            checkpoint.elapsed_ms,
            checkpoint.distinct_candidates,
            checkpoint.binding_constraint.name,
            checkpoint.binding_constraint.distance,
        );
    }
    Ok(AdaptiveSelection {
        filters: best_filters,
        loss: best_loss,
        optimizer_evidence,
        search_checkpoints,
    })
}

/// Per-filter audibility veto post-pass shared by the adaptive and
/// single-pass paths (Stage 1 adjudication over the Phase A nominations).
///
/// The legacy single-pass path never ran backward elimination, so the veto
/// is its only pruning — and the place where optimizer-emitted micro
/// filters would otherwise ship unexamined. Nominations are adjudicated
/// one removal at a time against the frozen full chain: a removal is
/// accepted only below the per-step quantum, within the cumulative cap
/// (declared pruning budget, else one quantum), and moving no single bin
/// past the JND floor. Returns the kept filters, the (possibly
/// recompiled) loss, verdicts with acceptance records, and the
/// adjudication summary (F0 reference identity plus rollback data).
/// With no veto config, or a disabled one, the input passes through
/// untouched with no verdicts and no summary.
///
/// NOTE: there is no reoptimization after removal on any path. If one is
/// ever added, it must thread `f0_reference_id` through and compare the
/// reoptimized chain against F0 — never against the post-removal chain.
fn apply_veto_postpass(
    filters: Vec<Biquad>,
    loss: f64,
    prep: &super::types::PreparedSingleChannelEq,
    config: &OptimizerConfig,
    measurements: &[Curve],
) -> (
    Vec<Biquad>,
    f64,
    Vec<roomeq_model::FilterVetoVerdict>,
    Option<super::audibility_veto::VetoAdjudicationSummary>,
) {
    let Some(veto) = config.filter_audibility.filter(|veto| veto.enabled) else {
        return (filters, loss, Vec::new(), None);
    };
    let phon = veto.resolved_listening_phon(
        config
            .epa_config
            .as_ref()
            .map(|epa| epa.listening_level_phon),
    );
    let hf_start = veto.resolved_hf_guard_start_hz(
        config
            .high_frequency_correction
            .as_ref()
            .map(|hf| hf.start_hz),
    );
    let mut verdicts = {
        let evaluation = super::audibility_veto::VetoEvaluation {
            filters: &filters,
            freqs: &prep.objective_data.freqs,
            listening_phon: phon,
            config: veto,
            hf_guard_start_hz: hf_start,
            mode_proximity_evidence: &prep.objective_data.mode_proximity_evidence,
        };
        super::audibility_veto::evaluate_audibility_veto(&evaluation)
    };
    if !veto.report_only && !veto.enforcement_authorized() {
        log::warn!(
            "audibility veto enforcement requested (report_only=false) without \
             allow_enforcement_with_experimental_proxy; staying advisory because \
             the loudness proxy is experimental and unvalidated"
        );
    }
    let adjudication_config = super::audibility_veto::AdjudicationConfig {
        listening_phon: phon,
        per_step_quantum_sones: veto.elimination_loudness_delta_sones,
        cumulative_cap_sones: config
            .pruning_budget
            .as_ref()
            .and_then(|budget| budget.max_cumulative_delta),
        local_deviation_cap_db: veto.jnd_db,
        enforce: veto.enforcement_authorized(),
        model_version: env!("CARGO_PKG_VERSION").to_string(),
    };
    let adjudication = super::audibility_veto::workflow::adjudicate(
        filters,
        &mut verdicts,
        &prep.objective_data.freqs,
        &adjudication_config,
        config.pruning_budget.as_ref(),
        measurements,
    );
    let loss = if adjudication.kept.len() != verdicts.len() {
        recompiled_loss(&adjudication.kept, prep)
    } else {
        loss
    };
    let summary = adjudication.summarize();
    (adjudication.kept, loss, verdicts, Some(summary))
}

/// Re-evaluate the scalar objective for a changed filter set so the reported
/// loss stays honest after veto/elimination removals.
fn recompiled_loss(filters: &[Biquad], prep: &super::types::PreparedSingleChannelEq) -> f64 {
    let peq: math_audio_iir_fir::Peq = filters.iter().map(|biquad| (1.0, biquad.clone())).collect();
    let x = autoeq_core::x2peq::peq2x(&peq, prep.peq_model);
    autoeq_optim::optim::compute_base_fitness(&x, &prep.objective_data)
}

/// Apply the same audibility nomination and frozen-chain adjudication to a
/// multi-measurement objective.  Joint and spatial optimizers historically
/// bypassed this post-pass, which made their result semantics differ from
/// single-channel EQ.  Keep the objective data as the sole source for the
/// frequency grid and recompute the scalar loss after an enforced removal.
fn apply_veto_postpass_for_objective(
    filters: Vec<Biquad>,
    loss: f64,
    objective_data: &autoeq_optim::optim::ObjectiveData,
    config: &OptimizerConfig,
    measurements: &[Curve],
) -> (
    Vec<Biquad>,
    f64,
    Vec<roomeq_model::FilterVetoVerdict>,
    Option<super::audibility_veto::VetoAdjudicationSummary>,
) {
    let Some(veto) = config.filter_audibility.filter(|veto| veto.enabled) else {
        return (filters, loss, Vec::new(), None);
    };
    let phon = veto.resolved_listening_phon(
        config
            .epa_config
            .as_ref()
            .map(|epa| epa.listening_level_phon),
    );
    let hf_start = veto.resolved_hf_guard_start_hz(
        config
            .high_frequency_correction
            .as_ref()
            .map(|hf| hf.start_hz),
    );
    let mut verdicts = {
        let evaluation = super::audibility_veto::VetoEvaluation {
            filters: &filters,
            freqs: &objective_data.freqs,
            listening_phon: phon,
            config: veto,
            hf_guard_start_hz: hf_start,
            mode_proximity_evidence: &objective_data.mode_proximity_evidence,
        };
        super::audibility_veto::evaluate_audibility_veto(&evaluation)
    };
    if !veto.report_only && !veto.enforcement_authorized() {
        log::warn!(
            "audibility veto enforcement requested without experimental-proxy authorization; staying advisory"
        );
    }
    let adjudication = super::audibility_veto::workflow::adjudicate(
        filters,
        &mut verdicts,
        &objective_data.freqs,
        &super::audibility_veto::AdjudicationConfig {
            listening_phon: phon,
            per_step_quantum_sones: veto.elimination_loudness_delta_sones,
            cumulative_cap_sones: config
                .pruning_budget
                .as_ref()
                .and_then(|budget| budget.max_cumulative_delta),
            local_deviation_cap_db: veto.jnd_db,
            enforce: veto.enforcement_authorized(),
            model_version: env!("CARGO_PKG_VERSION").to_string(),
        },
        config.pruning_budget.as_ref(),
        measurements,
    );
    let summary = adjudication.summarize();
    let loss = if adjudication.kept.len() != verdicts.len() {
        recompiled_objective_loss(&adjudication.kept, objective_data)
    } else {
        loss
    };
    (adjudication.kept, loss, verdicts, Some(summary))
}

fn recompiled_objective_loss(
    filters: &[Biquad],
    objective_data: &autoeq_optim::optim::ObjectiveData,
) -> f64 {
    let peq: math_audio_iir_fir::Peq = filters.iter().map(|biquad| (1.0, biquad.clone())).collect();
    let x = autoeq_core::x2peq::peq2x(&peq, objective_data.peq_model);
    autoeq_optim::optim::compute_base_fitness(&x, objective_data)
}

/// Total positive-gain budget (dB) for one channel's realized PEQ stack.
///
/// Per-filter `max_db` caps individual bands, but stacked boosts can still
/// sum far beyond it (notably when filling a deep null), producing
/// corrections the headroom backstop must refuse. Calibrated between the
/// largest accepted measured stack (8.88 dB) and observed pathologies
/// (18+ dB), comfortably below the 12.0 dB acceptance backstop policy.
const TOTAL_BOOST_BUDGET_DB: f64 = 9.0;

/// Gains below this magnitude are inaudible dead weight; scaled-down filters
/// that fall under it are dropped instead of shipping as no-ops.
const SCALED_MICRO_GAIN_DB: f64 = 0.05;

/// Report for an applied total-boost scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TotalBoostScaling {
    original_sum_db: f64,
    scaled_sum_db: f64,
    alpha: f64,
    filters_scaled: usize,
}

/// Scale down positive PEQ gains when their sum exceeds `budget_db`.
///
/// Cuts are never touched; only positive `db_gain` values scale, so the
/// correction keeps its direction while shedding unaffordable boost.
/// Coefficients are recomputed via `update_params`, and scaled filters that
/// fall below [`SCALED_MICRO_GAIN_DB`] are dropped. Returns `None` when the
/// stack already fits the budget (the common case: no change at all).
/// Non-finite gain sums are left untouched for downstream fail-closed
/// validation instead of being silently zeroed.
fn scale_filters_to_boost_budget(
    filters: &mut Vec<Biquad>,
    budget_db: f64,
) -> Option<TotalBoostScaling> {
    let original_sum_db: f64 = filters.iter().map(|filter| filter.db_gain.max(0.0)).sum();
    if !original_sum_db.is_finite() || original_sum_db <= budget_db {
        return None;
    }
    let alpha = budget_db / original_sum_db;
    let mut filters_scaled = 0usize;
    for filter in filters.iter_mut() {
        if filter.db_gain > 0.0 {
            filter.update_params(
                filter.filter_type,
                filter.freq,
                filter.srate,
                filter.q,
                filter.db_gain * alpha,
            );
            filters_scaled += 1;
        }
    }
    filters.retain(|filter| !(filter.db_gain > 0.0 && filter.db_gain < SCALED_MICRO_GAIN_DB));
    Some(TotalBoostScaling {
        original_sum_db,
        scaled_sum_db: original_sum_db * alpha,
        alpha,
        filters_scaled,
    })
}

/// Enforce the total-boost budget after the veto post-pass (single-channel
/// paths), recompiling the loss so it stays honest after scaling.
fn apply_total_boost_postpass(
    filters: Vec<Biquad>,
    loss: f64,
    prep: &super::types::PreparedSingleChannelEq,
) -> (Vec<Biquad>, f64) {
    let mut filters = filters;
    if let Some(scaling) = scale_filters_to_boost_budget(&mut filters, TOTAL_BOOST_BUDGET_DB) {
        log::info!(
            "  Total boost budget: scaled {} positive PEQ gains by {:.3} ({:.2} dB -> {:.2} dB)",
            scaling.filters_scaled,
            scaling.alpha,
            scaling.original_sum_db,
            scaling.scaled_sum_db
        );
        let loss = recompiled_loss(&filters, prep);
        (filters, loss)
    } else {
        (filters, loss)
    }
}

/// Enforce the total-boost budget after the veto post-pass for objectives
/// without a single-channel preparation (multi-measurement paths).
fn apply_total_boost_postpass_for_objective(
    filters: Vec<Biquad>,
    loss: f64,
    objective_data: &autoeq_optim::optim::ObjectiveData,
) -> (Vec<Biquad>, f64) {
    let mut filters = filters;
    if let Some(scaling) = scale_filters_to_boost_budget(&mut filters, TOTAL_BOOST_BUDGET_DB) {
        log::info!(
            "  Total boost budget: scaled {} positive PEQ gains by {:.3} ({:.2} dB -> {:.2} dB)",
            scaling.filters_scaled,
            scaling.alpha,
            scaling.original_sum_db,
            scaling.scaled_sum_db
        );
        let loss = recompiled_objective_loss(&filters, objective_data);
        (filters, loss)
    } else {
        (filters, loss)
    }
}

#[cfg(test)]
mod total_boost_budget_tests {
    use super::*;

    fn peak(freq: f64, gain_db: f64) -> Biquad {
        Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            freq,
            48_000.0,
            2.0,
            gain_db,
        )
    }

    fn positive_sum(filters: &[Biquad]) -> f64 {
        filters.iter().map(|filter| filter.db_gain.max(0.0)).sum()
    }

    #[test]
    fn stack_within_budget_passes_through_untouched() {
        let mut filters = vec![peak(100.0, 4.0), peak(1000.0, 3.0), peak(200.0, -6.0)];
        let before: Vec<f64> = filters.iter().map(|filter| filter.db_gain).collect();
        assert!(scale_filters_to_boost_budget(&mut filters, 9.0).is_none());
        let after: Vec<f64> = filters.iter().map(|filter| filter.db_gain).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn over_budget_stack_scales_positive_gains_only() {
        let mut filters = vec![
            peak(85.0, 6.0),
            peak(95.0, 6.0),
            peak(110.0, 6.0),
            peak(1000.0, -4.0),
        ];
        let scaling =
            scale_filters_to_boost_budget(&mut filters, 9.0).expect("18 dB stack must scale");
        assert_eq!(scaling.filters_scaled, 3);
        assert!((scaling.alpha - 0.5).abs() < 1e-12);
        assert!((positive_sum(&filters) - 9.0).abs() < 1e-9);
        assert_eq!(filters.len(), 4, "audible filters must survive");
        assert!((filters[0].db_gain - 3.0).abs() < 1e-12);
        assert_eq!(filters[3].db_gain, -4.0, "cuts must never scale");
        // Coefficients must follow the scaled gain, not the original.
        let response_db = 20.0 * filters[0].complex_response(85.0).norm().max(1e-12).log10();
        assert!(
            (response_db - 3.0).abs() < 0.15,
            "peak response {response_db:.3} dB must track scaled gain 3.0 dB"
        );
    }

    #[test]
    fn scaled_micro_filters_are_dropped() {
        let mut filters = vec![peak(85.0, 6.0), peak(95.0, 6.0), peak(200.0, 0.08)];
        let scaling =
            scale_filters_to_boost_budget(&mut filters, 6.0).expect("12.08 dB stack must scale");
        assert_eq!(scaling.filters_scaled, 3);
        assert_eq!(filters.len(), 2, "0.04 dB remnant must go");
        assert!(positive_sum(&filters) <= 6.0 + 1e-9);
    }

    #[test]
    fn nonfinite_gain_sum_is_left_untouched() {
        // Bypass the constructor's gain coercion to simulate corrupt state.
        let mut corrupt = peak(100.0, 1.0);
        corrupt.db_gain = f64::INFINITY;
        let mut filters = vec![corrupt];
        assert!(scale_filters_to_boost_budget(&mut filters, 9.0).is_none());
        assert!(filters[0].db_gain.is_infinite());
    }

    #[test]
    fn empty_stack_fits_any_budget() {
        let mut filters = Vec::new();
        assert!(scale_filters_to_boost_budget(&mut filters, 9.0).is_none());
    }
}

#[allow(clippy::too_many_arguments)]
fn optimize_channel_eq_inner(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: Option<f64>,
    spin_data: Option<&HashMap<String, Curve>>,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_inner_with_control(
        curve,
        config,
        resources,
        sample_rate,
        normalization_mean_spl,
        spin_data,
        callback,
        backend,
        None,
        None,
    )
}

/// Optimize one channel with shared search and per-stage evaluation caps.
///
/// The supplied control spans adaptive passes and local refinement. Validation
/// and pruning scores are reported separately outside the search cap. Call
/// `request_cancel` or `request_deadline` on a control clone to close the gate;
/// this synchronous call must return before the worker can be considered joined.
/// Existing APIs retain their historical iteration budgets.
///
/// # Errors
/// Returns preparation, unsupported-backend, stop, preflight, or validation
/// failures with cumulative counters and completed stage records.
pub fn optimize_channel_eq_controlled_detailed(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    run_control: &OptimizerRunControl,
    stage_budget: NonZeroUsize,
) -> Result<ControlledEqOptimizationResult, ControlledEqError> {
    let control = EqRunControl::new(run_control, stage_budget);
    let result = control.check_terminal().and_then(|()| {
        optimize_channel_eq_inner_with_control(
            curve,
            config,
            resources,
            sample_rate,
            None,
            None,
            callback,
            &RealOptimizerBackend::new(),
            Some(&control),
            None,
        )
    });
    control.finish(result)
}

/// Run one supported single-channel AutoEQ DE optimization with safe-barrier
/// checkpoint persistence or exact continuation.
///
/// This additive entry point refuses adaptive passes, local refinement, and
/// unseeded runs before starting the solver. The caller must bind the saved
/// checkpoint identity to its complete source/configuration identity.
///
/// # Errors
/// Returns an error when the request is not one seeded AutoEQ DE pass, when
/// adaptive/local refinement is enabled, or when checkpoint validation or
/// durable persistence fails.
pub fn optimize_channel_eq_with_exact_de_checkpoint_detailed(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    exact: super::exact_recovery::ExactDERecoveryOptions,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    if exact
        .checkpoint()
        .as_ref()
        .and_then(|state| state.checkpoint().terminal.as_ref())
        .is_some_and(|terminal| terminal.message == "Optimization stopped by callback")
    {
        return Err(
            "exact DE recovery refuses a checkpoint terminated by observer cancellation".into(),
        );
    }
    if config.refine {
        return Err("exact DE recovery does not support local refinement".into());
    }
    if config.min_filter_improvement > 0.0 && config.num_filters > 1 {
        return Err("exact DE recovery does not support adaptive filter selection".into());
    }
    if config.num_filters == 0 {
        return Err("exact DE recovery requires at least one PEQ filter".into());
    }
    let backend = autoeq_optim::optim::backend::resolve(&config.algorithm)
        .ok_or_else(|| format!("unknown optimizer backend: {}", config.algorithm))?;
    if !backend.name().eq_ignore_ascii_case("autoeq:de") {
        return Err(format!(
            "exact DE recovery supports only AutoEQ DE; resolved {}",
            backend.name()
        )
        .into());
    }
    if config.seed.is_none() {
        return Err("exact DE recovery requires an explicit optimizer seed".into());
    }
    optimize_channel_eq_inner_with_control(
        curve,
        config,
        resources,
        sample_rate,
        None,
        None,
        callback,
        &RealOptimizerBackend::new(),
        None,
        Some(exact),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "preserves legacy inputs and adds optional control"
)]
fn optimize_channel_eq_inner_with_control(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: Option<f64>,
    spin_data: Option<&HashMap<String, Curve>>,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
    exact: Option<super::exact_recovery::ExactDERecoveryOptions>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    if exact.is_some() && config.refine {
        return Err("exact DE recovery does not support local refinement".into());
    }
    let measurement_quality = autoeq_optim::measurements::assess_measurement_quality(curve);
    let mut uncertainty_scaled_config =
        uncertainty_scaled_optimizer_config(config, &measurement_quality);
    apply_noise_aware_filter_threshold(
        &mut uncertainty_scaled_config,
        std::slice::from_ref(curve),
        None,
    );
    let config = &uncertainty_scaled_config;

    // A progress observer must not disable the requested adaptive selection.
    if config.min_filter_improvement > 0.0 && config.num_filters > 1 {
        if exact.is_some() {
            return Err("exact DE recovery does not support adaptive filter selection".into());
        }
        return optimize_channel_eq_adaptive(
            curve,
            config,
            resources,
            sample_rate,
            normalization_mean_spl,
            spin_data,
            callback,
            backend,
            control,
        );
    }

    // Single-pass optimization when adaptive selection is disabled.
    let mut prep = if let Some(spin_data) = spin_data {
        prepare_single_channel_eq_with_spin(
            curve,
            config,
            resources,
            sample_rate,
            Some(spin_data),
            normalization_mean_spl,
        )?
    } else {
        prepare_single_channel_eq_with_normalization(
            curve,
            config,
            resources,
            sample_rate,
            normalization_mean_spl,
        )?
    };
    prep.objective_data = validation_objective(&prep.objective_data, control);
    let (filters, loss, _x, optimizer_evidence) = match exact {
        Some(exact) => run_optimization_pass_with_exact_checkpoint(
            &prep,
            config.num_filters,
            config.max_iter,
            config,
            OptimizationPassExecution {
                callback,
                backend,
                control,
                exact: Some(exact),
                initial_parameters: None,
            },
        )?,
        None => run_optimization_pass(
            &prep,
            config.num_filters,
            config.max_iter,
            config,
            callback,
            backend,
            control,
        )?,
    };

    // Same Stage 1 veto as the adaptive path: the legacy single-pass path
    // never ran elimination, so without this its micro filters ship
    // unexamined. Report-only by default.
    let (filters, loss, audibility_veto, veto_adjudication) =
        apply_veto_postpass(filters, loss, &prep, config, std::slice::from_ref(curve));
    let (filters, loss) = apply_total_boost_postpass(filters, loss, &prep);

    log::info!(
        "EQ optimization: {} filters, final loss={:.6}",
        filters.len(),
        loss
    );

    Ok(EqOptimizationResult {
        filters,
        loss,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        search_checkpoints: Vec::new(),
    })
}

/// Optimize EQ filters across multiple measurement curves simultaneously.
///
/// Finds a single shared EQ that works well across all measurements,
/// using the configured multi-measurement strategy to combine per-curve losses.
///
/// # Arguments
/// * `curves` - Multiple frequency response curves (different positions/measurements)
/// * `config` - Optimizer configuration
/// * `multi_config` - Multi-measurement strategy configuration
/// * `resources` - Optional target and impulse-response resources prepared by the workflow
/// * `sample_rate` - Sample rate for filter design
///
/// # Returns
/// * Tuple of (optimized Biquad filters, final loss value)
#[allow(dead_code)]
pub fn optimize_channel_eq_multi(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_multi_detailed(curves, config, multi_config, resources, sample_rate)
        .map(EqOptimizationResult::into_legacy)
}

/// Detailed multi-measurement variant retaining optimizer evidence.
pub fn optimize_channel_eq_multi_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_multi_inner(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        None,
        &RealOptimizerBackend::new(),
    )
}

#[allow(dead_code)]
pub fn optimize_channel_eq_multi_with_auto_optimizer(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    auto_context: MultiEqAutoOptimizerContext,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_multi_with_auto_optimizer_detailed(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        auto_context,
    )
    .map(EqOptimizationResult::into_legacy)
}

pub fn optimize_channel_eq_multi_with_auto_optimizer_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    auto_context: MultiEqAutoOptimizerContext,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let resolved_config =
        resolve_multi_measurement_auto_optimizer_config(curves, config, auto_context);
    optimize_channel_eq_multi_inner(
        curves,
        &resolved_config,
        multi_config,
        resources,
        sample_rate,
        None,
        &RealOptimizerBackend::new(),
    )
}

/// Auto-optimizer variant retaining per-iteration progress reporting.
#[allow(clippy::too_many_arguments)]
pub fn optimize_channel_eq_multi_with_auto_optimizer_and_callback_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    auto_context: MultiEqAutoOptimizerContext,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let resolved_config =
        resolve_multi_measurement_auto_optimizer_config(curves, config, auto_context);
    optimize_channel_eq_multi_inner(
        curves,
        &resolved_config,
        multi_config,
        resources,
        sample_rate,
        Some(callback),
        &RealOptimizerBackend::new(),
    )
}

/// Optimize EQ across multiple measurement curves with per-iteration progress callback
#[allow(dead_code)]
pub fn optimize_channel_eq_multi_with_callback(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<(Vec<Biquad>, f64), Box<dyn Error>> {
    optimize_channel_eq_multi_with_callback_detailed(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        callback,
    )
    .map(EqOptimizationResult::into_legacy)
}

/// Callback variant retaining structured optimizer evidence.
pub fn optimize_channel_eq_multi_with_callback_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: autoeq_optim::optim::OptimProgressCallback,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_multi_inner(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        Some(callback),
        &RealOptimizerBackend::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn optimize_channel_eq_multi_inner(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    optimize_channel_eq_multi_inner_with_control(
        curves,
        config,
        multi_config,
        resources,
        sample_rate,
        callback,
        backend,
        None,
    )
}

/// Optimize shared EQ across measurements under one search evaluation cap.
///
/// Each global or refinement invocation receives a fresh stage quota, while
/// total search, component counts, cancellation, and deadline state are shared.
/// Validation is counted separately. The supplied observer covers global search.
///
/// # Errors
/// Returns preparation, stop, preflight, or validation failures with run evidence.
#[expect(
    clippy::too_many_arguments,
    reason = "adds explicit run controls to existing multi-EQ inputs"
)]
pub fn optimize_channel_eq_multi_controlled_detailed(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    run_control: &OptimizerRunControl,
    stage_budget: NonZeroUsize,
) -> Result<ControlledEqOptimizationResult, ControlledEqError> {
    let control = EqRunControl::new(run_control, stage_budget);
    let result = control.check_terminal().and_then(|()| {
        optimize_channel_eq_multi_inner_with_control(
            curves,
            config,
            multi_config,
            resources,
            sample_rate,
            callback,
            &RealOptimizerBackend::new(),
            Some(&control),
        )
    });
    control.finish(result)
}

#[expect(
    clippy::too_many_arguments,
    reason = "preserves legacy inputs and adds optional control"
)]
fn optimize_channel_eq_multi_inner_with_control(
    curves: &[Curve],
    config: &OptimizerConfig,
    multi_config: &MultiMeasurementConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let (primary, optim_params, effective_config, input_normalization) =
        prepare_multi_measurement_objective_recorded(
            curves,
            config,
            multi_config,
            resources,
            sample_rate,
        )?;
    let config = &effective_config;
    let primary = validation_objective(&primary, control);
    let final_objective = primary.clone();

    if config.min_filter_improvement > 0.0 && config.num_filters > 1 {
        return optimize_channel_eq_multi_adaptive_prepared(
            curves,
            config,
            primary,
            optim_params,
            input_normalization,
            sample_rate,
            callback,
            backend,
            control,
        );
    }

    // Setup bounds and initial guess
    let (lower_bounds, upper_bounds) = autoeq_optim::optim::setup::setup_bounds(&optim_params);
    let mut x =
        autoeq_optim::optim::setup::initial_guess(&optim_params, &lower_bounds, &upper_bounds);

    // Clone objective data for potential local refinement
    let primary_for_refine = if config.refine {
        Some(primary.clone())
    } else {
        None
    };

    // Run global optimization
    let (callback, observer_stopped) = latch_observer_stop(callback);
    let stage_index = control.map(EqRunControl::stage_count);
    let global_result = run_optimizer(
        backend,
        &mut x,
        &lower_bounds,
        &upper_bounds,
        primary,
        &optim_params,
        None,
        callback,
        control,
    );
    if let (Some(control), Some(index)) = (control, stage_index)
        && control.stage_count() > index
    {
        control.attach_stage_normalization(index, None, Some(input_normalization.clone()));
    }
    let mut global_evidence = global_result?;
    if observer_stopped.load(std::sync::atomic::Ordering::Acquire) {
        return Err(Box::new(OptimizerStopped));
    }

    if !global_evidence.converged {
        if global_evidence.best_effort {
            log::warn!(
                "  Multi-measurement global optimization did not fully converge: {}",
                global_evidence.status
            );
        } else {
            if let Some(loss) =
                super::misc::resolution_refusal_identity_loss(&final_objective, &global_evidence)
            {
                global_evidence.selected_for_output = false;
                global_evidence.multi_input_normalization = Some(input_normalization);
                return Ok(EqOptimizationResult {
                    filters: Vec::new(),
                    loss,
                    optimizer_evidence: vec![global_evidence],
                    audibility_veto: Vec::new(),
                    veto_adjudication: None,
                    search_checkpoints: Vec::new(),
                });
            }
            return Err(format!(
                "multi-measurement global optimizer produced unusable result: {}",
                global_evidence.status
            )
            .into());
        }
    }
    // Emission-side envelope record: recompute the per-candidate limits from
    // the same objective data and refuse infeasible winners instead of
    // emitting them. Dispatchers already finalize production winners; this
    // attaches the diagnostics and judges mock-backed paths alike.
    crate::evidence_gate::verify_emission_candidate(
        "multi-measurement-global",
        &x,
        &final_objective,
        &optim_params,
        &mut global_evidence,
    )
    .map_err(|reason| {
        format!("multi-measurement global candidate refused at emission: {reason}")
    })?;
    let global_loss = global_evidence
        .objective
        .ok_or("multi-measurement optimizer did not return a finite objective")?;
    let mut optimizer_evidence = vec![global_evidence];

    // Local refinement (COBYLA) to polish the global solution.
    //
    // Local optimizers are not guaranteed to monotonically improve their
    // input — for some seeds the cobyla refine produces a worse point
    // than DE found (regression surfaced by the multi-channel
    // small_stereo_2_2_group QA case after the C-FFI nlopt → pure-Rust
    // cobyla swap). Snapshot the global result and roll back if the
    // refine regresses.
    let _optimizer_loss =
        if let Some(refine_data) = primary_for_refine.filter(|_| !no_search_remaining(control)) {
            log::info!(
                "  Running local refinement ({}) from global loss={:.6}",
                config.local_algo,
                global_loss
            );
            let x_before_refine = x.to_vec();
            let refine_snapshot = refine_data.clone();
            let stage_index = control.map(EqRunControl::stage_count);
            let local_result = run_optimizer(
                backend,
                &mut x,
                &lower_bounds,
                &upper_bounds,
                refine_data,
                &optim_params,
                Some(&optim_params.local_algo),
                None,
                control,
            );
            if let (Some(control), Some(index)) = (control, stage_index)
                && control.stage_count() > index
            {
                control.attach_stage_normalization(index, None, Some(input_normalization.clone()));
            }
            let (mut local_evidence, local_refused) = match local_result {
                Ok(evidence) => (evidence, false),
                Err(error) if error.is::<EqBudgetRefusal>() => (
                    error
                        .downcast::<EqBudgetRefusal>()
                        .expect("checked refusal type")
                        .0,
                    true,
                ),
                Err(error) => return Err(error),
            };
            if !local_evidence.converged {
                log::warn!(
                    "  Multi-measurement local refinement did not fully converge: {}",
                    local_evidence.status
                );
            }
            if !local_refused {
                crate::evidence_gate::verify_emission_candidate(
                    "multi-measurement-refine",
                    &x,
                    &refine_snapshot,
                    &optim_params,
                    &mut local_evidence,
                )
                .map_err(|reason| {
                    format!("multi-measurement refine candidate refused at emission: {reason}")
                })?;
            }
            let local_loss = local_evidence.objective.unwrap_or(f64::INFINITY);
            let use_local = local_evidence.confidence
                != autoeq_optim::optim::OptimizerConfidence::Unusable
                && local_loss < global_loss;
            local_evidence.selected_for_output = use_local;
            optimizer_evidence[0].selected_for_output = !use_local;
            optimizer_evidence.push(local_evidence);
            if use_local {
                log::info!(
                    "  Local refinement: {:.6} -> {:.6} (improved {:.6})",
                    global_loss,
                    local_loss,
                    global_loss - local_loss
                );
                local_loss
            } else {
                log::info!(
                    "  Local refinement did not improve ({:.6} -> {:.6}), keeping global result",
                    global_loss,
                    local_loss
                );
                x.copy_from_slice(&x_before_refine);
                global_loss
            }
        } else {
            global_loss
        };

    let x_after_boost = if let Some(envelope) = &config.max_boost_envelope {
        autoeq_optim::optim::clamp_gains_to_envelope(&x, envelope, optim_params.peq_model)
    } else {
        x.to_vec()
    };
    let x_final = if let Some(envelope) = &config.min_cut_envelope {
        autoeq_optim::optim::clamp_cuts_to_envelope(
            &x_after_boost,
            envelope,
            optim_params.peq_model,
        )
    } else {
        x_after_boost
    };
    let owned = autoeq_optim::optim::OwnedConstraintSpec::from_params(&optim_params)?;
    let final_candidate = autoeq_optim::optim::finalize_candidate(
        "multi-measurement-final",
        &x_final,
        &final_objective,
        &owned.as_spec(),
    )?;
    let x_final = final_candidate.params;
    let final_loss = final_candidate.loss;
    for evidence in &mut optimizer_evidence {
        evidence.multi_input_normalization = Some(input_normalization.clone());
        if evidence.selected_for_output {
            evidence.objective = Some(final_loss);
            evidence.constraint_report = Some(final_candidate.constrained.clone());
        }
    }
    let peq = autoeq_core::x2peq::x2peq(&x_final, sample_rate, optim_params.peq_model);
    let filters: Vec<Biquad> = peq
        .into_iter()
        .map(|(_weight, biquad)| biquad)
        .filter(|b| b.db_gain.abs() >= 0.05)
        .collect();

    log::info!(
        "Multi-measurement EQ optimization ({:?}): {} filters, final loss={:.6}",
        multi_config.strategy,
        filters.len(),
        final_loss
    );

    let (filters, final_loss, audibility_veto, veto_adjudication) =
        apply_veto_postpass_for_objective(filters, final_loss, &final_objective, config, curves);
    let (filters, final_loss) =
        apply_total_boost_postpass_for_objective(filters, final_loss, &final_objective);
    Ok(EqOptimizationResult {
        filters,
        loss: final_loss,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        search_checkpoints: Vec::new(),
    })
}

/// Multi-measurement adaptive path sharing the same prepared joint objective
/// across every filter-count pass.
#[expect(
    clippy::too_many_arguments,
    reason = "preserves the multi-measurement preparation and controlled-run inputs"
)]
fn optimize_channel_eq_multi_adaptive_prepared(
    curves: &[Curve],
    config: &OptimizerConfig,
    objective_data: autoeq_optim::optim::ObjectiveData,
    args_template: autoeq_optim::OptimParams,
    normalization: roomeq_model::MultiInputNormalizationEvidence,
    sample_rate: f64,
    callback: Option<autoeq_optim::optim::OptimProgressCallback>,
    backend: &dyn OptimizerBackend,
    control: Option<&EqRunControl<'_>>,
) -> Result<EqOptimizationResult, Box<dyn Error>> {
    let context = OptimizationPassContext {
        objective_data: &objective_data,
        args_template: &args_template,
        peq_model: args_template.peq_model,
        sample_rate,
        normalization: OptimizationPassNormalization::Multi(&normalization),
    };
    let selection = adaptive_filter_search(&context, config, callback, backend, control)?;
    let (filters, loss, audibility_veto, veto_adjudication) = apply_veto_postpass_for_objective(
        selection.filters,
        selection.loss,
        &objective_data,
        config,
        curves,
    );
    let (filters, loss) = apply_total_boost_postpass_for_objective(filters, loss, &objective_data);
    let mut optimizer_evidence = selection.optimizer_evidence;
    for evidence in &mut optimizer_evidence {
        evidence.multi_input_normalization = Some(normalization.clone());
        if evidence.selected_for_output {
            evidence.objective = Some(loss);
        }
    }
    Ok(EqOptimizationResult {
        filters,
        loss,
        optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        search_checkpoints: Vec::new(),
    })
}

// For S(L)=mean(L)+lambda*Var(L), |delta S| <= mean(epsilon)
// +lambda*(2*sigma(L)*RMS(epsilon)+RMS(epsilon)^2). Centering is a
// nonexpansive weighted projection. No independence/bin-count assumption enters.
fn variance_loss_perturbation_bound(
    losses: &[f64],
    weights: &[f64],
    bounds: &[f64],
    lambda: f64,
) -> Option<f64> {
    if losses.len() != weights.len()
        || bounds.len() != weights.len()
        || !lambda.is_finite()
        || lambda < 0.0
    {
        return None;
    }
    let (mut mass, mut mean, mut squared, mut mean_bound, mut squared_bound) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut active = 0;
    for ((&loss, &weight), &bound) in losses.iter().zip(weights).zip(bounds) {
        if !weight.is_finite() || weight < 0.0 {
            return None;
        }
        if weight == 0.0 {
            continue;
        }
        if !loss.is_finite() || !bound.is_finite() || bound < 0.0 {
            return None;
        }
        active += 1;
        mass += weight;
        let delta = loss - mean;
        mean += weight / mass * delta;
        squared += weight * delta * (loss - mean);
        mean_bound += weight * bound;
        squared_bound += weight * bound * bound;
    }
    if !mass.is_finite() || mass <= 0.0 {
        return None;
    }
    // One active prototype has exactly zero seat variance under any noise.
    if active == 1 {
        let bound = mean_bound / mass;
        return bound.is_finite().then_some(bound);
    }
    let variance = (squared / mass).max(0.0);
    let noise_norm = (squared_bound / mass).sqrt();
    let bound =
        mean_bound / mass + lambda * (2.0 * variance.sqrt() * noise_norm + noise_norm * noise_norm);
    (bound.is_finite() && bound >= 0.0).then_some(bound)
}

fn adaptive_variance_noise_floor(
    data: &autoeq_optim::optim::ObjectiveData,
    previous: &[f64],
    current: &[f64],
) -> Option<Result<f64, String>> {
    let multi = data.multi_objective.as_ref()?;
    if multi.strategy != autoeq_optim::roomeq::MultiMeasurementStrategy::VariancePenalized {
        return None;
    }
    let bounds: Vec<_> = multi
        .objectives
        .iter()
        .zip(&multi.weights)
        .map(|(objective, weight)| {
            if *weight == 0.0 {
                Some(0.0)
            } else {
                objective.captured_loss_perturbation_bound
            }
        })
        .collect::<Option<_>>()?;
    // These scores use the normal controlled validation gate; counters/budgets
    // include them. Refusal cannot authorize an unassessed more complex model.
    let before = autoeq_optim::optim::compute_pareto_objectives(previous, data);
    let after = autoeq_optim::optim::compute_pareto_objectives(current, data);
    Some(
        match (
            variance_loss_perturbation_bound(
                &before,
                &multi.weights,
                &bounds,
                multi.variance_lambda,
            ),
            variance_loss_perturbation_bound(
                &after,
                &multi.weights,
                &bounds,
                multi.variance_lambda,
            ),
        ) {
            (Some(before), Some(after)) if (before + after).is_finite() => Ok(before + after),
            _ => Err(String::from(
                "per-seat validation or finite variance perturbation bound unavailable",
            )),
        },
    )
}

/// Raise adaptive stopping above a captured one-RMS noise perturbation estimate.
///
/// This is an operational search floor, not a confidence interval or listener
/// threshold. For norm-based flat losses, an additive noise magnitude ratio r
/// gives the larger logarithmic perturbation -20 log10(1-r). Twice its weighted
/// norm covers comparing two losses. Asymmetric branches use their largest
/// square-root weight. Do not divide by bin count: adjacent spectral bins are
/// correlated. Missing/invalid companions remain unknown, never zero noise.
fn captured_loss_noise_floor(curve: &Curve, config: &OptimizerConfig) -> Option<f64> {
    if !matches!(config.loss_type.as_str(), "flat" | "headphone_flat")
        || curve.validate("adaptive noise floor").is_err()
    {
        return None;
    }
    let noise = curve.noise_floor_db.as_ref()?;
    let [min_hz, max_hz] = config.active_correction_band();
    let mut bounds = ndarray::Array1::zeros(curve.freq.len());
    let mut supported = 0;
    for (index, &frequency) in curve.freq.iter().enumerate() {
        if frequency < min_hz || frequency > max_hz {
            continue;
        }
        let ratio = 10.0_f64.powf((noise[index] - curve.spl[index]) / 20.0);
        if !ratio.is_finite() || ratio >= 1.0 {
            return None;
        }
        // ln_1p preserves very small noise ratios without rounding 1-r to one.
        bounds[index] = -20.0 * (-ratio).ln_1p() / std::f64::consts::LN_10;
        supported += 1;
    }
    if supported < 2 {
        return None;
    }
    loss_noise_floor_from_bounds(&curve.freq, &bounds, config)
}

// Positive weighted flat/EPA norms are monotone in the absolute perturbation
// envelope; this also supports a power-average bootstrap's per-bin maximum.
fn loss_noise_floor_from_bounds(
    frequencies: &ndarray::Array1<f64>,
    bounds: &ndarray::Array1<f64>,
    config: &OptimizerConfig,
) -> Option<f64> {
    let [min_hz, max_hz] = config.active_correction_band();
    let weight = if config.loss_type == "flat" && config.asymmetric_loss {
        let weights = config.asymmetric_loss_config();
        [
            weights.peak_weight,
            weights.dip_weight,
            weights.bass_peak_weight,
            weights.bass_dip_weight,
        ]
        .into_iter()
        .try_fold(0.0_f64, |maximum, value| {
            (value.is_finite() && value >= 0.0).then_some(maximum.max(value))
        })?
        .sqrt()
    } else {
        1.0
    };
    let epa = config
        .epa_config
        .as_ref()
        .map(crate::config_adapter::to_optimizer_epa)
        .unwrap_or_default();
    // Comparing two hinge penalties can perturb both candidate and baseline
    // spectral norms. Include that extra four-norm bound, independent of the
    // base flat/asymmetric norm; Q-rail costs do not depend on captured noise.
    let epa_bound =
        autoeq_optim::loss::epa::score::epa_flatness(frequencies, bounds, min_hz, max_hz, &epa);
    let floor = 2.0 * weight * autoeq_optim::loss::flat_loss(frequencies, bounds, min_hz, max_hz)
        + 4.0 * epa_bound;
    (floor.is_finite() && floor >= 0.0).then_some(floor)
}

// Fixed nonnegative power averaging (bootstrap or prototype) is monotone and
// translation-equivariant in dB: bounding
// every source by +/-b bounds every resampled average by +/-b. Maximum and
// fractional-tail CVaR are 1-Lipschitz in the vector's infinity norm. Clipping
// the averaged power at the fixed numerical floor is nonexpansive. Keep the
// maximum at EACH frequency; maximum source RMS alone misses disjoint noise
// bands. Bootstrap multiplicity never creates independent capture evidence.
fn power_average_loss_noise_floor(curves: &[Curve], config: &OptimizerConfig) -> Option<f64> {
    let first = curves.first()?;
    if !matches!(config.loss_type.as_str(), "flat" | "headphone_flat") {
        return None;
    }
    let [min_hz, max_hz] = config.active_correction_band();
    let mut bounds = ndarray::Array1::zeros(first.freq.len());
    let mut supported = 0;
    for curve in curves {
        if curve.freq != first.freq || curve.validate("bootstrap noise envelope").is_err() {
            return None;
        }
        let noise = curve.noise_floor_db.as_ref()?;
        supported = 0;
        for (index, &frequency) in curve.freq.iter().enumerate() {
            if !(min_hz..=max_hz).contains(&frequency) {
                continue;
            }
            let ratio = 10.0_f64.powf((noise[index] - curve.spl[index]) / 20.0);
            if !ratio.is_finite() || ratio >= 1.0 {
                return None;
            }
            let bound = -20.0 * (-ratio).ln_1p() / std::f64::consts::LN_10;
            bounds[index] = f64::max(bounds[index], bound);
            supported += 1;
        }
    }
    if supported < 2 {
        return None;
    }
    loss_noise_floor_from_bounds(&first.freq, &bounds, config)
}

fn apply_noise_aware_filter_threshold(
    config: &mut OptimizerConfig,
    curves: &[Curve],
    multi: Option<&MultiMeasurementConfig>,
) {
    // Zero explicitly selects a fixed-count search; noise evidence must not
    // silently switch that request to adaptive optimization.
    if config.min_filter_improvement <= 0.0 || config.num_filters <= 1 {
        return;
    }
    if multi.is_some_and(|multi| {
        multi.rir_prototype.is_none()
            && matches!(
                multi.strategy,
                MultiMeasurementStrategy::VariancePenalized
                    | MultiMeasurementStrategy::SpatialRobustness
            )
    }) {
        log::info!(
            "Adaptive variance noise floor is assessed on each candidate comparison when captured companions support the loss; requested threshold {:.6} remains the lower bound",
            config.min_filter_improvement
        );
        return;
    }
    // Spatial variation is not captured noise. Fixed prototype and bootstrap
    // power averages use the explicit per-frequency capture envelope below.
    let supported_aggregation = multi.is_none_or(|multi| {
        multi.rir_prototype.is_none()
            && matches!(
                multi.strategy,
                MultiMeasurementStrategy::Average
                    | MultiMeasurementStrategy::WeightedSum
                    | MultiMeasurementStrategy::Minimax
            )
    });
    let power_average = multi.is_some_and(|multi| {
        multi.rir_prototype.is_some()
            || multi.strategy == MultiMeasurementStrategy::MinimaxUncertainty
    });
    let floor = if power_average {
        power_average_loss_noise_floor(curves, config)
    } else {
        supported_aggregation
            .then(|| {
                curves
                    .iter()
                    .map(|curve| captured_loss_noise_floor(curve, config))
                    .collect::<Option<Vec<_>>>()
            })
            .flatten()
            .filter(|floors| !floors.is_empty())
            .map(|floors| floors.into_iter().fold(0.0_f64, f64::max))
    };
    if let Some(floor) = floor {
        let requested = config.min_filter_improvement;
        config.min_filter_improvement = requested.max(floor);
        log::info!(
            "Adaptive noise floor: one-RMS loss perturbation comparison={floor:.6}, requested={requested:.6}, effective={:.6}; not a confidence interval",
            config.min_filter_improvement
        );
    } else {
        log::info!(
            "Adaptive noise floor unavailable: captured noise companions or loss uncertainty propagation missing; retaining requested threshold {:.6}",
            config.min_filter_improvement
        );
    }
}

#[cfg(test)]
mod adaptive_noise_tests {
    use super::*;
    use autoeq_optim::OptimParams;
    use autoeq_optim::optim::ObjectiveData;
    use ndarray::Array1;

    fn noise_curve(snr_db: f64, samples: usize) -> Curve {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 2000.0_f64.log10(), samples);
        Curve {
            spl: Array1::from_elem(samples, 80.0),
            noise_floor_db: Some(Array1::from_elem(samples, 80.0 - snr_db)),
            freq,
            ..Curve::default()
        }
    }

    #[test]
    fn adaptive_noise_floor_uses_actual_band_level_and_grid_measure() {
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            asymmetric_loss: false,
            ..Default::default()
        };
        let expected = -120.0 * 0.99_f64.log10();
        for samples in [32, 4096] {
            let mut curve = noise_curve(40.0, samples);
            let floor = captured_loss_noise_floor(&curve, &config).unwrap();
            assert!((floor - expected).abs() < 1e-12);
            curve.spl += 17.0;
            *curve.noise_floor_db.as_mut().unwrap() += 17.0;
            assert!((captured_loss_noise_floor(&curve, &config).unwrap() - floor).abs() < 1e-12);
        }
        let mut narrowed = config.clone();
        narrowed.correction_band = Some(roomeq_model::CorrectionBandPolicy {
            min_hz: 100.0,
            max_hz: 500.0,
            allow_natural_rolloff: false,
        });
        // Out-of-band poor SNR must not raise a bass-only search floor.
        let mut curve = noise_curve(40.0, 128);
        for (index, &frequency) in curve.freq.iter().enumerate() {
            if !(100.0..=500.0).contains(&frequency) {
                curve.noise_floor_db.as_mut().unwrap()[index] = 79.0;
            }
        }
        assert!((captured_loss_noise_floor(&curve, &narrowed).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn adaptive_noise_floor_keeps_unknown_and_fixed_count_requests_distinct() {
        let base = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            ..Default::default()
        };
        let known = noise_curve(20.0, 128);
        let mut missing = known.clone();
        missing.noise_floor_db = None;
        let mut invalid = known.clone();
        invalid.noise_floor_db.as_mut().unwrap()[50] = 80.0;
        for curve in [&missing, &invalid] {
            assert!(captured_loss_noise_floor(curve, &base).is_none());
            let mut config = base.clone();
            apply_noise_aware_filter_threshold(&mut config, std::slice::from_ref(curve), None);
            assert_eq!(config.min_filter_improvement, base.min_filter_improvement);
        }
        let mut fixed = base.clone();
        fixed.min_filter_improvement = 0.0;
        apply_noise_aware_filter_threshold(&mut fixed, std::slice::from_ref(&known), None);
        assert_eq!(fixed.min_filter_improvement, 0.0);
        let mut multi = base.clone();
        apply_noise_aware_filter_threshold(
            &mut multi,
            &[known.clone(), noise_curve(60.0, 128)],
            Some(&MultiMeasurementConfig::default()),
        );
        assert!(multi.min_filter_improvement > 1.0);
        let mut partial = base.clone();
        apply_noise_aware_filter_threshold(
            &mut partial,
            &[known, missing],
            Some(&MultiMeasurementConfig::default()),
        );
        assert_eq!(partial.min_filter_improvement, base.min_filter_improvement);
    }

    #[test]
    fn bootstrap_noise_floor_propagates_disjoint_capture_noise_without_dividing_by_resamples() {
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            ..Default::default()
        };
        let mut first = noise_curve(60.0, 128);
        let mut second = first.clone();
        for index in 0..first.freq.len() {
            first.noise_floor_db.as_mut().unwrap()[index] =
                80.0 - if index < 64 { 20.0 } else { 60.0 };
            second.noise_floor_db.as_mut().unwrap()[index] =
                80.0 - if index >= 64 { 20.0 } else { 60.0 };
        }
        let curves = [first.clone(), second.clone()];
        let floor = power_average_loss_noise_floor(&curves, &config).unwrap();
        let maximum_source = curves
            .iter()
            .map(|curve| captured_loss_noise_floor(curve, &config).unwrap())
            .fold(0.0_f64, f64::max);
        assert!(
            floor > maximum_source,
            "disjoint per-bin envelopes cannot collapse to maximum source RMS"
        );
        let duplicates = [first.clone(), second.clone(), first.clone(), second.clone()];
        assert_eq!(
            floor,
            power_average_loss_noise_floor(&duplicates, &config).unwrap()
        );
        for alpha in [None, Some(0.25), Some(0.75)] {
            let multi = MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::MinimaxUncertainty,
                bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                    num_resamples: 64,
                    scalarisation: if alpha.is_some() {
                        roomeq_model::BootstrapScalarisation::Cvar
                    } else {
                        roomeq_model::BootstrapScalarisation::WorstCase
                    },
                    cvar_alpha: alpha.unwrap_or(1.0),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut effective = config.clone();
            apply_noise_aware_filter_threshold(&mut effective, &curves, Some(&multi));
            assert_eq!(effective.min_filter_improvement, floor);
            let (_, _, prepared, _) = prepare_multi_measurement_objective_recorded(
                &curves,
                &config,
                &MultiMeasurementConfig {
                    bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                        num_resamples: 8,
                        ..multi.bootstrap_uncertainty.clone().unwrap()
                    }),
                    ..multi
                },
                None,
                48_000.0,
            )
            .expect("actual bootstrap preparation retains the captured-noise floor");
            assert!(prepared.min_filter_improvement >= floor);
        }
        // Independently propagate adversarial per-capture perturbations through
        // the actual power-average implementation, including duplicate draws.
        let bound = -20.0 * (-0.1_f64).ln_1p() / std::f64::consts::LN_10;
        for indices in [[0, 0], [0, 1], [1, 1]] {
            let originals = [curves[indices[0]].clone(), curves[indices[1]].clone()];
            let mut perturbed = originals.clone();
            for (draw, curve) in perturbed.iter_mut().enumerate() {
                for index in 0..curve.spl.len() {
                    let ratio = 10.0_f64.powf(
                        (curve.noise_floor_db.as_ref().unwrap()[index] - curve.spl[index]) / 20.0,
                    );
                    let delta = -20.0 * (-ratio).ln_1p() / std::f64::consts::LN_10;
                    curve.spl[index] += if (index + draw) % 2 == 0 {
                        delta
                    } else {
                        -delta
                    };
                }
            }
            let before = roomeq_analysis::spatial_robustness::rms_average(&originals);
            let after = roomeq_analysis::spatial_robustness::rms_average(&perturbed);
            for (before, after) in before.spl.iter().zip(&after.spl) {
                assert!((after - before).abs() <= bound + 1e-12);
            }
        }
        let mut missing = second;
        missing.noise_floor_db = None;
        assert!(power_average_loss_noise_floor(&[first, missing], &config).is_none());
    }

    #[test]
    fn variance_noise_bound_covers_adversarial_weighted_loss_perturbations() {
        let losses = [1.0, 4.0, 10.0];
        let weights = [0.7, 0.2, 0.1];
        let bounds = [0.1, 0.4, 0.8];
        let risk = |values: &[f64], lambda: f64| {
            let mean: f64 = values
                .iter()
                .zip(weights)
                .map(|(value, weight)| value * weight)
                .sum();
            mean + lambda
                * values
                    .iter()
                    .zip(weights)
                    .map(|(value, weight)| weight * (value - mean).powi(2))
                    .sum::<f64>()
        };
        for lambda in [0.0, 1.0, 10.0] {
            let bound =
                variance_loss_perturbation_bound(&losses, &weights, &bounds, lambda).unwrap();
            for signs in 0..8 {
                let perturbed: Vec<_> = losses
                    .iter()
                    .zip(bounds)
                    .enumerate()
                    .map(|(index, (loss, delta))| {
                        loss + if signs & (1 << index) == 0 {
                            delta
                        } else {
                            -delta
                        }
                    })
                    .collect();
                assert!((risk(&perturbed, lambda) - risk(&losses, lambda)).abs() <= bound + 1e-12);
            }
            let shifted: Vec<_> = losses.iter().map(|loss| loss + 1000.0).collect();
            assert!(
                (variance_loss_perturbation_bound(&shifted, &weights, &bounds, lambda).unwrap()
                    - bound)
                    .abs()
                    < 1e-10,
                "shared candidate-only penalties must not inflate seat dispersion"
            );
        }
        assert!(
            variance_loss_perturbation_bound(&losses, &[0.7, -0.2, 0.5], &bounds, 1.0).is_none()
        );
        assert!(variance_loss_perturbation_bound(&losses, &weights, &bounds, f64::NAN).is_none());
        assert!(
            variance_loss_perturbation_bound(&[1.0, f64::INFINITY, 10.0], &weights, &bounds, 1.0)
                .is_none()
        );
    }

    #[test]
    fn prepared_variance_noise_floor_uses_original_capture_bounds_and_actual_candidates() {
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            ..Default::default()
        };
        let first = noise_curve(40.0, 128);
        let mut second = first.clone();
        for (index, &frequency) in second.freq.iter().enumerate() {
            second.spl[index] += 6.0 * (-((frequency / 100.0).log2() / 0.5).powi(2)).exp();
        }
        second.noise_floor_db = Some(&second.spl - 40.0);
        for strategy in [
            MultiMeasurementStrategy::VariancePenalized,
            MultiMeasurementStrategy::SpatialRobustness,
        ] {
            let multi = MultiMeasurementConfig {
                strategy,
                variance_lambda: 2.0,
                ..Default::default()
            };
            let (objective, _, _, _) = prepare_multi_measurement_objective_recorded(
                &[first.clone(), second.clone()],
                &config,
                &multi,
                None,
                48_000.0,
            )
            .unwrap();
            let children = &objective.multi_objective.as_ref().unwrap().objectives;
            assert!(
                children
                    .iter()
                    .all(|child| child.captured_loss_perturbation_bound.is_some())
            );
            let identity = [100.0_f64.log10(), 0.5, 0.0];
            let correction = [100.0_f64.log10(), 0.5, -3.0];
            let floor = adaptive_variance_noise_floor(&objective, &identity, &correction)
                .unwrap()
                .unwrap();
            assert!(
                floor > captured_loss_noise_floor(&first, &config).unwrap(),
                "variance sensitivity increases the scalar comparison bound"
            );
            assert!(
                adaptive_variance_noise_floor(&objective, &identity, &[f64::NAN, 0.5, -3.0])
                    .unwrap()
                    .is_err(),
                "known noise evidence cannot authorize an unassessed candidate"
            );
            let mut missing = objective.clone();
            missing.multi_objective.as_mut().unwrap().objectives[1]
                .captured_loss_perturbation_bound = None;
            assert!(adaptive_variance_noise_floor(&missing, &identity, &correction).is_none());
        }
    }

    #[test]
    fn prototype_noise_bound_survives_collapse_without_fabricated_companions() {
        use roomeq_model::rir_prototype_config::{
            DirectivityModel, DistanceWeightMode, RirPrototypeConfig,
        };
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            ..Default::default()
        };
        let first = noise_curve(20.0, 128);
        let mut second = noise_curve(60.0, 128);
        second.spl += 6.0;
        *second.noise_floor_db.as_mut().unwrap() += 6.0;
        let curves = [first.clone(), second.clone()];
        let floor = power_average_loss_noise_floor(&curves, &config).unwrap();
        for strategy in [
            MultiMeasurementStrategy::Average,
            MultiMeasurementStrategy::VariancePenalized,
            MultiMeasurementStrategy::MinimaxUncertainty,
        ] {
            let prototype = RirPrototypeConfig {
                reference_position: [0.0, 0.0, 0.0],
                source_position: [0.0, 2.0, 0.0],
                microphone_positions: vec![[0.0, 0.1, 0.0], [0.4, 0.1, 0.0]],
                distance_mode: DistanceWeightMode::Uniform,
                directivity: DirectivityModel::SphericalHead { radius_m: 0.09 },
                frequency_dependent_directivity: true,
            };
            let multi = MultiMeasurementConfig {
                strategy,
                rir_prototype: Some(prototype.clone()),
                variance_lambda: 100.0,
                bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                    num_resamples: 8,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let (objective, _, prepared, _) = prepare_multi_measurement_objective_recorded(
                &curves, &config, &multi, None, 48_000.0,
            )
            .unwrap();
            assert!(prepared.min_filter_improvement >= floor);
            for child in &objective.multi_objective.as_ref().unwrap().objectives {
                assert_eq!(child.captured_loss_perturbation_bound, Some(floor * 0.5));
                let input = child.input_curve.as_ref().unwrap();
                assert!(input.noise_floor_db.is_none() && input.phase.is_none());
            }
            if strategy == MultiMeasurementStrategy::VariancePenalized {
                let identity = [100.0_f64.log10(), 0.5, 0.0];
                assert!(
                    (adaptive_variance_noise_floor(&objective, &identity, &identity)
                        .unwrap()
                        .unwrap()
                        - floor)
                        .abs()
                        < 1e-12,
                    "one active prototype has no seat-variance noise term even at lambda100"
                );
            }
            // Independently perturb the actual geometric/directivity-weighted
            // prototype builder; fixed nonnegative weights preserve the envelope.
            let before = build_weighted_prototype_with_capture(&curves, &prototype, None).unwrap();
            let mut perturbed = curves.clone();
            let maximum = -20.0 * (-0.1_f64).ln_1p() / std::f64::consts::LN_10;
            for (source, curve) in perturbed.iter_mut().enumerate() {
                let ratio = if source == 0 { 0.1_f64 } else { 0.001_f64 };
                let bound = -20.0 * (-ratio).ln_1p() / std::f64::consts::LN_10;
                for (index, level) in curve.spl.iter_mut().enumerate() {
                    *level += if (index + source) % 2 == 0 {
                        bound
                    } else {
                        -bound
                    };
                }
            }
            let after =
                build_weighted_prototype_with_capture(&perturbed, &prototype, None).unwrap();
            for (before, after) in before.curve.spl.iter().zip(&after.curve.spl) {
                assert!((after - before).abs() <= maximum + 1e-12);
            }
            let mut missing = second.clone();
            missing.noise_floor_db = None;
            let (unknown, _, prepared, _) = prepare_multi_measurement_objective_recorded(
                &[first.clone(), missing],
                &config,
                &multi,
                None,
                48_000.0,
            )
            .unwrap();
            assert_eq!(
                prepared.min_filter_improvement,
                config.min_filter_improvement
            );
            assert!(
                unknown
                    .multi_objective
                    .unwrap()
                    .objectives
                    .iter()
                    .all(|child| child.captured_loss_perturbation_bound.is_none())
            );
        }
    }

    #[test]
    fn unsupported_highpass_model_bandwidth_returns_flagged_uncorrected_response() {
        let curve = Curve {
            freq: Array1::from_vec(vec![20.0, 40.0, 80.0, 160.0]),
            spl: Array1::from_vec(vec![80.0, 82.0, 84.0, 86.0]),
            ..Default::default()
        };
        let config = OptimizerConfig {
            algorithm: "autoeq:de".into(),
            peq_model: "hp-pk".into(),
            min_freq: 20.0,
            max_freq: 160.0,
            min_q: 0.5,
            max_q: 6.0,
            num_filters: 1,
            max_iter: 32,
            population: 8,
            seed: Some(17),
            psychoacoustic: false,
            asymmetric_loss: false,
            refine: false,
            min_filter_improvement: 0.0,
            ..Default::default()
        };
        let result = optimize_channel_eq_inner(
            &curve, &config, None, 48_000.0, Some(83.0), None, None,
            &RealOptimizerBackend::new(),
        ).expect("unwarranted resonant model keeps a flagged identity rather than an empty-handed failure");
        assert!(result.filters.is_empty());
        assert!(result.loss.is_finite());
        assert!(
            result
                .optimizer_evidence
                .iter()
                .any(|evidence| evidence.status.contains("measurement resolution"))
        );
        assert!(
            result
                .optimizer_evidence
                .iter()
                .all(|evidence| !evidence.selected_for_output && !evidence.converged)
        );
    }

    struct ExactPeakCuts;
    impl OptimizerBackend for ExactPeakCuts {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            for (index, parameters) in x.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                parameters.copy_from_slice(&[
                    [60.0_f64, 400.0, 1500.0][index].log10(),
                    2.0,
                    if index < 2 { -1.0 } else { 0.0 },
                ]);
            }
            assert_eq!(params.peq_model, PeqModel::Pk);
            Ok((
                "exact captured peak cuts".into(),
                autoeq_optim::optim::compute_base_fitness(x, &objective),
            ))
        }
        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            lower: &[f64],
            upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            mut callback: autoeq_optim::optim::OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.optimize_filters(x, lower, upper, objective, params);
            if let Ok((_, loss)) = &result {
                callback(1, *loss, None);
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            lower: &[f64],
            upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.optimize_filters(x, lower, upper, objective, params)
        }
    }

    #[test]
    fn adaptive_variance_noise_stops_extra_fit_but_keeps_clean_capture_benefit() {
        let mut curve = noise_curve(20.0, 256);
        // Independent per-seat level centering changes the target reference.
        // Four-dB peaks leave useful residual for each one-dB backend cut.
        let cuts = [60.0_f64.log10(), 2.0, -4.0, 400.0_f64.log10(), 2.0, -4.0];
        curve.spl = 80.0 - autoeq_optim::x2peq::x2spl(&curve.freq, &cuts, 48_000.0, PeqModel::Pk);
        curve.coherence = Some(Array1::from_elem(curve.freq.len(), 0.99));
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            psychoacoustic: false,
            asymmetric_loss: false,
            refine: false,
            ..Default::default()
        };
        let multi = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::VariancePenalized,
            variance_lambda: 2.0,
            ..Default::default()
        };
        let mut counts = Vec::new();
        let mut details = Vec::new();
        for snr in [20.0, 100.0] {
            curve.noise_floor_db = Some(&curve.spl - snr);
            let (objective, params, effective, normalization) =
                prepare_multi_measurement_objective_recorded(
                    &[curve.clone(), curve.clone()],
                    &config,
                    &multi,
                    None,
                    48_000.0,
                )
                .unwrap();
            let context = OptimizationPassContext {
                objective_data: &objective,
                args_template: &params,
                peq_model: params.peq_model,
                sample_rate: 48_000.0,
                normalization: OptimizationPassNormalization::Multi(&normalization),
            };
            let selection =
                adaptive_filter_search(&context, &effective, None, &ExactPeakCuts, None).unwrap();
            counts.push(selection.filters.len());
            details.push((snr, selection.loss, selection.optimizer_evidence));
        }
        assert_eq!(
            counts,
            [1, 2],
            "variance-aware stopping must keep qualified clean-capture benefit: {details:?}"
        );
    }

    #[test]
    fn adaptive_noise_floor_stops_extra_peak_fit_below_capture_noise() {
        let mut curve = noise_curve(20.0, 256);
        let cuts = [60.0_f64.log10(), 2.0, -1.0, 400.0_f64.log10(), 2.0, -1.0];
        curve.spl = 80.0 - autoeq_optim::x2peq::x2spl(&curve.freq, &cuts, 48_000.0, PeqModel::Pk);
        curve.noise_floor_db = Some(&curve.spl - 20.0);
        curve.coherence = Some(Array1::from_elem(curve.freq.len(), 0.99));
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2000.0,
            min_filter_improvement: 0.01,
            num_filters: 3,
            psychoacoustic: false,
            asymmetric_loss: false,
            refine: false,
            ..Default::default()
        };
        let noisy = optimize_channel_eq_inner(
            &curve,
            &config,
            None,
            48_000.0,
            Some(80.0),
            None,
            None,
            &ExactPeakCuts,
        )
        .unwrap();
        curve.noise_floor_db = Some(&curve.spl - 100.0);
        let clean = optimize_channel_eq_inner(
            &curve,
            &config,
            None,
            48_000.0,
            Some(80.0),
            None,
            None,
            &ExactPeakCuts,
        )
        .unwrap();
        assert_eq!(noisy.filters.len(), 1);
        assert_eq!(
            clean.filters.len(),
            2,
            "clean loss={} noisy loss={} evidence={:?}",
            clean.loss,
            noisy.loss,
            clean.optimizer_evidence
        );
        assert!(noisy.loss > clean.loss + config.min_filter_improvement);
    }
}

fn uncertainty_scaled_optimizer_config(
    config: &OptimizerConfig,
    quality: &autoeq_optim::measurements::MeasurementQualityReport,
) -> OptimizerConfig {
    let mut scaled = config.clone();
    let scale = quality.correction_depth_scale.clamp(0.0, 1.0);
    scaled.min_db = config.min_db * scale;
    scaled.max_db = config.max_db * scale;
    if scale < 1.0 {
        log::info!(
            "Measurement confidence {:?} limits correction depth to {:.0}%: [{:.1}, {:.1}] dB -> [{:.1}, {:.1}] dB",
            quality.quality,
            scale * 100.0,
            config.min_db,
            config.max_db,
            scaled.min_db,
            scaled.max_db,
        );
    }
    scaled
}

#[cfg(test)]
mod pruning_workflow_tests {
    use super::*;
    use autoeq_optim::OptimParams;
    use autoeq_optim::optim::{ObjectiveData, OptimProgressCallback};
    use math_audio_iir_fir::BiquadFilterType;
    use ndarray::Array1;

    struct MicroFilters;

    impl OptimizerBackend for MicroFilters {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower: &[f64],
            _upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            let peq: Vec<_> = [40.0, 120.0]
                .into_iter()
                .take(params.num_filters)
                .map(|frequency| {
                    (
                        1.0,
                        Biquad::new(BiquadFilterType::Peak, frequency, 48000.0, 1.0, -0.1),
                    )
                })
                .collect();
            x.copy_from_slice(&autoeq_core::x2peq::peq2x(&peq, objective.peq_model));
            assert!(
                x.iter()
                    .zip(_lower)
                    .zip(_upper)
                    .all(|((&value, &lo), &hi)| value >= lo && value <= hi)
            );
            Ok((
                String::from("converged"),
                autoeq_optim::optim::compute_base_fitness(x, &objective),
            ))
        }

        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            lower: &[f64],
            upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            mut callback: OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.optimize_filters(x, lower, upper, objective, params);
            if let Ok((_, loss)) = &result {
                callback(1, *loss, None);
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            lower: &[f64],
            upper: &[f64],
            objective: ObjectiveData,
            params: &OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.optimize_filters(x, lower, upper, objective, params)
        }
    }

    fn curves() -> Vec<Curve> {
        let frequencies = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 101);
        [0.0, 3.0]
            .into_iter()
            .map(|seat_offset| Curve {
                freq: frequencies.clone(),
                spl: frequencies.mapv(|frequency| {
                    seat_offset + 0.5 * (-((frequency / 80.0).log2() / 0.7).powi(2)).exp()
                }),
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn routed_training_preparation_preserves_target_loss_and_controls() {
        let mut curves = curves();
        curves.truncate(1);
        let frequencies = curves[0].freq.clone();
        let target = Curve {
            freq: frequencies.clone(),
            spl: frequencies.mapv(|frequency| 2.5 * (frequency / 1000.0).log10()),
            ..Default::default()
        };
        let resources = EqResources {
            target: Some(super::super::resources::PreparedEqTarget::Curve(Box::new(
                target,
            ))),
            ..Default::default()
        };
        let mut optimizer = config(1, true);
        optimizer.loss_type = String::from("flat");
        optimizer.asymmetric_loss = true;
        optimizer.psychoacoustic = true;
        optimizer.audibility_deadband = Some(roomeq_model::AudibilityDeadbandConfig::default());
        optimizer.smoothness_penalty = Some(
            serde_json::from_value(serde_json::json!({
                "tv2_weight": 0.001,
                "schroeder_hz": 200.0,
                "modal_weight_scale": 0.1,
                "exponent": 1.0
            }))
            .unwrap(),
        );

        let (prepared, params, _, _) = prepare_multi_measurement_objective_recorded(
            &curves,
            &optimizer,
            &MultiMeasurementConfig::default(),
            Some(&resources),
            48_000.0,
        )
        .unwrap();
        let seat = &prepared.multi_objective.as_ref().unwrap().objectives[0];

        let mut without_psychoacoustics = optimizer.clone();
        without_psychoacoustics.psychoacoustic = false;
        let (unprocessed, _, _, _) = prepare_multi_measurement_objective_recorded(
            &curves,
            &without_psychoacoustics,
            &MultiMeasurementConfig::default(),
            Some(&resources),
            48_000.0,
        )
        .unwrap();
        let unprocessed_seat = &unprocessed.multi_objective.as_ref().unwrap().objectives[0];
        let preprocessing_delta = (&*seat.deviation - &*unprocessed_seat.deviation)
            .mapv(|value| value.powi(2))
            .sum()
            .sqrt();

        assert_eq!(seat.loss_type, LossType::SpeakerFlatAsymmetric);
        assert!(seat.target.iter().any(|value| value.abs() > 0.1));
        assert!(preprocessing_delta > 1e-3);
        assert!(seat.audibility_deadband.is_some());
        assert_eq!(seat.smooth, params.smooth);
        assert_eq!(seat.smooth_n, params.smooth_n);
        let configured_penalty = seat.smoothness_penalty.as_ref().unwrap();
        assert_eq!(configured_penalty.tv2_weight, 0.001);
        assert_eq!(configured_penalty.schroeder_hz, Some(200.0));
        assert_eq!(configured_penalty.modal_weight_scale, 0.1);
        assert_eq!(configured_penalty.exponent, 1.0);
    }

    fn config(measurement_count: usize, report_only: bool) -> OptimizerConfig {
        let ids: Vec<_> = (0..measurement_count)
            .map(|index| format!("seat-{index}"))
            .collect();
        let evaluation = serde_json::from_value(serde_json::json!({
            "version": "spectral-v1",
            "measurement_ids": ids,
            "programmes": [
                {"id": "flat", "frequencies_hz": [20, 20000], "spectrum_db": [0, 0]},
                {"id": "music", "frequencies_hz": [20, 20000], "spectrum_db": [0, -9]}
            ],
            "listening_levels_phon": [55, 85]
        }))
        .unwrap();
        OptimizerConfig {
            algorithm: String::from("autoeq:de"),
            num_filters: 2,
            max_iter: 25,
            refine: false,
            min_filter_improvement: 0.0,
            filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                report_only,
                allow_enforcement_with_experimental_proxy: !report_only,
                ..Default::default()
            }),
            pruning_budget: Some(roomeq_model::PruningBudget {
                aggregation: roomeq_model::BudgetAggregation::Max,
                evaluation: Some(evaluation),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn qa_roomeq_pruning_conditions_native_optimizer_entry_matrix() {
        let curves = curves();
        // The third row deliberately gives seat 1 zero optimizer weight. It must
        // still appear in every pruning assessment, independently of scalarization.
        let strategies = [
            None,
            Some(MultiMeasurementStrategy::Average),
            Some(MultiMeasurementStrategy::WeightedSum),
        ];
        for strategy in strategies {
            let count = if strategy.is_some() { 2 } else { 1 };
            let mut reference = None;
            for report_only in [true, false] {
                let config = config(count, report_only);
                let result = if let Some(strategy) = strategy {
                    optimize_channel_eq_multi_inner(
                        &curves,
                        &config,
                        &MultiMeasurementConfig {
                            strategy,
                            weights: Some(vec![1.0, 0.0]),
                            ..Default::default()
                        },
                        None,
                        48000.0,
                        None,
                        &MicroFilters,
                    )
                    .unwrap()
                } else {
                    optimize_channel_eq_inner(
                        &curves[0],
                        &config,
                        None,
                        48000.0,
                        Some(0.0),
                        None,
                        None,
                        &MicroFilters,
                    )
                    .unwrap()
                };
                assert_eq!(result.audibility_veto.len(), 2);
                assert_eq!(
                    result.filters.len(),
                    if report_only { 2 } else { 0 },
                    "{strategy:?}: {:?}",
                    result.audibility_veto
                );
                let ids = config
                    .pruning_budget
                    .as_ref()
                    .unwrap()
                    .evaluation
                    .as_ref()
                    .unwrap()
                    .condition_ids()
                    .unwrap();
                for verdict in &result.audibility_veto {
                    for id in &ids {
                        assert!(
                            verdict.acceptance.reason.contains(id),
                            "missing {id} in {:?}",
                            verdict.acceptance
                        );
                        assert!(verdict.acceptance.provenance.calibration.contains(id));
                    }
                    assert_eq!(verdict.enforced, !report_only);
                    assert_eq!(
                        verdict.acceptance.confidence,
                        roomeq_model::AssessmentConfidence::Low
                    );
                }
                let summary = result.veto_adjudication.unwrap();
                if report_only {
                    reference = Some(summary.f0_reference_id);
                } else {
                    assert_eq!(reference.as_ref(), Some(&summary.f0_reference_id));
                }
                assert!(result.loss.is_finite());
            }
        }
    }

    #[test]
    fn qa_roomeq_pruning_conditions_native_optimizer_retains_unresolved_seat() {
        let curves = curves();
        let config = config(2, false);
        let result = optimize_channel_eq_inner(
            &curves[0],
            &config,
            None,
            48000.0,
            Some(0.0),
            None,
            None,
            &MicroFilters,
        )
        .unwrap();
        assert_eq!(result.filters.len(), 2);
        assert!(result.audibility_veto.iter().all(|verdict| {
            !verdict.enforced
                && verdict.acceptance.outcome == roomeq_model::ReportOutcome::InsufficientEvidence
        }));
        assert!(!result.veto_adjudication.unwrap().enforced);
    }
}

#[cfg(test)]
mod processing_mode_tests {
    use super::*;
    use ndarray::Array1;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::mixed_phase::MixedPhaseConfig;
    use roomeq_model::{FirConfig, ProcessingMode};

    fn make_simple_room_curve() -> Curve {
        let n = 100;
        let log_min = 20.0_f64.ln();
        let log_max = 20000.0_f64.ln();
        let freqs: Vec<f64> = (0..n)
            .map(|i| (log_min + (log_max - log_min) * i as f64 / (n - 1) as f64).exp())
            .collect();
        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| 10.0 * (-((f.log2() - 80.0_f64.log2()).powi(2) / 0.3).exp()))
            .collect();
        Curve {
            freq: Array1::from_vec(freqs),
            spl: Array1::from_vec(spl),
            phase: None,
            ..Default::default()
        }
    }

    fn make_room_curve_with_phase() -> Curve {
        let n = 100;
        let log_min = 20.0_f64.ln();
        let log_max = 20000.0_f64.ln();
        let freqs: Vec<f64> = (0..n)
            .map(|i| (log_min + (log_max - log_min) * i as f64 / (n - 1) as f64).exp())
            .collect();
        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| 10.0 * (-((f.log2() - 80.0_f64.log2()).powi(2) / 0.3).exp()))
            .collect();
        // Add minimum phase (negative group delay = phase leading)
        let phase: Vec<f64> = freqs
            .iter()
            .map(|&f| -30.0 * (f / 1000.0).log10())
            .collect();
        Curve {
            freq: Array1::from_vec(freqs),
            spl: Array1::from_vec(spl),
            phase: Some(Array1::from_vec(phase)),
            ..Default::default()
        }
    }

    #[derive(Default)]
    struct RefinementAdmissionBackend {
        refinement_calls: AtomicUsize,
    }

    impl OptimizerBackend for RefinementAdmissionBackend {
        fn optimize_filters(
            &self,
            x: &mut [f64],
            _lower_bounds: &[f64],
            _upper_bounds: &[f64],
            objective: autoeq_optim::optim::ObjectiveData,
            _params: &autoeq_optim::OptimParams,
        ) -> Result<(String, f64), (String, f64)> {
            Ok((
                String::from("test optimizer completed"),
                autoeq_optim::optim::compute_fitness_penalties_ref(x, &objective),
            ))
        }

        fn optimize_filters_with_callback(
            &self,
            x: &mut [f64],
            lower_bounds: &[f64],
            upper_bounds: &[f64],
            objective: autoeq_optim::optim::ObjectiveData,
            params: &autoeq_optim::OptimParams,
            mut callback: autoeq_optim::optim::OptimProgressCallback,
        ) -> Result<(String, f64), (String, f64)> {
            let result = self.optimize_filters(x, lower_bounds, upper_bounds, objective, params);
            if let Ok((_, loss)) = &result
                && matches!(
                    callback(1, *loss, None),
                    autoeq_optim::de::CallbackAction::Stop
                )
                && let Some(first_parameter) = x.first_mut()
            {
                // If emission validation runs before the stop check, this
                // invalid result will mask the requested cancellation.
                *first_parameter = f64::NAN;
            }
            result
        }

        fn optimize_filters_with_algo_override(
            &self,
            x: &mut [f64],
            lower_bounds: &[f64],
            upper_bounds: &[f64],
            objective: autoeq_optim::optim::ObjectiveData,
            params: &autoeq_optim::OptimParams,
            _algorithm: Option<&str>,
        ) -> Result<(String, f64), (String, f64)> {
            self.refinement_calls.fetch_add(1, Ordering::Relaxed);
            self.optimize_filters(x, lower_bounds, upper_bounds, objective, params)
        }
    }

    fn observer_test_config(num_filters: usize, min_filter_improvement: f64) -> OptimizerConfig {
        OptimizerConfig {
            algorithm: String::from("autoeq:de"),
            strategy: String::from("lshade"),
            num_filters,
            max_iter: 64,
            population: 8,
            seed: Some(7),
            refine: true,
            min_filter_improvement,
            psychoacoustic: false,
            ..OptimizerConfig::default()
        }
    }

    #[test]
    fn bootstrap_mask_uses_standard_deviation_not_confidence_interval_width() {
        let freq = ndarray::array![100.0, 1_000.0];
        let curve = |levels: ndarray::Array1<f64>| Curve {
            freq: freq.clone(),
            spl: levels,
            ..Curve::default()
        };
        let bootstrap = spatial_robustness::BootstrapBand {
            lower: curve(ndarray::array![-10.0, -10.0]),
            median: curve(ndarray::array![0.0, 0.0]),
            upper: curve(ndarray::array![10.0, 10.0]),
            per_bin_std: ndarray::array![0.0, 0.0],
        };
        let config = SpatialRobustnessConfig {
            transition_width_db: 0.0,
            ..SpatialRobustnessConfig::default()
        };

        let actual = bootstrap_uncertainty_depth(&freq, &bootstrap, &config);
        let expected =
            spatial_robustness::correction_depth_mask(&freq, &bootstrap.per_bin_std, &config);
        let obsolete_ci_width = &bootstrap.upper.spl - &bootstrap.lower.spl;
        let wrong = spatial_robustness::correction_depth_mask(&freq, &obsolete_ci_width, &config);

        assert_eq!(actual, expected);
        assert_ne!(actual, wrong);
        assert!(actual.iter().all(|depth| (*depth - 1.0).abs() <= 1e-12));
    }

    #[test]
    fn zero_filter_config_returns_identity_without_running_backend() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:cmaes".to_string(),
            num_filters: 0,
            refine: true,
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq_detailed(&curve, &config, None, 48_000.0).unwrap();

        assert!(result.filters.is_empty());
        assert!(result.optimizer_evidence.is_empty());
        assert!(result.loss.is_finite());
    }

    #[test]
    fn measurement_uncertainty_scales_optimizer_gain_bounds() {
        let config = OptimizerConfig {
            min_db: -12.0,
            max_db: 8.0,
            ..OptimizerConfig::default()
        };
        let quality =
            autoeq_optim::measurements::assess_measurement_quality(&make_simple_room_curve());
        assert_eq!(quality.correction_depth_scale, 0.75);

        let scaled = uncertainty_scaled_optimizer_config(&config, &quality);
        assert_eq!(scaled.min_db, -9.0);
        assert_eq!(scaled.max_db, 6.0);
    }

    /// Test LowLatency mode (IIR only) - default processing mode
    #[test]
    fn test_processing_mode_lowlatency_config() {
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            ..OptimizerConfig::default()
        };
        assert_eq!(config.processing_mode, ProcessingMode::LowLatency);
    }

    /// Tilt stage fits a treble slope with the trailing high shelf.
    #[test]
    fn tilt_stage_fits_treble_slope_with_trailing_high_shelf() {
        use math_audio_iir_fir::{Biquad, BiquadFilterType};

        // Flat bass with a +6 dB treble shelf above 2 kHz against a flat target.
        let mut curve = make_simple_room_curve();
        curve.spl.fill(0.0);
        curve.spl += &Biquad::new(BiquadFilterType::Highshelf, 2000.0, 48000.0, 1.0, 6.0)
            .np_log_result(&curve.freq);
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 0,
            max_iter: 100,
            population: 12,
            seed: Some(7),
            parallel_threads: Some(1),
            min_freq: 20.0,
            max_freq: 20000.0,
            min_q: 0.5,
            max_q: 6.0,
            min_db: -12.0,
            max_db: 8.0,
            refine: false,
            psychoacoustic: false,
            tilt_stage: Some(roomeq_model::TiltStageConfig::default()),
            filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                elimination_loudness_delta_sones: 1e6,
                ..Default::default()
            }),
            ..OptimizerConfig::default()
        };
        let result = optimize_channel_eq_inner(
            &curve,
            &config,
            None,
            48000.0,
            Some(0.0),
            None,
            None,
            &RealOptimizerBackend::new(),
        )
        .unwrap();

        // HS cuts the shelf; the LS may prune away when it optimizes near zero.
        let hs = result
            .filters
            .iter()
            .find(|f| f.filter_type == BiquadFilterType::Highshelf)
            .expect("tilt stage emits a high shelf");
        assert!(
            hs.db_gain < -3.0,
            "HS should cut the +6 dB treble shelf: {hs:?}"
        );
        for ls in result
            .filters
            .iter()
            .filter(|f| f.filter_type == BiquadFilterType::Lowshelf)
        {
            assert!(ls.db_gain.abs() < 2.0, "flat bass needs no LS tilt: {ls:?}");
        }
        // Corrected treble follows the flat target.
        let mut corrected = curve.spl.clone();
        for filter in &result.filters {
            corrected += &filter.np_log_result(&curve.freq);
        }
        let mut sum = 0.0;
        let mut count = 0;
        for (value, freq) in corrected.iter().zip(curve.freq.iter()) {
            if *freq >= 4000.0 {
                sum += value.abs();
                count += 1;
            }
        }
        let treble_mean = sum / f64::from(count);
        assert!(
            treble_mean < 1.5,
            "corrected treble should hug the target, mean |err| = {treble_mean}"
        );
    }

    /// Test LowLatency mode produces valid IIR filters
    #[test]
    fn test_optimize_channel_eq_lowlatency() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 1000,
            population: 10,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq(&curve, &config, None, 48000.0);
        assert!(result.is_ok(), "LowLatency optimization should succeed");
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty(), "should produce IIR filters");
        assert!(loss.is_finite(), "loss should be finite, got {}", loss);
    }

    #[test]
    fn fixed_seed_realized_filter_is_invariant_across_materially_different_grids() {
        fn analytic_curve(freqs: Vec<f64>) -> Curve {
            let spl = freqs
                .iter()
                .map(|&frequency| {
                    let octaves = (frequency / 650.0).log2();
                    7.0 * (-0.5 * (octaves / 0.48).powi(2)).exp()
                })
                .collect::<Vec<_>>();
            Curve {
                freq: Array1::from_vec(freqs),
                spl: Array1::from_vec(spl),
                phase: None,
                ..Default::default()
            }
        }

        fn log_grid(count: usize) -> Vec<f64> {
            let lo = 20.0_f64.ln();
            let span = 20_000.0_f64.ln() - lo;
            (0..count)
                .map(|index| (lo + span * index as f64 / (count - 1) as f64).exp())
                .collect()
        }

        let linear_grid = (0..480)
            .map(|index| 20.0 + (20_000.0 - 20.0) * index as f64 / 479.0)
            .collect::<Vec<_>>();
        let warped_log_grid = {
            let lo = 20.0_f64.ln();
            let span = 20_000.0_f64.ln() - lo;
            (0..333)
                .map(|index| {
                    let unit = index as f64 / 332.0;
                    (lo + span * unit.powi(2)).exp()
                })
                .collect::<Vec<_>>()
        };
        let curves = [
            analytic_curve(linear_grid),
            analytic_curve(log_grid(121)),
            analytic_curve(log_grid(901)),
            analytic_curve(warped_log_grid),
        ];
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::LowLatency,
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 1,
            min_freq: 30.0,
            max_freq: 10_000.0,
            max_iter: 2_500,
            population: 20,
            seed: Some(20_260_822),
            parallel_threads: Some(1),
            refine: false,
            ..OptimizerConfig::default()
        };
        let reference_grid = Array1::from_vec(log_grid(401));
        let realized_responses = curves
            .iter()
            .map(|curve| {
                let (filters, loss) = optimize_channel_eq(curve, &config, None, 48_000.0)
                    .expect("fixed-seed optimization should succeed on every valid grid");
                assert_eq!(filters.len(), 1, "the broad analytic peak needs one filter");
                assert!(loss.is_finite());
                autoeq_core::response::compute_peq_complex_response(
                    &filters,
                    &reference_grid,
                    48_000.0,
                )
                .into_iter()
                .map(|value| 20.0 * value.norm().log10())
                .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        let reference = &realized_responses[0];
        for (grid_index, response) in realized_responses.iter().enumerate().skip(1) {
            let differences = reference
                .iter()
                .zip(response)
                .map(|(left, right)| left - right)
                .collect::<Vec<_>>();
            let max_abs_db = differences
                .iter()
                .map(|difference| difference.abs())
                .fold(0.0_f64, f64::max);
            let rms_db = (differences
                .iter()
                .map(|difference| difference * difference)
                .sum::<f64>()
                / differences.len() as f64)
                .sqrt();
            assert!(
                max_abs_db <= 0.25 && rms_db <= 0.05,
                "grid {grid_index} changed the realized filter response: max={max_abs_db:.4} dB, rms={rms_db:.4} dB"
            );
        }
    }

    /// Test optimize_channel_eq_with_callback invokes callback
    #[test]
    fn test_optimize_channel_eq_with_callback_invoked() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let callback_called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let callback_called_clone = std::sync::Arc::clone(&callback_called);
        let callback: autoeq_optim::optim::OptimProgressCallback =
            Box::new(move |_iter: usize, _loss: f64, _epa: Option<f64>| {
                callback_called_clone.store(true, std::sync::atomic::Ordering::SeqCst);
                autoeq_optim::de::CallbackAction::Continue
            });

        let result = optimize_channel_eq_with_callback(&curve, &config, None, 48000.0, callback);
        assert!(
            result.is_ok(),
            "optimization with callback should succeed: {:?}",
            result.err()
        );
        assert!(
            callback_called.load(std::sync::atomic::Ordering::SeqCst),
            "callback should have been invoked"
        );
    }

    #[test]
    fn observer_stop_prevents_single_pass_and_adaptive_refinement_admission() {
        let curve = make_simple_room_curve();
        for (num_filters, min_filter_improvement) in [(1, 0.0), (2, 1e-6)] {
            let config = observer_test_config(num_filters, min_filter_improvement);
            let backend = RefinementAdmissionBackend::default();
            let callback: autoeq_optim::optim::OptimProgressCallback =
                Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop);

            let error = optimize_channel_eq_inner(
                &curve,
                &config,
                None,
                48_000.0,
                None,
                None,
                Some(callback),
                &backend,
            )
            .expect_err("a stopped optimizer must not return a publishable result");

            assert!(
                error.downcast_ref::<super::OptimizerStopped>().is_some(),
                "expected typed observer stop before candidate validation, got {error}"
            );
            assert_eq!(backend.refinement_calls.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn observer_stop_prevents_multi_measurement_refinement_admission() {
        let curve = make_simple_room_curve();
        let config = observer_test_config(2, 0.0);
        let backend = RefinementAdmissionBackend::default();
        let callback: autoeq_optim::optim::OptimProgressCallback =
            Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop);

        let error = optimize_channel_eq_multi_inner(
            &[curve],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
            Some(callback),
            &backend,
        )
        .expect_err("a stopped multi-measurement run must not return a result");

        assert!(
            error.downcast_ref::<OptimizerStopped>().is_some(),
            "expected typed observer stop before candidate validation, got {error}"
        );
        assert_eq!(backend.refinement_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn observer_continue_preserves_refinement_path() {
        let curve = make_simple_room_curve();
        let config = observer_test_config(1, 0.0);
        let backend = RefinementAdmissionBackend::default();
        let callback: autoeq_optim::optim::OptimProgressCallback =
            Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Continue);

        let result = optimize_channel_eq_inner(
            &curve,
            &config,
            None,
            48_000.0,
            None,
            None,
            Some(callback),
            &backend,
        )
        .expect("continue should retain the existing global/refinement flow");

        assert!(result.loss.is_finite());
        assert_eq!(backend.refinement_calls.load(Ordering::Relaxed), 1);
    }

    /// Test PhaseLinear mode configuration
    #[test]
    fn test_processing_mode_phaselinear_config() {
        let fir_config = FirConfig {
            placement: Default::default(),
            taps: 4096,
            phase: "kirkeby".to_string(),
            correct_excess_phase: false,
            phase_smoothing: 0.167,
            pre_ringing: None,
            max_boost_db: None,
        };
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::PhaseLinear,
            fir: Some(fir_config),
            ..OptimizerConfig::default()
        };
        assert_eq!(config.processing_mode, ProcessingMode::PhaseLinear);
        assert!(config.fir.is_some());
    }

    /// Test Hybrid mode configuration
    #[test]
    fn test_processing_mode_hybrid_config() {
        let fir_config = FirConfig {
            placement: Default::default(),
            taps: 4096,
            phase: "kirkeby".to_string(),
            correct_excess_phase: false,
            phase_smoothing: 0.167,
            pre_ringing: None,
            max_boost_db: None,
        };
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::Hybrid,
            fir: Some(fir_config),
            ..OptimizerConfig::default()
        };
        assert_eq!(config.processing_mode, ProcessingMode::Hybrid);
    }

    /// Test MixedPhase mode configuration
    #[test]
    fn test_processing_mode_mixedphase_config() {
        use roomeq_model::MixedPhaseSerdeConfig;
        let mixed_phase_config = MixedPhaseSerdeConfig {
            max_fir_length_ms: 10.0,
            pre_ringing_threshold_db: -30.0,
            min_spatial_depth: 0.5,
            phase_smoothing_octaves: 1.0 / 6.0,
            assessment: Default::default(),
            max_correction_latency_ms: None,
        };
        let config = OptimizerConfig {
            processing_mode: ProcessingMode::MixedPhase,
            mixed_phase: Some(mixed_phase_config),
            ..OptimizerConfig::default()
        };
        assert_eq!(config.processing_mode, ProcessingMode::MixedPhase);
        assert!(config.mixed_phase.is_some());
    }

    /// Test MixedPhase mode requires phase data
    #[test]
    fn test_mixedphase_requires_phase_data() {
        let curve_without_phase = make_simple_room_curve();
        assert!(curve_without_phase.phase.is_none());

        // MixedPhaseConfig should be used but decompose_phase will fail without phase
        let config = MixedPhaseConfig::default();
        let result = crate::mixed_phase::decompose_phase(&curve_without_phase, &config);
        assert!(result.is_err(), "MixedPhase should fail without phase data");
    }

    /// Test MixedPhase mode with phase data succeeds
    #[test]
    fn test_mixedphase_with_phase_data() {
        let curve_with_phase = make_room_curve_with_phase();
        assert!(curve_with_phase.phase.is_some());

        let config = MixedPhaseConfig::default();
        let result = crate::mixed_phase::decompose_phase(&curve_with_phase, &config);
        assert!(
            result.is_ok(),
            "MixedPhase should succeed with phase data: {:?}",
            result.err()
        );
    }

    /// Test that ProcessingMode enum has expected variants
    #[test]
    fn test_processing_mode_variants() {
        // Verify all variants exist and can be compared
        let modes = [
            ProcessingMode::LowLatency,
            ProcessingMode::PhaseLinear,
            ProcessingMode::Hybrid,
            ProcessingMode::MixedPhase,
        ];

        // Verify each variant is different from others
        assert_ne!(modes[0], modes[1]);
        assert_ne!(modes[0], modes[2]);
        assert_ne!(modes[0], modes[3]);
        assert_ne!(modes[1], modes[2]);
        assert_ne!(modes[1], modes[3]);
        assert_ne!(modes[2], modes[3]);
    }
}

#[cfg(test)]
mod harman_regression_tests {
    use super::*;
    use ndarray::Array1;

    use roomeq_model::target_tilt::build_complete_target_curve;
    use roomeq_model::{TargetResponseConfig, TargetShape, UserPreference};

    fn make_curve_with_freqs(freqs: Vec<f64>, spl: Vec<f64>) -> Curve {
        Curve {
            freq: Array1::from_vec(freqs),
            spl: Array1::from_vec(spl),
            phase: None,
            ..Default::default()
        }
    }

    fn harman_curve(freqs: &[f64], bass_shelf_db: f64) -> Curve {
        let config = TargetResponseConfig {
            shape: TargetShape::Harman,
            preference: UserPreference {
                bass_shelf_db,
                bass_shelf_freq: 200.0,
                ..Default::default()
            },
            ..Default::default()
        };
        build_complete_target_curve(&Array1::from_vec(freqs.to_vec()), &config)
    }

    /// Regression test: optimization should not produce NaN or Inf loss with Harman target
    #[test]
    fn test_harman_target_no_nan_loss() {
        let freqs = vec![100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0];
        let spl = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let curve = make_curve_with_freqs(freqs, spl);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 1000,
            population: 10,
            seed: Some(42),
            tolerance: 1e-3,
            atolerance: 1e-3,
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq(&curve, &config, None, 48000.0);
        assert!(
            result.is_ok(),
            "Optimization should succeed with Harman target"
        );

        let (_, loss) = result.unwrap();
        assert!(loss.is_finite(), "Loss should be finite, got {}", loss);
        assert!(loss >= 0.0, "Loss should be non-negative");
    }

    /// Regression test: Harman target curve at reference frequency should be ~0 dB
    #[test]
    fn test_harman_target_reference_frequency() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0 / 20.0_f64).powf(i as f64 / 99.0))
            .collect();
        let curve = harman_curve(&freqs, 0.0);

        let idx_ref = freqs
            .iter()
            .position(|f| (f - 1000.0).abs() < freqs[1] - freqs[0])
            .unwrap_or(freqs.len() / 2);

        assert!(
            curve.spl[idx_ref].abs() < 0.1,
            "At 1kHz reference, target should be ~0 dB, got {:.4}",
            curve.spl[idx_ref]
        );
    }

    /// Regression test: Harman target with bass boost adds bass below shelf freq
    #[test]
    fn test_harman_target_with_bass_boost() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0 / 20.0_f64).powf(i as f64 / 99.0))
            .collect();
        let curve = harman_curve(&freqs, 6.0);

        let freq_step = freqs[1] - freqs[0];

        let idx_bass = freqs
            .iter()
            .position(|f| (f - 100.0).abs() < freq_step * 2.0)
            .unwrap_or(5);
        assert!(
            curve.spl[idx_bass] > 4.0,
            "At 100Hz with +6dB bass boost, should have >4dB boost, got {:.2}",
            curve.spl[idx_bass]
        );

        let idx_ref = freqs
            .iter()
            .position(|f| (f - 1000.0).abs() < freq_step * 2.0)
            .unwrap_or(freqs.len() / 2);
        assert!(
            curve.spl[idx_ref].abs() < 0.5,
            "At 1kHz reference, should be ~0 dB, got {:.4}",
            curve.spl[idx_ref]
        );
    }

    /// Regression test: Harman target has downward tilt at high frequencies
    #[test]
    fn test_harman_target_high_frequency_tilt() {
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0 / 20.0_f64).powf(i as f64 / 99.0))
            .collect();
        let curve = harman_curve(&freqs, 0.0);

        let freq_step = freqs[1] - freqs[0];

        let idx_low = freqs
            .iter()
            .position(|f| (f - 200.0).abs() < freq_step * 2.0)
            .unwrap_or(10);
        let idx_high = freqs.len() - 1;

        assert!(
            curve.spl[idx_high] < curve.spl[idx_low] - 1.0,
            "High freq should be significantly below low freq (tilt), got low={:.2}, high={:.2}",
            curve.spl[idx_low],
            curve.spl[idx_high]
        );
    }
}

#[cfg(test)]
mod multi_eq_tests {
    use super::*;
    use autoeq_optim::optim::{MockOptimizerBackend, OptimizerConfidence, OptimizerTermination};
    use ndarray::Array1;

    fn make_simple_room_curve() -> Curve {
        let n = 100;
        let log_min = 20.0_f64.ln();
        let log_max = 20000.0_f64.ln();
        let freqs: Vec<f64> = (0..n)
            .map(|i| (log_min + (log_max - log_min) * i as f64 / (n - 1) as f64).exp())
            .collect();
        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| 10.0 * (-((f.log2() - 80.0_f64.log2()).powi(2) / 0.3).exp()))
            .collect();
        Curve {
            freq: Array1::from_vec(freqs),
            spl: Array1::from_vec(spl),
            phase: None,
            ..Default::default()
        }
    }

    #[test]
    fn multi_measurement_objective_carries_measured_mode_evidence() {
        let n = 257;
        let log_min = 20.0_f64.ln();
        let log_max = 2_000.0_f64.ln();
        let freq =
            Array1::from_iter((0..n).map(|index| {
                (log_min + (log_max - log_min) * index as f64 / (n - 1) as f64).exp()
            }));
        let spl = freq
            .mapv(|frequency| 8.0 * (-((frequency.log2() - 80.0_f64.log2()) / 0.12).powi(2)).exp());
        let curve = Curve {
            freq,
            spl,
            phase: None,
            ..Default::default()
        };
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 2_000.0,
            decomposed_correction: Some(roomeq_model::DecomposedCorrectionSerdeConfig {
                enabled: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        let (objective, _, _) = prepare_multi_measurement_objective(
            &[curve],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .expect("multi-measurement objective");
        assert!(
            objective
                .mode_proximity_evidence
                .iter()
                .any(|mode| (mode.frequency_hz - 80.0).abs() < 8.0
                    && mode.q > 3.0
                    && mode.prominence_db >= 3.0),
            "expected measured modal evidence, got {:?}",
            objective.mode_proximity_evidence
        );
    }

    #[test]
    fn multi_measurement_objective_resamples_mismatched_grids_to_common_span() {
        let first = make_simple_room_curve();
        let second_freq = Array1::<f64>::linspace(30.0, 18_000.0, 73);
        let second = Curve {
            spl: second_freq.mapv(|frequency| {
                2.0 * (-((frequency.log2() - 120.0_f64.log2()) / 0.4).powi(2)).exp()
            }),
            freq: second_freq,
            phase: None,
            ..Default::default()
        };
        let (objective, _, _) = prepare_multi_measurement_objective(
            &[first, second],
            &OptimizerConfig::default(),
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .expect("mismatched measured grids should be explicitly aligned");
        let objectives = &objective
            .multi_objective
            .as_ref()
            .expect("multi objective")
            .objectives;
        assert_eq!(objectives.len(), 2);
        assert_eq!(objectives[0].freqs.as_ref(), objectives[1].freqs.as_ref());
        assert!(objectives[0].freqs[0] >= 30.0);
        assert!(objectives[0].freqs[objectives[0].freqs.len() - 1] <= 18_000.0);
    }

    #[test]
    fn multi_measurement_preparation_preserves_headphone_flat_loss() {
        let config = OptimizerConfig {
            loss_type: "headphone_flat".to_string(),
            min_freq: 20.0,
            max_freq: 20_000.0,
            ..OptimizerConfig::default()
        };
        let (objective, params, _) = prepare_multi_measurement_objective(
            &[make_simple_room_curve()],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .expect("headphone flat objective should prepare");

        assert_eq!(params.loss, LossType::HeadphoneFlat);
        let multi = objective.multi_objective.as_ref().expect("multi objective");
        assert_eq!(multi.objectives.len(), 1);
        assert!(
            multi
                .objectives
                .iter()
                .all(|measurement| measurement.loss_type == LossType::HeadphoneFlat)
        );
        let responses: Vec<_> = multi
            .objectives
            .iter()
            .map(|measurement| Array1::zeros(measurement.freqs.len()))
            .collect();
        assert!(matches!(
            autoeq_optim::optim::compute_response_fitness(&responses, &objective),
            Some(fitness) if fitness.is_finite()
        ));
    }

    #[test]
    fn shared_veto_postpass_keeps_multi_measurement_report_only_results() {
        let curve = make_simple_room_curve();
        let (objective, _, _) = prepare_multi_measurement_objective(
            &[curve],
            &OptimizerConfig::default(),
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .unwrap();
        let config = OptimizerConfig {
            filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                report_only: true,
                ..Default::default()
            }),
            ..OptimizerConfig::default()
        };
        let filter = Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            48_000.0,
            1.0,
            0.1,
        );
        let (kept, _, verdicts, summary) =
            apply_veto_postpass_for_objective(vec![filter], 1.0, &objective, &config, &[]);
        assert_eq!(kept.len(), 1, "report-only must not remove filters");
        assert_eq!(verdicts.len(), 1);
        assert_eq!(
            verdicts[0].acceptance.outcome,
            roomeq_model::ReportOutcome::CandidateRemoval
        );
        assert!(!verdicts[0].enforced);
        assert!(summary.is_some_and(|summary| !summary.enforced));
    }

    #[test]
    fn shared_veto_postpass_enforces_authorized_multi_measurement_results() {
        let curve = make_simple_room_curve();
        let (objective, _, _) = prepare_multi_measurement_objective(
            &[curve],
            &OptimizerConfig::default(),
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .unwrap();
        let config = OptimizerConfig {
            filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                report_only: false,
                allow_enforcement_with_experimental_proxy: true,
                ..Default::default()
            }),
            ..OptimizerConfig::default()
        };
        let filter = Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            48_000.0,
            1.0,
            0.1,
        );
        let (kept, _, verdicts, summary) =
            apply_veto_postpass_for_objective(vec![filter], 1.0, &objective, &config, &[]);
        assert!(
            kept.is_empty(),
            "authorized veto should remove the sub-JND filter"
        );
        assert_eq!(verdicts.len(), 1);
        assert!(verdicts[0].enforced);
        assert!(summary.is_some_and(|summary| summary.enforced));
    }

    #[test]
    fn multi_eq_detailed_reports_ok_non_convergence_as_low_confidence() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            num_filters: 1,
            max_iter: 25,
            refine: false,
            ..OptimizerConfig::default()
        };
        let backend = MockOptimizerBackend::ok(
            "not converged: maximum evaluation budget reached (nfev=25)",
            1.5,
        );

        let result = optimize_channel_eq_multi_inner(
            &[curve],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
            None,
            &backend,
        )
        .expect("a finite in-bounds best-effort result remains reportable");

        assert_eq!(result.optimizer_evidence.len(), 1);
        let evidence = &result.optimizer_evidence[0];
        assert_eq!(evidence.termination, OptimizerTermination::EvaluationLimit);
        assert_eq!(evidence.confidence, OptimizerConfidence::Low);
        assert!(!evidence.converged);
        assert!(evidence.best_effort);
        assert_eq!(evidence.evaluation_count, Some(25));
    }

    #[test]
    fn reusable_multi_objective_retains_rate_weights_and_bootstrap_population() {
        let first = make_simple_room_curve();
        let mut second = first.clone();
        second.spl = second.spl.mapv(|value| 0.5 * value + 3.0);
        let config = OptimizerConfig {
            psychoacoustic: false,
            seed: Some(42),
            ..OptimizerConfig::default()
        };
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            let weighted = MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::WeightedSum,
                weights: Some(vec![9.0, 1.0]),
                ..MultiMeasurementConfig::default()
            };
            let (objective, params, _) = prepare_multi_measurement_objective(
                &[first.clone(), second.clone()],
                &config,
                &weighted,
                None,
                rate,
            )
            .unwrap();
            let multi = objective.multi_objective.as_ref().unwrap();
            assert_eq!(multi.weights, vec![0.9, 0.1]);
            assert_eq!(multi.objectives.len(), 2);
            assert!(multi.objectives.iter().all(|seat| seat.srate == rate));
            assert_eq!(params.sample_rate, rate);
            let responses: Vec<_> = multi
                .objectives
                .iter()
                .map(|seat| Array1::zeros(seat.freqs.len()))
                .collect();
            assert!(
                autoeq_optim::optim::compute_response_fitness(&responses, &objective)
                    .unwrap()
                    .is_finite()
            );

            let bootstrap = MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::MinimaxUncertainty,
                bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                    num_resamples: 7,
                    seed: 19,
                    scalarisation: roomeq_model::BootstrapScalarisation::Cvar,
                    cvar_alpha: 0.3,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let (prepared, _, _, normalization) = prepare_multi_measurement_objective_recorded(
                &[first.clone(), second.clone()],
                &config,
                &bootstrap,
                None,
                rate,
            )
            .unwrap();
            let bank = prepared.multi_objective.as_ref().unwrap();
            assert_eq!(
                normalization.population,
                roomeq_model::NormalizationPopulation::BootstrapResamples
            );
            assert_eq!(normalization.objectives.len(), bank.objectives.len());
            assert!(
                normalization
                    .objectives
                    .iter()
                    .all(|record| record.applied_gain_db.is_finite())
            );
            assert_eq!(
                bank.objectives.len(),
                7,
                "FIR must see bootstrap bank, not two original seats"
            );
            assert_eq!(bank.uncertainty_cvar_alpha, Some(0.3));
            let (repeated, _, _) = prepare_multi_measurement_objective(
                &[first.clone(), second.clone()],
                &config,
                &bootstrap,
                None,
                rate,
            )
            .unwrap();
            for (a, b) in bank
                .objectives
                .iter()
                .zip(&repeated.multi_objective.as_ref().unwrap().objectives)
            {
                assert_eq!(
                    a.deviation, b.deviation,
                    "same bootstrap seed must preserve the objective bank"
                );
            }
        }
    }

    #[test]
    fn optimize_channel_eq_multi_aligns_mismatched_measurement_grids() {
        let first = make_simple_room_curve();
        let mut second = first.clone();
        second.freq[10] *= 1.001;
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            num_filters: 1,
            max_iter: 100,
            population: 4,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq_multi_detailed(
            &[first, second],
            &config,
            &MultiMeasurementConfig::default(),
            None,
            48_000.0,
        )
        .expect("mismatched measured grids should be aligned before optimization");

        assert!(result.loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_basic() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "multi optimization should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_with_auto_optimizer_runs() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();
        let auto_context = crate::eq::MultiEqAutoOptimizerContext::sub_channel();

        let result = optimize_channel_eq_multi_with_auto_optimizer(
            &[curve1, curve2],
            &config,
            &multi_config,
            None,
            48000.0,
            auto_context,
        );
        assert!(
            result.is_ok(),
            "multi optimization with auto optimizer should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_spatial_robustness() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 2.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::SpatialRobustness,
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "spatial robustness should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_weighted_sum() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.5);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::WeightedSum,
            weights: Some(vec![1.0, 2.0]),
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "weighted sum should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_minimax() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 3.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::Minimax,
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(result.is_ok(), "minimax should succeed: {:?}", result.err());
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_variance_penalized() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 2.5);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::VariancePenalized,
            variance_lambda: 2.0,
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "variance penalized should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_empty_curves_returns_error() {
        let config = OptimizerConfig::default();
        let multi_config = MultiMeasurementConfig::default();
        let err = optimize_channel_eq_multi(&[], &config, &multi_config, None, 48000.0)
            .expect_err("empty measurement sets must fail closed");

        assert_eq!(err.to_string(), "no_measurements");
    }

    #[test]
    fn test_optimize_channel_eq_multi_with_callback() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();

        let callback_called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let callback_called_clone = std::sync::Arc::clone(&callback_called);
        let callback: autoeq_optim::optim::OptimProgressCallback =
            Box::new(move |_iter: usize, _loss: f64, _epa: Option<f64>| {
                callback_called_clone.store(true, std::sync::atomic::Ordering::SeqCst);
                autoeq_optim::de::CallbackAction::Continue
            });

        let result = optimize_channel_eq_multi_with_callback(
            &[curve1, curve2],
            &config,
            &multi_config,
            None,
            48000.0,
            callback,
        );
        assert!(
            result.is_ok(),
            "multi with callback should succeed: {:?}",
            result.err()
        );
    }

    #[test]
    fn optimize_channel_eq_multi_minimax_uncertainty() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::MinimaxUncertainty,
            bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                num_resamples: 4,
                alpha: 0.05,
                seed: 1,
                scalarisation: roomeq_model::BootstrapScalarisation::WorstCase,
                cvar_alpha: 0.25,
                ..roomeq_model::BootstrapUncertaintyConfig::default()
            }),
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "minimax uncertainty should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    /// Regression fixture for the Phase A audibility veto: gain bounds of
    /// ±0.5 dB force every emitted filter below the 1 dB JND floor, so the
    /// optimizer's emission is inaudible micro-filters by construction and
    /// the veto must drop them with reason codes when enforced.
    #[test]
    fn veto_drops_previously_emitted_inaudible_filters() {
        use roomeq_model::FilterAudibilityConfig;
        use roomeq_model::{VetoDecision, VetoReason};
        let curve = make_simple_room_curve();
        let run = |report_only: Option<bool>| {
            optimize_channel_eq_detailed(
                &curve,
                &OptimizerConfig {
                    algorithm: "autoeq:de".to_string(),
                    strategy: "lshade".to_string(),
                    num_filters: 2,
                    max_iter: 2000,
                    population: 10,
                    seed: Some(7),
                    min_filter_improvement: 0.0,
                    min_db: -0.5,
                    max_db: 0.5,
                    filter_audibility: report_only.map(|report_only| FilterAudibilityConfig {
                        report_only,
                        // The enforced case below explicitly acknowledges the
                        // experimental proxy (F12); without it enforcement
                        // stays advisory.
                        allow_enforcement_with_experimental_proxy: !report_only,
                        ..FilterAudibilityConfig::default()
                    }),
                    ..OptimizerConfig::default()
                },
                None,
                48000.0,
            )
            .unwrap()
        };

        // Baseline ("previously"): without the veto the micro-filters ship.
        let baseline = run(None);
        assert!(
            !baseline.filters.is_empty(),
            "fixture must emit filters to veto, got none"
        );
        assert!(baseline.audibility_veto.is_empty());
        for filter in &baseline.filters {
            let peak = filter
                .np_log_result(&curve.freq)
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs()));
            assert!(
                peak < 1.0,
                "fixture premise broken: emitted an audible filter (peak {peak:.2} dB)"
            );
        }

        // Report-only: verdicts recorded, nothing removed.
        let reported = run(Some(true));
        assert_eq!(reported.filters.len(), baseline.filters.len());
        assert_eq!(reported.audibility_veto.len(), baseline.filters.len());
        for verdict in &reported.audibility_veto {
            assert_eq!(verdict.decision, VetoDecision::Remove);
            assert_eq!(verdict.reason, VetoReason::SubJnd);
            assert!(!verdict.enforced);
        }

        // Enforced: the previously emitted filters drop with reason codes.
        let enforced = run(Some(false));
        assert!(
            enforced.filters.is_empty(),
            "inaudible emission must drop, kept {}: {:?}",
            enforced.filters.len(),
            enforced.audibility_veto
        );
        assert_eq!(enforced.audibility_veto.len(), baseline.filters.len());
        for verdict in &enforced.audibility_veto {
            assert_eq!(verdict.decision, VetoDecision::Remove);
            assert_eq!(verdict.reason, VetoReason::SubJnd);
            assert!(verdict.enforced);
        }
        assert!(enforced.loss.is_finite());
    }

    /// The adaptive path records veto verdicts end to end (report-only).
    #[test]
    fn qa_roomeq_pruning_conditions_adaptive_report_only_preserves_full_chain() {
        use autoeq_optim::OptimParams;
        use autoeq_optim::optim::{ObjectiveData, OptimProgressCallback};
        use math_audio_iir_fir::BiquadFilterType;

        struct PresetPeaks;
        impl OptimizerBackend for PresetPeaks {
            fn optimize_filters(
                &self,
                x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                objective: ObjectiveData,
                params: &OptimParams,
            ) -> Result<(String, f64), (String, f64)> {
                let peq: Vec<_> = [40.0, 120.0, 800.0]
                    .into_iter()
                    .take(params.num_filters)
                    .map(|frequency| {
                        (
                            1.0,
                            Biquad::new(BiquadFilterType::Peak, frequency, 48000.0, 2.0, -3.0),
                        )
                    })
                    .collect();
                x.copy_from_slice(&autoeq_core::x2peq::peq2x(&peq, objective.peq_model));
                assert!(
                    x.iter()
                        .zip(_lower)
                        .zip(_upper)
                        .all(|((&v, &lo), &hi)| v >= lo && v <= hi),
                    "preset outside bounds: x={x:?}, lower={_lower:?}, upper={_upper:?}"
                );
                Ok((
                    String::from("converged"),
                    autoeq_optim::optim::compute_base_fitness(x, &objective),
                ))
            }

            fn optimize_filters_with_callback(
                &self,
                _x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                _objective: ObjectiveData,
                _params: &OptimParams,
                _callback: OptimProgressCallback,
            ) -> Result<(String, f64), (String, f64)> {
                unreachable!("fixture has no callback")
            }

            fn optimize_filters_with_algo_override(
                &self,
                _x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                _objective: ObjectiveData,
                _params: &OptimParams,
                _algorithm: Option<&str>,
            ) -> Result<(String, f64), (String, f64)> {
                unreachable!("fixture disables refinement")
            }
        }
        let mut curve = make_simple_room_curve();
        curve.spl.fill(0.0);
        for frequency in [40.0, 120.0, 800.0] {
            curve.spl += &Biquad::new(BiquadFilterType::Peak, frequency, 48000.0, 2.0, 3.0)
                .np_log_result(&curve.freq);
        }
        let run = |elimination_threshold| {
            optimize_channel_eq_inner(
                &curve,
                &OptimizerConfig {
                    algorithm: String::from("autoeq:de"),
                    strategy: String::from("lshade"),
                    num_filters: 3,
                    max_iter: 25,
                    refine: false,
                    psychoacoustic: false,
                    population: 10,
                    seed: Some(7),
                    min_filter_improvement: 1e-9,
                    min_db: -12.0,
                    max_db: 12.0,
                    elimination_threshold,
                    filter_audibility: Some(roomeq_model::FilterAudibilityConfig {
                        elimination_loudness_delta_sones: 1e6,
                        ..Default::default()
                    }),
                    ..OptimizerConfig::default()
                },
                None,
                48000.0,
                Some(0.0),
                None,
                None,
                &PresetPeaks,
            )
            .unwrap()
        };
        let full = run(0.0);
        assert!(
            full.filters.len() > 1,
            "fixture must exercise pre-postpass elimination: {:?}",
            full.optimizer_evidence
        );
        let reported = run(0.1);
        assert_eq!(reported.filters.len(), full.filters.len());
        for (actual, expected) in reported.filters.iter().zip(&full.filters) {
            assert_eq!(
                actual.np_log_result(&curve.freq),
                expected.np_log_result(&curve.freq)
            );
        }
        assert_eq!(reported.audibility_veto.len(), full.filters.len());
        assert!(
            reported
                .audibility_veto
                .iter()
                .all(|verdict| !verdict.enforced)
        );
        assert_eq!(
            reported.veto_adjudication.unwrap().f0_reference_id,
            full.veto_adjudication.unwrap().f0_reference_id
        );
    }

    #[test]
    fn roadmap_correction_hf_guard_return_preserves_bass_q() {
        use autoeq_optim::OptimParams;
        use autoeq_optim::optim::{ObjectiveData, OptimProgressCallback};
        use math_audio_iir_fir::BiquadFilterType;

        // A deterministic backend isolates returned-candidate enforcement from
        // convergence. Both proposed filters intentionally have the same Q.
        struct TwoPeaks;
        impl OptimizerBackend for TwoPeaks {
            fn optimize_filters(
                &self,
                x: &mut [f64],
                lower: &[f64],
                upper: &[f64],
                objective: ObjectiveData,
                params: &OptimParams,
            ) -> Result<(String, f64), (String, f64)> {
                let peq: Vec<_> = [80.0, 4_000.0]
                    .into_iter()
                    .map(|frequency| {
                        (
                            1.0,
                            Biquad::new(
                                BiquadFilterType::Peak,
                                frequency,
                                params.sample_rate,
                                6.0,
                                -3.0,
                            ),
                        )
                    })
                    .collect();
                x.copy_from_slice(&autoeq_core::x2peq::peq2x(&peq, objective.peq_model));
                for ((value, low), high) in x.iter_mut().zip(lower).zip(upper) {
                    *value = value.clamp(*low, *high);
                }
                Ok((
                    "converged".into(),
                    autoeq_optim::optim::compute_base_fitness(x, &objective),
                ))
            }
            fn optimize_filters_with_callback(
                &self,
                _x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                _objective: ObjectiveData,
                _params: &OptimParams,
                _callback: OptimProgressCallback,
            ) -> Result<(String, f64), (String, f64)> {
                unreachable!("fixture has no callback")
            }
            fn optimize_filters_with_algo_override(
                &self,
                _x: &mut [f64],
                _lower: &[f64],
                _upper: &[f64],
                _objective: ObjectiveData,
                _params: &OptimParams,
                _algorithm: Option<&str>,
            ) -> Result<(String, f64), (String, f64)> {
                unreachable!("fixture disables refinement")
            }
        }
        for sample_rate in [44_100.0, 48_000.0, 96_000.0] {
            for global_q in [8.0, 0.5] {
                let mut config = OptimizerConfig {
                    num_filters: 2,
                    max_freq: 8_000.0,
                    max_q: global_q,
                    // Isolate the HF policy with fine objective smoothing:
                    // the default half-octave width independently caps bass Q.
                    smooth_n: 48,
                    refine: false,
                    psychoacoustic: false,
                    min_filter_improvement: 0.0,
                    elimination_threshold: 0.0,
                    high_frequency_correction: Some(roomeq_model::HighFrequencyCorrectionConfig {
                        start_hz: 1_000.0,
                        max_q: 1.0,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                config.apply_high_frequency_correction_defaults(true);
                let mut curve = make_simple_room_curve();
                curve.spl.fill(0.0);
                for (frequency, q) in [(80.0, global_q.min(6.0)), (4_000.0, global_q.min(1.0))] {
                    curve.spl +=
                        &Biquad::new(BiquadFilterType::Peak, frequency, sample_rate, q, 3.0)
                            .np_log_result(&curve.freq);
                }
                let result = optimize_channel_eq_inner(
                    &curve,
                    &config,
                    None,
                    sample_rate,
                    Some(0.0),
                    None,
                    None,
                    &TwoPeaks,
                )
                .unwrap();
                assert_eq!(result.filters.len(), 2);
                for (frequency, expected_q) in
                    [(80.0, global_q.min(6.0)), (4_000.0, global_q.min(1.0))]
                {
                    let filter = result
                        .filters
                        .iter()
                        .find(|filter| (filter.freq - frequency).abs() < 1e-6)
                        .unwrap();
                    assert!(
                        (filter.q - expected_q).abs() < 1e-9,
                        "fs={sample_rate}, global={global_q}, filter={filter:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn qa_roomeq_pruning_conditions_adaptive_path_records_verdicts() {
        use roomeq_model::FilterAudibilityConfig;
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 2000,
            population: 10,
            seed: Some(7),
            min_filter_improvement: 1e-9,
            filter_audibility: Some(FilterAudibilityConfig::default()),
            ..OptimizerConfig::default()
        };
        let result = optimize_channel_eq_detailed(&curve, &config, None, 48000.0).unwrap();
        assert!(!result.filters.is_empty());
        // One verdict per evaluated (pre-removal) filter; report-only keeps all.
        assert_eq!(result.audibility_veto.len(), result.filters.len());
        // A removal nomination is allowed in advisory mode; it is not an
        // applied removal. Pin that distinction instead of assuming the
        // optimizer happens to emit only filters the heuristic wants to keep.
        assert!(result.audibility_veto.iter().all(|verdict| {
            verdict.acceptance.outcome != roomeq_model::ReportOutcome::AcceptedRemoval
                && verdict.acceptance.enforcement != roomeq_model::EnforcementState::Enforced
        }));
        assert!(
            result
                .audibility_veto
                .iter()
                .all(|verdict| !verdict.enforced),
            "report-only must not enforce"
        );
    }

    #[test]
    fn optimize_channel_eq_adaptive_filter_selection() {
        let curve = make_simple_room_curve();
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 4,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.001,
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq(&curve, &config, None, 48000.0);
        assert!(
            result.is_ok(),
            "adaptive filter selection should succeed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }

    #[test]
    fn optimize_channel_eq_multi_with_target_curve() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let target = Curve {
            freq: curve1.freq.clone(),
            spl: Array1::zeros(curve1.freq.len()),
            phase: None,
            ..Default::default()
        };
        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();
        let resources = EqResources {
            target: Some(resources::PreparedEqTarget::Curve(Box::new(target))),
            ..EqResources::default()
        };

        let result = optimize_channel_eq_multi(
            &[curve1, curve2],
            &config,
            &multi_config,
            Some(&resources),
            48000.0,
        );
        assert!(
            result.is_ok(),
            "multi with target curve should succeed: {:?}",
            result.err()
        );
    }

    #[test]
    fn optimize_channel_eq_multi_with_psychoacoustic() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            psychoacoustic: true,
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "multi with psychoacoustic should succeed: {:?}",
            result.err()
        );
    }

    #[test]
    fn optimize_channel_eq_multi_with_refine() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 1.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            refine: true,
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig::default();

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "multi with refine should succeed: {:?}",
            result.err()
        );
    }

    #[test]
    fn optimize_channel_eq_spatial_robustness_with_bootstrap() {
        let curve1 = make_simple_room_curve();
        let mut curve2 = curve1.clone();
        curve2.spl = curve2.spl.mapv(|s| s + 2.0);

        let config = OptimizerConfig {
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 1000,
            population: 8,
            seed: Some(42),
            min_filter_improvement: 0.0,
            ..OptimizerConfig::default()
        };
        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::SpatialRobustness,
            bootstrap_uncertainty: Some(roomeq_model::BootstrapUncertaintyConfig {
                num_resamples: 4,
                alpha: 0.05,
                seed: 1,
                scalarisation: roomeq_model::BootstrapScalarisation::Cvar,
                cvar_alpha: 0.25,
                ..roomeq_model::BootstrapUncertaintyConfig::default()
            }),
            ..MultiMeasurementConfig::default()
        };

        let result =
            optimize_channel_eq_multi(&[curve1, curve2], &config, &multi_config, None, 48000.0);
        assert!(
            result.is_ok(),
            "spatial robustness with bootstrap should succeed: {:?}",
            result.err()
        );
    }

    use roomeq_analysis::rir_prototype::{
        DirectivityModel, DistanceWeightMode, RirPrototypeConfig,
    };

    #[test]
    fn optimize_channel_eq_multi_rir_prototype_runs() {
        let reference = make_simple_room_curve();
        let mut far = reference.clone();
        far.spl = far.spl.mapv(|s| s + 2.0);
        let mut off_axis = reference.clone();
        off_axis.spl = off_axis.spl.mapv(|s| s - 2.0);

        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::Average,
            weights: None,
            variance_lambda: 1.0,
            spatial_robustness: None,
            bootstrap_uncertainty: None,
            rir_prototype: Some(RirPrototypeConfig {
                reference_position: [0.0, 0.0, 0.0],
                source_position: [0.0, 2.5, 0.0],
                microphone_positions: vec![[0.0, 0.0, 0.0], [0.5, 0.1, 0.0], [-0.5, 0.1, 0.0]],
                distance_mode: DistanceWeightMode::InverseSquare,
                directivity: DirectivityModel::Omnidirectional,
                frequency_dependent_directivity: false,
            }),
        };

        let config = OptimizerConfig {
            loss_type: "flat".to_string(),
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 3,
            max_iter: 500,
            population: 8,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq_multi(
            &[reference, far, off_axis],
            &config,
            &multi_config,
            None,
            48000.0,
        );

        assert!(result.is_ok(), "optimization failed: {:?}", result.err());
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite(), "loss should be finite, got {}", loss);
    }

    #[test]
    fn optimize_channel_eq_multi_rir_prototype_none_uses_plain_average_path() {
        let c1 = make_simple_room_curve();
        let mut c2 = c1.clone();
        c2.spl = c2.spl.mapv(|s| s + 1.5);

        let multi_config = MultiMeasurementConfig {
            strategy: MultiMeasurementStrategy::Average,
            weights: None,
            variance_lambda: 1.0,
            spatial_robustness: None,
            bootstrap_uncertainty: None,
            rir_prototype: None,
        };

        let config = OptimizerConfig {
            loss_type: "flat".to_string(),
            algorithm: "autoeq:de".to_string(),
            strategy: "lshade".to_string(),
            num_filters: 2,
            max_iter: 500,
            population: 8,
            seed: Some(42),
            ..OptimizerConfig::default()
        };

        let result = optimize_channel_eq_multi(&[c1, c2], &config, &multi_config, None, 48000.0);

        assert!(
            result.is_ok(),
            "plain average path failed: {:?}",
            result.err()
        );
        let (filters, loss) = result.unwrap();
        assert!(!filters.is_empty());
        assert!(loss.is_finite());
    }
}

#[cfg(test)]
mod controlled_pipeline_tests {
    use super::*;
    use autoeq_optim::optim::OptimizerDispatchOutcome;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    fn curve() -> Curve {
        let frequencies: Vec<f64> = (0..96)
            .map(|i| 30.0 * (100.0_f64).powf(i as f64 / 95.0))
            .collect();
        let levels = frequencies
            .iter()
            .map(|frequency| {
                let distance = (frequency / 250.0).log2();
                6.0 * (-0.5 * (distance / 0.4).powi(2)).exp()
            })
            .collect::<Vec<_>>();
        Curve {
            freq: frequencies.into(),
            spl: levels.into(),
            ..Default::default()
        }
    }

    fn config() -> OptimizerConfig {
        OptimizerConfig {
            algorithm: "autoeq:cobra".into(),
            local_algo: "autoeq:cobyla".into(),
            min_freq: 40.0,
            max_freq: 2500.0,
            num_filters: 1,
            max_iter: 100_000,
            seed: Some(42),
            refine: false,
            ..Default::default()
        }
    }

    fn positive(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn assert_drained(snapshot: &autoeq_optim::optim::run_control::OptimizerRunSnapshot) {
        assert_eq!(snapshot.evaluations_in_flight, 0);
        assert_eq!(snapshot.validation_evaluations_in_flight, 0);
        assert_eq!(snapshot.evaluations_started, snapshot.evaluations_completed);
        assert!(snapshot.evaluations_started <= snapshot.evaluation_budget);
    }

    fn exact_options(
        checkpoint: Option<crate::eq::exact_recovery::ExactDERecoveryState>,
        saved: Arc<Mutex<Option<crate::eq::exact_recovery::ExactDERecoveryState>>>,
        save_calls: Arc<AtomicUsize>,
    ) -> crate::eq::exact_recovery::ExactDERecoveryOptions {
        crate::eq::exact_recovery::ExactDERecoveryOptions::new(
            "room-recovery/channel:front-left/objective-v1",
            checkpoint,
            Box::new(move |checkpoint| {
                save_calls.fetch_add(1, Ordering::Relaxed);
                *saved
                    .lock()
                    .map_err(|_| "test checkpoint mutex poisoned".to_owned())? =
                    Some(checkpoint.clone());
                Ok(())
            }),
        )
        .expect("valid engine-owned exact recovery options")
    }

    #[test]
    fn exact_terminal_checkpoint_replay_preserves_filters_and_logical_count() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.strategy = "rand1bin".into();
        config.num_filters = 1;
        config.max_iter = 48;
        config.population = 4;
        config.seed = Some(42);
        config.refine = false;
        config.min_filter_improvement = 0.0;

        let saved = Arc::new(Mutex::new(None));
        let first_save_calls = Arc::new(AtomicUsize::new(0));
        let first_progress_calls = Arc::new(AtomicUsize::new(0));
        let progress_counter = Arc::clone(&first_progress_calls);
        let first = optimize_channel_eq_with_exact_de_checkpoint_detailed(
            &curve(),
            &config,
            None,
            48_000.0,
            Some(Box::new(move |_, _, _| {
                progress_counter.fetch_add(1, Ordering::Relaxed);
                autoeq_optim::de::CallbackAction::Continue
            })),
            exact_options(None, Arc::clone(&saved), Arc::clone(&first_save_calls)),
        )
        .expect("fresh exact DE should finish");
        let checkpoint = saved
            .lock()
            .expect("test checkpoint mutex")
            .clone()
            .expect("fresh exact run persisted checkpoints");
        let terminal = checkpoint
            .checkpoint()
            .terminal
            .as_ref()
            .expect("terminal state was persisted");
        assert!(terminal.finalized);
        assert!(checkpoint.checkpoint().generation > 0);
        assert!(first_progress_calls.load(Ordering::Relaxed) > 0);
        assert!(first_save_calls.load(Ordering::Relaxed) > 1);

        let resumed_save_calls = Arc::new(AtomicUsize::new(0));
        let resumed_progress_calls = Arc::new(AtomicUsize::new(0));
        let progress_counter = Arc::clone(&resumed_progress_calls);
        let resumed_saved = Arc::new(Mutex::new(None));
        let resumed = optimize_channel_eq_with_exact_de_checkpoint_detailed(
            &curve(),
            &config,
            None,
            48_000.0,
            Some(Box::new(move |_, _, _| {
                progress_counter.fetch_add(1, Ordering::Relaxed);
                autoeq_optim::de::CallbackAction::Continue
            })),
            exact_options(
                Some(checkpoint),
                resumed_saved,
                Arc::clone(&resumed_save_calls),
            ),
        )
        .expect("finalized exact checkpoint should reconstruct without search");

        assert_eq!(first.loss.to_bits(), resumed.loss.to_bits());
        assert_eq!(first.filters.len(), resumed.filters.len());
        for (first_filter, resumed_filter) in first.filters.iter().zip(&resumed.filters) {
            assert_eq!(
                format!("{:?}", first_filter.filter_type),
                format!("{:?}", resumed_filter.filter_type)
            );
            assert_eq!(first_filter.freq.to_bits(), resumed_filter.freq.to_bits());
            assert_eq!(first_filter.srate.to_bits(), resumed_filter.srate.to_bits());
            assert_eq!(first_filter.q.to_bits(), resumed_filter.q.to_bits());
            assert_eq!(
                first_filter.db_gain.to_bits(),
                resumed_filter.db_gain.to_bits()
            );
        }
        assert_eq!(
            first.optimizer_evidence[0].evaluation_count,
            resumed.optimizer_evidence[0].evaluation_count,
            "logical cumulative DE count must survive terminal replay"
        );
        assert_eq!(resumed_progress_calls.load(Ordering::Relaxed), 0);
        assert_eq!(resumed_save_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn exact_mode_refuses_refinement_and_identity_filter_before_dispatch() {
        for (refine, num_filters) in [(true, 1), (false, 0)] {
            let mut config = config();
            config.algorithm = "autoeq:de".into();
            config.seed = Some(42);
            config.refine = refine;
            config.num_filters = num_filters;
            let save_calls = Arc::new(AtomicUsize::new(0));
            let save_counter = Arc::clone(&save_calls);
            let result = optimize_channel_eq_with_exact_de_checkpoint_detailed(
                &curve(),
                &config,
                None,
                48_000.0,
                None,
                crate::eq::exact_recovery::ExactDERecoveryOptions::new(
                    "room-recovery/refusal",
                    None,
                    Box::new(move |_| {
                        save_counter.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    }),
                )
                .expect("valid refusal options"),
            );
            assert!(result.is_err());
            assert_eq!(save_calls.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn exact_callback_stop_cannot_replay_as_success() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.strategy = "rand1bin".into();
        config.num_filters = 1;
        config.max_iter = 48;
        config.population = 4;
        config.seed = Some(42);
        config.refine = false;
        config.min_filter_improvement = 0.0;

        let saved = Arc::new(Mutex::new(None));
        let first_save_calls = Arc::new(AtomicUsize::new(0));
        let stop_result = optimize_channel_eq_with_exact_de_checkpoint_detailed(
            &curve(),
            &config,
            None,
            48_000.0,
            Some(Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop)),
            exact_options(None, Arc::clone(&saved), Arc::clone(&first_save_calls)),
        );
        assert!(
            stop_result.is_err(),
            "observer Stop must not produce a candidate"
        );
        assert!(first_save_calls.load(Ordering::Relaxed) >= 1);
        let cancelled_checkpoint = saved
            .lock()
            .expect("test checkpoint mutex")
            .clone()
            .expect("the checkpoint save callback observed the cancellation state");
        let terminal = cancelled_checkpoint
            .checkpoint()
            .terminal
            .as_ref()
            .expect("callback stop is represented as a terminal checkpoint");
        assert!(terminal.finalized);
        assert_eq!(terminal.message, "Optimization stopped by callback");

        let replay_save_calls = Arc::new(AtomicUsize::new(0));
        let replay_progress_calls = Arc::new(AtomicUsize::new(0));
        let progress_counter = Arc::clone(&replay_progress_calls);
        let replay = optimize_channel_eq_with_exact_de_checkpoint_detailed(
            &curve(),
            &config,
            None,
            48_000.0,
            Some(Box::new(move |_, _, _| {
                progress_counter.fetch_add(1, Ordering::Relaxed);
                autoeq_optim::de::CallbackAction::Continue
            })),
            exact_options(
                Some(cancelled_checkpoint),
                Arc::new(Mutex::new(None)),
                Arc::clone(&replay_save_calls),
            ),
        );
        assert!(
            replay.is_err(),
            "a saved cancellation cannot replay as success"
        );
        assert_eq!(replay_progress_calls.load(Ordering::Relaxed), 0);
        assert_eq!(replay_save_calls.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn controlled_pipeline_nsga_front_validation_survives_exact_search_cap() {
        for algorithm in ["autoeq:nsga2", "autoeq:nsga3"] {
            for multi in [false, true] {
                let mut config = config();
                config.algorithm = algorithm.into();
                config.population = 16;
                let control = OptimizerRunControl::new(positive(16));
                let output = if multi {
                    optimize_channel_eq_multi_controlled_detailed(
                        &[curve(), curve()],
                        &config,
                        &MultiMeasurementConfig::default(),
                        None,
                        48000.0,
                        None,
                        &control,
                        positive(16),
                    )
                } else {
                    optimize_channel_eq_controlled_detailed(
                        &curve(),
                        &config,
                        None,
                        48000.0,
                        None,
                        &control,
                        positive(16),
                    )
                }
                .unwrap_or_else(|error| panic!("{algorithm} multi={multi}: {error}"));
                assert_eq!(output.stages.len(), 1);
                assert_eq!(output.snapshot.evaluations_started, 16);
                assert_eq!(output.snapshot.evaluations_refused, 0);
                assert_eq!(output.snapshot.validation_evaluations_refused, 0);
                assert!(output.snapshot.validation_evaluations_completed > 0);
                assert_eq!(
                    output.snapshot.validation_component_evaluations_completed,
                    output.snapshot.validation_evaluations_completed * if multi { 2 } else { 1 },
                );
                if multi {
                    assert!(output.stages.iter().all(|stage| {
                        stage
                            .evidence
                            .multi_input_normalization
                            .as_ref()
                            .is_some_and(|normalization| normalization.objectives.len() == 2)
                    }));
                }
                assert!(output.result.loss.is_finite());
                assert_drained(&output.snapshot);
            }
        }
    }

    #[test]
    fn controlled_pipeline_refinement_uses_remaining_shared_budget() {
        let mut config = config();
        config.refine = true;
        let control = OptimizerRunControl::new(positive(64));
        let output = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            None,
            &control,
            positive(32),
        )
        .unwrap();
        assert_eq!(output.stages.len(), 2);
        assert_eq!(output.stages[0].evidence.algorithm, "autoeq:cobra");
        assert_eq!(output.stages[1].evidence.algorithm, "autoeq:cobyla");
        let stage_counts: usize = output
            .stages
            .iter()
            .map(|stage| stage.stage_snapshot.unwrap().evaluations_started)
            .sum();
        assert_eq!(stage_counts, output.snapshot.evaluations_started);
        assert!(
            output
                .stages
                .iter()
                .all(|stage| stage.stage_snapshot.unwrap().evaluations_started <= 32)
        );
        assert!(
            output
                .stages
                .iter()
                .all(|stage| stage.evidence.input_normalization.is_some())
        );
        assert!(output.snapshot.validation_evaluations_completed > 0);
        assert!(output.result.loss.is_finite());
        assert_drained(&output.snapshot);
    }

    #[test]
    fn controlled_multi_adaptive_passes_keep_every_seat_under_fresh_stage_caps() {
        let first = curve();
        let mut second = curve();
        second.spl = second.freq.mapv(|frequency| {
            let distance = (frequency / 630.0).log2();
            -5.0 * (-0.5 * (distance / 0.32).powi(2)).exp()
        });
        let curves = [first, second];
        let mut config = config();
        config.num_filters = 3;
        config.min_filter_improvement = 0.001;
        config.min_db = -8.0;
        config.max_db = 3.0;
        config.max_boost_envelope = Some(vec![(40.0, 8.0), (2500.0, 8.0)]);
        config.min_cut_envelope = Some(vec![(40.0, -8.0), (2500.0, -8.0)]);
        let control = OptimizerRunControl::new(positive(192));
        let output = optimize_channel_eq_multi_controlled_detailed(
            &curves,
            &config,
            &MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::WeightedSum,
                ..MultiMeasurementConfig::default()
            },
            None,
            48_000.0,
            None,
            &control,
            positive(64),
        )
        .expect("adaptive optimization should retain its prepared joint objective");

        assert!(
            output.stages.len() >= 2,
            "adaptive path did not run multiple passes"
        );
        assert!(output.snapshot.evaluations_started <= 192);
        assert_eq!(
            output.snapshot.component_evaluations_started,
            output.snapshot.evaluations_started * curves.len(),
            "every search candidate must score both training measurements"
        );
        assert_eq!(
            output.snapshot.component_evaluations_completed,
            output.snapshot.component_evaluations_started
        );
        for stage in &output.stages {
            let stage_counts = stage.stage_snapshot.expect("adaptive stage quota recorded");
            assert_eq!(stage_counts.evaluation_budget, 64);
            assert!(stage_counts.evaluations_started <= 64);
            let profile = &stage.search_profile;
            assert_eq!(profile.dispatch_algorithm, stage.evidence.algorithm);
            assert_eq!(profile.resolved_backend.as_deref(), Some("autoeq:cobra"));
            assert_eq!(profile.effective_evaluation_limit, 64);
            assert_eq!(profile.stage_evaluation_budget, Some(64));
            assert_eq!(profile.parameter_dimension, profile.lower_bounds.len());
            assert_eq!(profile.parameter_dimension, profile.upper_bounds.len());
            let budget = profile
                .budget_profile
                .expect("registered adaptive backend supplies its search profile");
            assert_eq!(
                budget.requested_evaluations,
                profile.effective_evaluation_limit
            );
            assert_eq!(budget.solver_evaluation_limit, Some(64));
            assert_eq!(
                budget.initial_batch_size,
                profile
                    .parameter_dimension
                    .saturating_mul(3)
                    .saturating_add(1)
                    .min(profile.effective_evaluation_limit),
                "per-pass batch profile must use that pass's actual vector dimension"
            );
            assert_eq!(
                stage_counts.component_evaluations_started,
                stage_counts.evaluations_started * curves.len()
            );
            let normalization = stage
                .evidence
                .multi_input_normalization
                .as_ref()
                .expect("all seats retained in stage evidence");
            assert_eq!(normalization.objectives.len(), curves.len());
            assert_ne!(
                normalization.objectives[0].input_curve_identity,
                normalization.objectives[1].input_curve_identity,
                "distinct measurements must not collapse to the first seat"
            );
        }
        assert!(
            output
                .stages
                .windows(2)
                .all(|passes| passes[0].search_profile.parameter_dimension
                    < passes[1].search_profile.parameter_dimension),
            "adaptive passes with more filters must report their larger dispatched vectors"
        );
        assert_eq!(output.result.optimizer_evidence.len(), output.stages.len());
        assert!(
            output
                .result
                .filters
                .iter()
                .all(|filter| { (-8.0 - 1e-6..=8.0 + 1e-6).contains(&filter.db_gain) })
        );
        let realized = autoeq_core::response::compute_peq_complex_response(
            &output.result.filters,
            &curves[0].freq,
            48_000.0,
        );
        let peak_cascade_db = realized
            .iter()
            .map(|value| 20.0 * value.norm().log10())
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            peak_cascade_db <= config.max_db + 0.05,
            "adaptive multi-measurement output exceeded the summed-cascade ceiling: {peak_cascade_db:.4} dB"
        );
        assert!(output.result.loss.is_finite());
        assert_drained(&output.snapshot);
    }

    #[test]
    fn controlled_multi_adaptive_preflight_refusal_keeps_prepared_seat_identities() {
        let curves = [curve(), curve()];
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.num_filters = 2;
        config.min_filter_improvement = 0.001;
        let control = OptimizerRunControl::new(positive(8));
        let error = optimize_channel_eq_multi_controlled_detailed(
            &curves,
            &config,
            &MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::WeightedSum,
                ..MultiMeasurementConfig::default()
            },
            None,
            48_000.0,
            None,
            &control,
            positive(1),
        )
        .expect_err("DE cannot start its complete initialization batch under one score");

        assert_eq!(error.snapshot().evaluations_started, 0);
        assert_eq!(error.stages().len(), 1);
        let stage = &error.stages()[0];
        assert!(matches!(
            &stage.dispatch,
            OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
        ));
        assert_eq!(stage.stage_snapshot.unwrap().evaluations_started, 0);
        assert_eq!(
            stage
                .evidence
                .multi_input_normalization
                .as_ref()
                .expect("prepared identities survive preflight refusal")
                .objectives
                .len(),
            curves.len()
        );
    }

    #[test]
    fn controlled_multi_adaptive_refuses_candidate_outside_strict_cut_envelope() {
        let first = curve();
        let mut second = curve();
        second.spl = second.freq.mapv(|frequency| {
            let distance = (frequency / 630.0).log2();
            -5.0 * (-0.5 * (distance / 0.32).powi(2)).exp()
        });
        let curves = [first, second];
        let mut config = config();
        config.num_filters = 3;
        config.min_filter_improvement = 0.001;
        config.min_db = -2.5;
        config.max_db = 3.0;
        config.max_boost_envelope = Some(vec![(40.0, 1.5), (2500.0, 1.5)]);
        config.min_cut_envelope = Some(vec![(40.0, -2.5), (2500.0, -2.5)]);
        let control = OptimizerRunControl::new(positive(192));

        let error = optimize_channel_eq_multi_controlled_detailed(
            &curves,
            &config,
            &MultiMeasurementConfig {
                strategy: MultiMeasurementStrategy::WeightedSum,
                ..MultiMeasurementConfig::default()
            },
            None,
            48_000.0,
            None,
            &control,
            positive(64),
        )
        .expect_err("a candidate beyond the configured cut envelope must be refused");

        assert!(
            error
                .to_string()
                .contains("composite gain envelope breached"),
            "the refusal should identify the violated correction envelope: {error}"
        );
        // Objective regularizers may stop the adaptive loop before all three
        // passes. Refusal must still preserve exact counts for every run pass.
        assert!((1..=3).contains(&error.stages().len()));
        let started: usize = error
            .stages()
            .iter()
            .map(|stage| {
                let snapshot = stage
                    .stage_snapshot
                    .expect("adaptive pass has a quota receipt");
                assert!(snapshot.evaluations_started <= 64);
                snapshot.evaluations_started
            })
            .sum();
        assert_eq!(error.snapshot().evaluations_started, started);
        assert!((1..=192).contains(&started));
        assert!(error.stages().iter().all(|stage| {
            stage
                .evidence
                .multi_input_normalization
                .as_ref()
                .is_some_and(|normalization| normalization.objectives.len() == curves.len())
        }));
    }

    #[test]
    fn controlled_pipeline_exhausted_global_skips_refinement_single_and_multi() {
        let mut config = config();
        config.refine = true;
        for multi in [false, true] {
            let control = OptimizerRunControl::new(positive(32));
            let output = if multi {
                optimize_channel_eq_multi_controlled_detailed(
                    &[curve(), curve()],
                    &config,
                    &MultiMeasurementConfig::default(),
                    None,
                    48000.0,
                    None,
                    &control,
                    positive(32),
                )
            } else {
                optimize_channel_eq_controlled_detailed(
                    &curve(),
                    &config,
                    None,
                    48000.0,
                    None,
                    &control,
                    positive(32),
                )
            }
            .unwrap();
            assert_eq!(output.stages.len(), 1);
            assert_eq!(output.snapshot.evaluations_started, 32);
            assert_eq!(
                output.snapshot.component_evaluations_started,
                32 * if multi { 2 } else { 1 }
            );
            assert!(output.result.loss.is_finite());
            assert_drained(&output.snapshot);
        }
    }

    #[test]
    fn controlled_pipeline_adaptive_refusal_preserves_last_finalized_winner() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.population = 4;
        config.num_filters = 4;
        config.min_filter_improvement = 1e-12;
        let control = OptimizerRunControl::new(positive(33));
        let output = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            None,
            &control,
            positive(32),
        )
        .unwrap();
        assert_eq!(output.stages.len(), 2);
        assert!(matches!(
            output.stages[1].dispatch,
            OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
        ));
        assert!(
            output.snapshot.evaluations_started > 0 && output.snapshot.evaluations_started <= 32
        );
        assert_eq!(
            output.snapshot.evaluations_started,
            output.stages[0].stage_snapshot.unwrap().evaluations_started
        );
        assert!(
            !output
                .result
                .optimizer_evidence
                .last()
                .unwrap()
                .selected_for_output
        );
        assert!(
            output
                .result
                .optimizer_evidence
                .iter()
                .any(|evidence| evidence.selected_for_output)
        );
        assert!(output.result.loss.is_finite());
        assert_drained(&output.snapshot);
    }

    #[test]
    fn controlled_adaptive_lower_root_budget_lowers_search_evaluations() {
        let run = |root_budget: usize| {
            let mut config = config();
            config.algorithm = "autoeq:de".into();
            config.population = 4;
            config.num_filters = 4;
            config.min_filter_improvement = 1e-12;
            let control = OptimizerRunControl::new(positive(root_budget));
            let output = optimize_channel_eq_controlled_detailed(
                &curve(),
                &config,
                None,
                48000.0,
                None,
                &control,
                positive(192),
            )
            .expect("adaptive refusal preserves a winner");
            let stage_sum: usize = output
                .stages
                .iter()
                .map(|stage| stage.stage_snapshot.unwrap().evaluations_started)
                .sum();
            assert_eq!(
                stage_sum, output.snapshot.evaluations_started,
                "stage counters must reconcile with the root snapshot"
            );
            output.snapshot
        };
        let small = run(96);
        let large = run(192);
        assert!(small.evaluations_started <= 96, "small root: {small:?}");
        assert!(large.evaluations_started <= 192, "large root: {large:?}");
        assert!(
            small.evaluations_started < large.evaluations_started,
            "lowering the root budget must lower actual work: {} vs {}",
            small.evaluations_started,
            large.evaluations_started
        );
    }

    #[test]
    fn adaptive_run_records_observation_checkpoints_for_would_stop_replay() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        config.population = 4;
        config.num_filters = 4;
        config.min_filter_improvement = 1e-12;
        let control = OptimizerRunControl::new(positive(192));
        let output = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            None,
            &control,
            positive(192),
        )
        .expect("adaptive run");
        let checkpoints = &output.result.search_checkpoints;
        assert!(!checkpoints.is_empty(), "adaptive passes must be recorded");
        assert_eq!(checkpoints[0].unit_index, 1);
        for window in checkpoints.windows(2) {
            assert_eq!(window[1].unit_index, window[0].unit_index + 1);
            assert!(window[1].cumulative_evaluations >= window[0].cumulative_evaluations);
            assert!(window[1].elapsed_ms >= window[0].elapsed_ms);
            assert!(
                window[1].best_loss <= window[0].best_loss + 1e-12,
                "retained best must never regress: {window:?}"
            );
            assert!(window[1].distinct_candidates >= window[0].distinct_candidates);
        }
        for checkpoint in checkpoints {
            assert_eq!(checkpoint.best_fingerprint.len(), 64);
            assert!(checkpoint.binding_constraint.distance.is_finite());
        }
        let report = crate::eq::replay_would_stop(
            checkpoints,
            crate::eq::WouldStopPolicy {
                min_units: 2,
                patience: 2,
                min_improvement: 0.01,
            },
        )
        .expect("would-stop replay over the live trajectory");
        assert_eq!(
            report.full_budget_loss,
            checkpoints.last().unwrap().best_loss
        );
        if report.would_stop_unit.is_some() {
            assert!(report.evaluations_saved <= checkpoints.last().unwrap().cumulative_evaluations);
        }
    }

    #[test]
    fn controlled_pipeline_initial_preflight_refuses_without_scoring() {
        let mut config = config();
        config.algorithm = "autoeq:de".into();
        let control = OptimizerRunControl::new(positive(1));
        let error = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            None,
            &control,
            positive(1),
        )
        .unwrap_err();
        assert_eq!(error.stages().len(), 1);
        assert!(matches!(
            error.stages()[0].dispatch,
            OptimizerDispatchOutcome::NotStartedBudgetRefusal(_)
        ));
        assert_eq!(error.snapshot().evaluations_started, 0);
        assert_eq!(error.snapshot().validation_evaluations_started, 0);
        assert_drained(&error.snapshot());
    }

    #[test]
    fn controlled_pipeline_observer_stop_blocks_validation_and_refinement() {
        let mut config = config();
        config.refine = true;
        let control = OptimizerRunControl::new(positive(64));
        let error = optimize_channel_eq_controlled_detailed(
            &curve(),
            &config,
            None,
            48000.0,
            Some(Box::new(|_, _, _| autoeq_optim::de::CallbackAction::Stop)),
            &control,
            positive(32),
        )
        .unwrap_err();
        assert!(error.snapshot().cancellation_requested);
        assert_eq!(error.stages().len(), 1);
        assert_eq!(error.snapshot().validation_evaluations_started, 0);
        assert_drained(&error.snapshot());
    }

    #[test]
    fn controlled_pipeline_preexisting_stop_and_deadline_do_no_work() {
        for deadline in [false, true] {
            let control = OptimizerRunControl::new(positive(64));
            if deadline {
                control.request_deadline();
            } else {
                control.request_cancel();
            }
            let error = optimize_channel_eq_controlled_detailed(
                &curve(),
                &config(),
                None,
                48000.0,
                None,
                &control,
                positive(32),
            )
            .unwrap_err();
            assert!(error.stages().is_empty());
            assert_eq!(error.snapshot().evaluations_started, 0);
            assert_eq!(error.snapshot().validation_evaluations_started, 0);
        }
    }

    #[test]
    fn controlled_pipeline_custom_backend_has_no_unbounded_fallback() {
        let control = OptimizerRunControl::new(positive(64));
        let context = EqRunControl::new(&control, positive(32));
        let backend = autoeq_optim::optim::MockOptimizerBackend::default();
        let result = optimize_channel_eq_inner_with_control(
            &curve(),
            &config(),
            None,
            48000.0,
            None,
            None,
            None,
            &backend,
            Some(&context),
            None,
        );
        let error = context.finish(result).unwrap_err();
        assert!(error.reason.contains("does not support controlled runs"));
        assert_eq!(error.snapshot().evaluations_started, 0);
        assert_eq!(error.snapshot().validation_evaluations_started, 0);
    }
}
