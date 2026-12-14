use super::super::helpers::build_optim_params;
use super::super::resources::{self, EqResources};
use super::apply::apply_noise_aware_filter_threshold;
use super::helpers::align_multi_measurement_curves;
use super::helpers::bootstrap_uncertainty_depth;
use super::helpers::captured_loss_noise_floor;
use super::helpers::mode_proximity_evidence_for_curve;
use super::helpers::power_average_loss_noise_floor;
use super::helpers::uncertainty_scaled_optimizer_config;
use crate::Curve;
use crate::PeqModel;
use crate::analysis::rir_prototype::build_weighted_prototype_with_capture;
use crate::analysis::spatial_robustness::{self, SpatialRobustnessConfig};
use autoeq_optim::loss::LossType;
use autoeq_optim::optim::MultiObjectiveData;
use autoeq_optim::optim::setup::setup_objective_data;
use roomeq_model::{MultiMeasurementConfig, MultiMeasurementStrategy, OptimizerConfig};
use std::error::Error;
use std::sync::Arc;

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
        let resampled = crate::analysis::spatial_robustness::bootstrap_resampled_curves(
            curves,
            &crate::analysis::spatial_robustness::BootstrapConfig {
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
    let shared_erb_filterbank = if config.psychoacoustic
        && let Some(first) = curves.first()
        && let Some(freqs_slice) = first.freq.as_slice()
        && !freqs_slice.is_empty()
        && curves.iter().all(|c| c.freq == first.freq)
    {
        Some(autoeq_core::erb_roex::ErbRoexFilterbank::new(
            freqs_slice,
            autoeq_core::erb_roex::DEFAULT_ERB_ROEX_CHANNELS,
        ))
    } else {
        None
    };
    let build_seat_null_mask =
        config.asymmetric_loss || config.loss_type == "flat" || config.loss_type == "epa";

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

        let seat_null_suppression = if build_seat_null_mask {
            let null_cfg = crate::analysis::impulse_analysis::NullDetectionConfig::default();
            let nulls = crate::analysis::impulse_analysis::detect_narrow_nulls(
                &normalized_curve.freq,
                &normalized_curve.spl,
                &null_cfg,
            );
            let mut mask = crate::analysis::impulse_analysis::build_null_suppression_mask(
                &normalized_curve.freq,
                &nulls,
            );
            if config.asymmetric_loss
                && let Some(phase) = normalized_curve.phase.as_ref()
                && phase.len() == normalized_curve.freq.len()
                && phase.iter().all(|v| v.is_finite())
            {
                let (p_min, p_max) = phase
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                        (lo.min(v), hi.max(v))
                    });
                if (p_max - p_min) > 1.0 {
                    let gd_mask = autoeq_optim::roomeq::phase_utils::excess_group_delay_boost_mask(
                        &normalized_curve.freq,
                        &normalized_curve.spl,
                        phase,
                    );
                    let mut sorted_spl: Vec<f64> = normalized_curve
                        .spl
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .collect();
                    sorted_spl.sort_by(|a, b| a.total_cmp(b));
                    let median_spl = sorted_spl.get(sorted_spl.len() / 2).copied().unwrap_or(0.0);
                    for idx in 0..mask.len() {
                        if normalized_curve.spl[idx] < median_spl - 3.0 {
                            let soft_gd = 0.55 + 0.45 * gd_mask[idx].clamp(0.0, 1.0);
                            mask[idx] *= soft_gd;
                        }
                    }
                }
            }
            Some(Arc::new(mask))
        } else {
            None
        };

        // Apply psychoacoustic smoothing if enabled: high-resolution modal
        // smoothing below 200 Hz, blending into asymmetric roex ERB power-mean
        // smoothing (alpha = 1.5) above 200 Hz.
        if config.psychoacoustic {
            let smoothing_config = crate::config_adapter::to_measurement_smoothing(
                config.psychoacoustic_smoothing_config(),
            );
            let modal_smoothed =
                autoeq_optim::read::smooth_psychoacoustic(&normalized_curve, &smoothing_config);
            let mut erb_smoothed = match shared_erb_filterbank.as_ref() {
                Some(fb) => autoeq_core::erb_roex::smooth_erb_power_curve_with_filterbank(
                    &normalized_curve,
                    fb,
                    autoeq_core::erb_roex::DEFAULT_ERB_POWER_ALPHA,
                ),
                None => autoeq_core::erb_roex::smooth_erb_power_curve(
                    &normalized_curve,
                    autoeq_core::erb_roex::DEFAULT_ERB_POWER_ALPHA,
                ),
            };
            let splice_lo = 300.0_f64.max(effective_min_freq);
            let splice_hi = 800.0_f64.min(effective_max_freq);
            let (align_lo, align_hi) = if splice_hi > splice_lo * 1.05 {
                (splice_lo, splice_hi)
            } else {
                (effective_min_freq, effective_max_freq)
            };
            let (mut diff_val_sum, mut diff_w_sum) = (0.0_f64, 0.0_f64);
            let nf = modal_smoothed.freq.len();
            for bin in 0..nf {
                let f = modal_smoothed.freq[bin];
                if f >= align_lo && f <= align_hi && f > 0.0 {
                    let d = erb_smoothed.spl[bin] - modal_smoothed.spl[bin];
                    if d.is_finite() {
                        let w = if nf <= 1 {
                            1.0
                        } else if bin == 0 {
                            (modal_smoothed.freq[1].max(1e-9) / f).ln().max(1e-6)
                        } else if bin + 1 == nf {
                            (f / modal_smoothed.freq[nf - 2].max(1e-9)).ln().max(1e-6)
                        } else {
                            (0.5 * (modal_smoothed.freq[bin + 1].max(1e-9)
                                / modal_smoothed.freq[bin - 1].max(1e-9))
                            .ln())
                            .max(1e-6)
                        };
                        diff_val_sum += w * d;
                        diff_w_sum += w;
                    }
                }
            }
            if diff_w_sum > 0.0 {
                erb_smoothed.spl -= diff_val_sum / diff_w_sum;
            }
            let mut blended = modal_smoothed.clone();
            let mut blended_widths = Vec::with_capacity(blended.freq.len());
            for bin in 0..blended.freq.len() {
                let f = blended.freq[bin];
                let alpha = if f <= 300.0 {
                    0.0
                } else if f >= 800.0 {
                    1.0
                } else {
                    (f.ln() - 300.0_f64.ln()) / (800.0_f64.ln() - 300.0_f64.ln())
                };
                blended.spl[bin] =
                    (1.0 - alpha) * modal_smoothed.spl[bin] + alpha * erb_smoothed.spl[bin];
                if f.is_finite() && f > 0.0 {
                    let modal_w = 1.0
                        / autoeq_core::curve_transforms::calculate_variable_n(f, &smoothing_config);
                    let erb_w = autoeq_core::erb_roex::erb_width_octaves(f);
                    blended_widths.push((f, (1.0 - alpha) * modal_w + alpha * erb_w));
                }
            }
            blended.resolution = Some(
                normalized_curve
                    .retained_resolution()
                    .with_smoothing(blended_widths)
                    .unwrap_or_else(|| {
                        Arc::new(autoeq_core::resolution::MeasurementResolution::unsupported())
                    }),
            );
            normalized_curve = blended;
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

        super::super::helpers::apply_q_rail_penalty(&mut objective_data, config);
        super::super::helpers::apply_resolution_guard(
            &mut objective_data,
            &normalized_curve,
            config,
        );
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
            if config.asymmetric_loss || config.asymmetric_loss_config.is_some() {
                crate::config_adapter::to_optimizer_asymmetric_loss(config.asymmetric_loss_config())
            } else {
                autoeq_optim::loss::AsymmetricLossConfig::symmetric()
            };
        objective_data.smoothness_penalty = optim_params_multi.smoothness_penalty.clone();
        objective_data.max_boost_envelope =
            crate::excursion::effective_max_boost_envelope(curve, config);
        objective_data.min_cut_envelope = config.min_cut_envelope.clone();
        if let Some((ext_freq, ext_w)) = resources.and_then(|r| r.external_per_bin_weights.as_ref())
        {
            let ext_curve = Curve {
                freq: ext_freq.clone(),
                spl: ext_w.clone(),
                ..Default::default()
            };
            let interp = autoeq_core::interpolate_log_space(&objective_data.freqs, &ext_curve)
                .spl
                .mapv(|v| v.max(0.0));
            objective_data.per_bin_weights = Some(match objective_data.per_bin_weights.take() {
                Some(existing) => Arc::new(existing.as_ref() * &interp),
                None => Arc::new(interp),
            });
        }
        let seat_proximity = mode_proximity_evidence_for_curve(
            curve,
            config,
            effective_min_freq,
            effective_max_freq,
        );
        objective_data.temporal_masking_modes = seat_proximity
            .iter()
            .filter_map(|m| {
                m.temporal_severity_db.filter(|&sev| sev > 0.0).map(|sev| {
                    autoeq_optim::loss::epa::score::TemporalMaskingMode {
                        frequency: m.frequency_hz,
                        q: m.q,
                        prominence_db: m.prominence_db,
                        temporal_severity_db: sev,
                    }
                })
            })
            .collect();
        objective_data.mode_proximity_evidence = seat_proximity;
        objective_data.null_suppression = seat_null_suppression;
        if let Some(depth) = spatial_correction_depth.as_ref() {
            if depth.len() != objective_data.deviation.len() {
                return Err("spatial correction-depth grid does not match objective grid".into());
            }
            objective_data.deviation = Arc::new(objective_data.deviation.as_ref() * depth);
        }
        objective_data.prepared = Default::default();
        objective_data.objective = (!matches!(
            objective_data.loss_type,
            LossType::SpeakerFlat
                | LossType::HeadphoneFlat
                | LossType::SpeakerFlatAsymmetric
                | LossType::Epa
        ))
        .then(|| objective_data.build_objective());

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
    primary.null_suppression = aggregate_multi_seat_null_suppression(
        &multi_data.objectives,
        &multi_data.weights,
        &primary.freqs,
    );
    if matches!(
        multi_config.strategy,
        MultiMeasurementStrategy::VariancePenalized | MultiMeasurementStrategy::SpatialRobustness
    ) && multi_data.objectives.len() >= 2
    {
        let baselines: Vec<f64> = multi_data
            .objectives
            .iter()
            .map(|obj| autoeq_optim::optim::compute_base_fitness(&[], obj))
            .collect();
        if baselines.iter().all(|b| b.is_finite()) {
            primary.seat_regression_hinge = Some(autoeq_optim::SeatRegressionHinge {
                baselines,
                tolerance: 0.15,
                weight: 25.0,
            });
        }
    }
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

/// Aggregate per-seat null-suppression masks into a permutation-invariant
/// multi-seat consensus mask on `target_freqs`.
///
/// Each seat still applies its own exact `null_suppression` mask and
/// `NullBoostPenalty` during multi-objective fitness evaluation; this
/// aggregated mask is attached to the wrapper `primary` objective for
/// post-optimization null-boost pruning. Using the per-bin maximum across
/// active seats ensures post-hoc pruning only zeroes a boost when every seat
/// agrees the frequency sits inside a suppressed null — preventing a localized
/// spatial cancellation at one seat from vetoing a boost that serves the other
/// seats (especially under `Minimax`, where a non-suppressed seat can be the
/// active worst seat).
fn aggregate_multi_seat_null_suppression(
    objectives: &[autoeq_optim::optim::ObjectiveData],
    weights: &[f64],
    target_freqs: &ndarray::Array1<f64>,
) -> Option<Arc<ndarray::Array1<f64>>> {
    if target_freqs.is_empty() || objectives.iter().all(|obj| obj.null_suppression.is_none()) {
        return None;
    }
    let mut combined = ndarray::Array1::<f64>::zeros(target_freqs.len());
    let mut any_active = false;
    for (obj, &w) in objectives.iter().zip(weights.iter()) {
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        any_active = true;
        match obj.null_suppression.as_deref() {
            Some(mask)
                if mask.len() == target_freqs.len()
                    && obj.freqs.as_ref() == target_freqs =>
            {
                for (acc, &m) in combined.iter_mut().zip(mask.iter()) {
                    *acc = (*acc).max(m.clamp(0.0, 1.0));
                }
            }
            Some(mask) if mask.len() == obj.freqs.len() && !mask.is_empty() => {
                let mask_curve = Curve {
                    freq: obj.freqs.as_ref().clone(),
                    spl: mask.clone(),
                    ..Default::default()
                };
                let interp = autoeq_core::interpolate_log_space(target_freqs, &mask_curve).spl;
                for (acc, &m) in combined.iter_mut().zip(interp.iter()) {
                    *acc = (*acc).max(m.clamp(0.0, 1.0));
                }
            }
            _ => {
                combined.fill(1.0);
                break;
            }
        }
    }
    any_active.then(|| Arc::new(combined))
}

#[cfg(test)]
mod multi_seat_null_mask_tests {
    use super::aggregate_multi_seat_null_suppression;
    use autoeq_optim::loss::LossType;
    use autoeq_optim::optim::ObjectiveDataBuilder;
    use ndarray::Array1;

    fn seat_with_mask(freqs: &Array1<f64>, mask: Array1<f64>) -> autoeq_optim::optim::ObjectiveData {
        ObjectiveDataBuilder::new(
            freqs.clone(),
            Array1::zeros(freqs.len()),
            Array1::zeros(freqs.len()),
            48_000.0,
            crate::PeqModel::Pk,
            LossType::SpeakerFlatAsymmetric,
        )
        .freq_range(20.0, 1_000.0)
        .null_suppression(mask)
        .build()
        .expect("valid seat objective")
    }

    #[test]
    fn aggregated_mask_is_permutation_invariant_and_only_suppresses_shared_nulls() {
        let freqs = ndarray::arr1(&[60.0, 80.0, 100.0, 150.0]);
        // Bin 1 (80 Hz): localized null at seat 0 only (seat 1 is unsuppressed).
        // Bin 2 (100 Hz): shared null across both seats.
        let seat_a = seat_with_mask(&freqs, ndarray::arr1(&[1.0, 0.0, 0.0, 1.0]));
        let seat_b = seat_with_mask(&freqs, ndarray::arr1(&[1.0, 1.0, 0.1, 1.0]));
        let weights = [0.5, 0.5];

        let ab = aggregate_multi_seat_null_suppression(&[seat_a.clone(), seat_b.clone()], &weights, &freqs)
            .expect("aggregated mask");
        let ba = aggregate_multi_seat_null_suppression(&[seat_b, seat_a], &weights, &freqs)
            .expect("aggregated mask");

        assert_eq!(ab.as_ref(), ba.as_ref(), "must be permutation-invariant");
        assert_eq!(ab[0], 1.0);
        assert_eq!(ab[1], 1.0, "localized single-seat null must not veto other seats");
        assert!(ab[2] < 0.5, "shared room-wide null must stay suppressed (< 0.5), got {}", ab[2]);
        assert_eq!(ab[3], 1.0);
    }
}
