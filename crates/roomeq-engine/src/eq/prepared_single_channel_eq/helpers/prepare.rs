use super::super::super::consts::decide_schroeder_override;
use super::super::super::helpers::{apply_q_rail_penalty, build_optim_params};
use super::super::super::representative::measure_bass_rt60;
use super::super::super::resources::{self, EqResources};
use super::super::super::types::PreparedSingleChannelEq;
use crate::Curve;
use crate::PeqModel;
use crate::analysis::frequency_grid::{
    DEFAULT_ROOM_EQ_FREQUENCY_SAMPLES, clipped_room_eq_frequency_grid, same_frequency_grid,
};
use crate::analysis::impulse_analysis;
use autoeq_optim::loss::LossType;
use autoeq_optim::optim::setup::setup_objective_data;
use roomeq_model::OptimizerConfig;
use std::collections::HashMap;
use std::error::Error;

/// Blend modal steady-state SPL below the Schroeder frequency with
/// level-aligned FDW direct-sound SPL above the Schroeder frequency using
/// a smooth half-octave logistic transition:
///
/// $$\alpha_S(f) = \frac{1}{1 + \exp\left(-\frac{\ln(f / f_S)}{\ln\sqrt{2}}\right)}$$
pub(crate) fn blend_modal_and_fdw_spl(
    freqs: &ndarray::Array1<f64>,
    modal_spl: &ndarray::Array1<f64>,
    fdw_spl: &ndarray::Array1<f64>,
    schroeder_freq: f64,
) -> ndarray::Array1<f64> {
    let n = freqs.len();
    if n == 0
        || modal_spl.len() != n
        || fdw_spl.len() != n
        || !schroeder_freq.is_finite()
        || schroeder_freq <= 0.0
    {
        return modal_spl.clone();
    }

    // Robustly align FDW level to modal SPL using the median difference across
    // `f >= schroeder_freq` (falling back to all finite bins). Using the median
    // over the upper band makes alignment immune to localized comb-filter
    // notches near f_S and to narrow reflection peaks in the modal curve.
    let mut diffs: Vec<f64> = (0..n)
        .filter_map(|i| {
            let f = freqs[i];
            (f >= schroeder_freq && modal_spl[i].is_finite() && fdw_spl[i].is_finite())
                .then_some(modal_spl[i] - fdw_spl[i])
        })
        .collect();
    if diffs.is_empty() {
        diffs = (0..n)
            .filter_map(|i| {
                (modal_spl[i].is_finite() && fdw_spl[i].is_finite())
                    .then_some(modal_spl[i] - fdw_spl[i])
            })
            .collect();
    }
    let align_offset = if diffs.is_empty() {
        0.0
    } else {
        diffs.sort_by(|a, b| a.total_cmp(b));
        diffs[diffs.len() / 2]
    };

    let width = std::f64::consts::LN_2 * 0.5; // ln(sqrt(2))
    ndarray::Array1::from_vec(
        (0..n)
            .map(|i| {
                let f = freqs[i];
                if !f.is_finite()
                    || f <= 0.0
                    || !modal_spl[i].is_finite()
                    || !fdw_spl[i].is_finite()
                {
                    return modal_spl[i];
                }
                let x = ((f / schroeder_freq).ln() / width).clamp(-40.0, 40.0);
                let alpha = 1.0 / (1.0 + (-x).exp());
                (1.0 - alpha) * modal_spl[i] + alpha * (fdw_spl[i] + align_offset)
            })
            .collect(),
    )
}

/// Prepare shared data for single-channel EQ optimization.
///
/// Handles normalization, psychoacoustic smoothing, target curve, deviation,
/// and objective data setup. The result is independent of filter count so it
/// can be reused across multiple optimization passes.
#[cfg(test)]
pub(in super::super::super) fn prepare_single_channel_eq(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
) -> Result<PreparedSingleChannelEq, Box<dyn Error>> {
    prepare_single_channel_eq_with_normalization(curve, config, resources, sample_rate, None)
}

pub(in super::super::super) fn prepare_single_channel_eq_with_normalization(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    normalization_mean_spl: Option<f64>,
) -> Result<PreparedSingleChannelEq, Box<dyn Error>> {
    // Public optimizer callers may provide the same response on arbitrary
    // linear, logarithmic, or warped grids. Evaluate every single-channel
    // objective on RoomEQ's canonical hybrid grid so sample density does not
    // change the fitted filter. The caller's original curve remains untouched
    // for reporting and display.
    let canonical_curve = clipped_room_eq_frequency_grid(curve, DEFAULT_ROOM_EQ_FREQUENCY_SAMPLES)
        .filter(|frequency_grid| !same_frequency_grid(&curve.freq, frequency_grid))
        .map(|frequency_grid| autoeq_core::interpolate_log_space(&frequency_grid, curve));
    let curve = canonical_curve.as_ref().unwrap_or(curve);

    prepare_single_channel_eq_with_spin(
        curve,
        config,
        resources,
        sample_rate,
        None,
        normalization_mean_spl,
    )
}

pub(in super::super::super) fn prepare_single_channel_eq_with_spin(
    curve: &Curve,
    config: &OptimizerConfig,
    resources: Option<&EqResources>,
    sample_rate: f64,
    spin_data: Option<&HashMap<String, Curve>>,
    normalization_mean_spl: Option<f64>,
) -> Result<PreparedSingleChannelEq, Box<dyn Error>> {
    if curve.freq.len() < 2
        || curve.spl.len() != curve.freq.len()
        || curve
            .phase
            .as_ref()
            .is_some_and(|phase| phase.len() != curve.freq.len())
    {
        return Err("single-channel EQ requires at least two aligned frequency/SPL samples".into());
    }
    // Clamp optimizer frequency range to measurement data range.
    let source_band = curve.retained_resolution().support_band_hz();
    // Missing common support retains the unsupported marker in the objective.
    // Let the existing native bandwidth-refusal lane keep identity rather than
    // failing before it can record why correction was unavailable.
    let data_min_freq = source_band.map_or(curve.freq[0], |[low, _]| curve.freq[0].max(low));
    let data_max_freq = source_band.map_or(curve.freq[curve.freq.len() - 1], |[_, high]| {
        curve.freq[curve.freq.len() - 1].min(high)
    });
    let [configured_min_freq, configured_max_freq] = config.active_correction_band();
    let effective_min_freq = configured_min_freq.max(data_min_freq);
    let effective_max_freq = configured_max_freq.min(data_max_freq);

    let points_in_range = curve
        .freq
        .iter()
        .filter(|&&f| f >= effective_min_freq && f <= effective_max_freq)
        .count();
    log::info!(
        "  Optimizer freq range: configured=[{:.1}, {:.1}], data=[{:.1}, {:.1}], effective=[{:.1}, {:.1}], {} points in range",
        configured_min_freq,
        configured_max_freq,
        data_min_freq,
        data_max_freq,
        effective_min_freq,
        effective_max_freq,
        points_in_range,
    );
    if effective_max_freq <= effective_min_freq || points_in_range < 2 {
        return Err(format!(
            "active correction band [{effective_min_freq:.1}, {effective_max_freq:.1}] Hz has insufficient measured support"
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

    // Normalize the input curve by subtracting the mean SPL in the optimization range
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
    let reference_target = resources::target_curve(curve, resources);
    use roomeq_model::NormalizationReferencePolicy;
    let (mean_spl, reference_policy) = if let Some(reference) = normalization_mean_spl {
        (
            reference,
            NormalizationReferencePolicy::ProvidedSharedReference,
        )
    } else if let Some(reference) = crate::spectral_align::limited_correction_target_reference(
        curve,
        &reference_target,
        effective_max_freq,
    ) {
        (
            reference,
            NormalizationReferencePolicy::LimitedCorrectionTargetReference,
        )
    } else {
        (
            if count > 0 { sum / count as f64 } else { 0.0 },
            NormalizationReferencePolicy::CorrectionBandArithmeticMean,
        )
    };
    if !mean_spl.is_finite() {
        return Err("EQ normalization reference must be finite".into());
    }
    let normalized_curve_unsmoothed = Curve {
        freq: curve.freq.clone(),
        spl: &curve.spl - mean_spl,
        phase: curve.phase.clone(),
        thd_db: curve.thd_db.clone(),
        compression_db: curve.compression_db.clone(),
        resolution: Some(curve.retained_resolution()),
        ..Default::default()
    };
    let identity = |curve: &Curve| -> Result<String, Box<dyn Error>> {
        Ok(
            roomeq_model::decision_ledger::canonical_value_identity(&serde_json::to_value(curve)?)
                .fingerprint,
        )
    };
    let input_normalization = roomeq_model::InputNormalizationEvidence {
        input_curve_identity: identity(curve)?,
        normalized_curve_identity: identity(&normalized_curve_unsmoothed)?,
        applied_gain_db: -mean_spl,
        reference_policy,
        correction_band_hz: [effective_min_freq, effective_max_freq],
        reference_target_identity: if reference_policy
            == NormalizationReferencePolicy::LimitedCorrectionTargetReference
        {
            Some(identity(&reference_target)?)
        } else {
            None
        },
    };

    // Compute decomposed correction weights BEFORE psychoacoustic smoothing.
    // We keep both the per-frequency `correction_weights` (used to weight
    // the deviation the optimizer sees) and the list of detected
    // `room_modes` (used to seed the DE optimizer's smart-initial-guess
    // generator via `ObjectiveData.detected_problems`). Previously this
    // closure returned only the weights and the mode list was discarded
    // after logging — which meant the optimizer re-ran its own cruder
    // `find_peaks` over the smoothed deviation and landed on different
    // frequencies than the SSIR modes.
    let decomposed_result: Option<impulse_analysis::DecomposedCorrectionResult> = config
        .decomposed_correction
        .as_ref()
        .filter(|dc| dc.enabled)
        .map(|dc_config| {
            let mut dc_analysis_config = impulse_analysis::DecomposedCorrectionConfig {
                schroeder_freq: dc_config.schroeder_freq,
                transition_width_oct: dc_config.transition_width_oct,
                min_mode_q: dc_config.min_mode_q,
                min_mode_prominence_db: dc_config.min_mode_prominence_db,
                mode_correction_weight: dc_config.mode_correction_weight,
                early_reflection_weight: dc_config.early_reflection_weight,
                steady_state_weight: dc_config.steady_state_weight,
                fdw_enabled: dc_config.fdw_enabled,
                fdw_cycles: dc_config.fdw_cycles,
                fdw_min_window_ms: dc_config.fdw_min_window_ms,
                fdw_max_window_ms: dc_config.fdw_max_window_ms,
                fdw_smoothing_octaves: dc_config.fdw_smoothing_octaves,
            };

            let result = match resources::analyze_ssir(resources) {
                Some((ssir_result, mono_ir, ir_sr)) => {
                    log::info!(
                        "  SSIR analysis: {} reflections, mixing time={:.1} ms",
                        ssir_result.num_reflections(),
                        ssir_result.mixing_time_ms(),
                    );

                    // Measurement-driven Schroeder frequency.
                    //
                    // The IR is already in memory, so instead of
                    // using the config-supplied `schroeder_freq`
                    // guess we measure the bass-band RT60 via
                    // `compute_rt60_spectrum` and plug it into
                    // `2000 · √(RT60 / V)` with V from
                    // `dc_config.room_dimensions`. The override is
                    // gated by `decide_schroeder_override` which
                    // requires the result to land in a plausible
                    // band — anything outside is treated as a
                    // malformed IR / wrong dimensions and we fall
                    // back to the config value. See that helper
                    // for the exact decision logic and its tests.
                    let rt60_bass = measure_bass_rt60(mono_ir, ir_sr as f32);
                    if let Some(measured) = decide_schroeder_override(
                        rt60_bass,
                        dc_config,
                        dc_analysis_config.schroeder_freq,
                    ) {
                        dc_analysis_config.schroeder_freq = measured;
                    }

            let mut result = impulse_analysis::build_ssir_correction_weights(
                &normalized_curve_unsmoothed.freq,
                &normalized_curve_unsmoothed.spl,
                &ssir_result,
                        Some(mono_ir),
                ir_sr,
                &dc_analysis_config,
            );
            let decay_estimates = impulse_analysis::estimate_mode_decays(
                &result.room_modes,
                mono_ir,
                ir_sr,
            );
            for (mode, estimate) in result.room_modes.iter_mut().zip(decay_estimates) {
        let Some(estimate) = estimate else {
            continue;
        };
        let Some(severity_db) = impulse_analysis::measured_temporal_severity_db(
            mode.frequency,
            &estimate,
            false,
        ) else {
            continue;
        };
        mode.temporal_severity_db = severity_db;
                log::info!(
                    "  Mode {:.1} Hz: measured RT60 {:.3} s ({:.3}..{:.3} s, confidence {:.2}), severity {:.2} dB",
                    mode.frequency,
                    estimate.rt60_seconds,
                    estimate.rt60_lower_seconds,
                    estimate.rt60_upper_seconds,
                    estimate.confidence,
                    mode.temporal_severity_db,
                );
            }
            result
                }
                None => {
                    if resources
                        .and_then(|value| value.impulse_response.as_ref())
                        .is_some()
                    {
                        log::info!(
                            "  SSIR analysis failed, falling back to Schroeder-based decomposition"
                        );
                    }
                    impulse_analysis::analyze_decomposed_correction(
                        &normalized_curve_unsmoothed.freq,
                        &normalized_curve_unsmoothed.spl,
                        &dc_analysis_config,
                    )
                }
            };

            log::info!(
                "  Decomposed correction: {} room modes detected, boundary={:.0} Hz",
                result.room_modes.len(),
                result.schroeder_freq,
            );
            for mode in &result.room_modes {
                log::info!(
                    "    Mode: {:.1} Hz, Q={:.1}, prominence={:.1} dB",
                    mode.frequency,
                    mode.q,
                    mode.prominence_db,
                );
            }
            result
        });

    let decomposed_weights = decomposed_result
        .as_ref()
        .map(|r| r.correction_weights.clone());

    // Convert detected room modes into `(freq_hz, q, gain_db)` seed
    // problems for the smart initial-guess generator. A mode is always
    // a *peak* in the smoothed response (that's how `detect_room_modes`
    // finds it), so the seeded filter is always a cut — gain is the
    // negative of the mode's prominence in dB. The list is sorted by
    // `|gain|` descending so the most prominent modes take priority
    // when the optimizer has fewer filters than modes.
    let detected_problems: Vec<(f64, f64, f64)> = match &decomposed_result {
        Some(r) => {
            let mut v: Vec<(f64, f64, f64)> = r
                .room_modes
                .iter()
                .filter_map(|m| {
                    let fdw_depth = r
                        .fdw_direct_energy_ratio
                        .as_ref()
                        .and_then(|depth| depth.get(m.index))
                        .copied()
                        .unwrap_or(1.0)
                        .clamp(0.0, 1.0);
                    let gain_db = -m.prominence_db * fdw_depth;
                    if gain_db.abs() >= 0.5 {
                        Some((m.frequency, m.q, gain_db))
                    } else {
                        None
                    }
                })
                .collect();
            v.sort_by(|a, b| {
                b.2.abs()
                    .partial_cmp(&a.2.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            v
        }
        None => Vec::new(),
    };
    let temporal_masking_modes: Vec<autoeq_optim::loss::epa::score::TemporalMaskingMode> =
        decomposed_result
            .as_ref()
            .map(|r| {
                r.room_modes
                    .iter()
                    .filter(|m| m.temporal_severity_db > 0.0)
                    .map(|m| autoeq_optim::loss::epa::score::TemporalMaskingMode {
                        frequency: m.frequency,
                        q: m.q,
                        prominence_db: m.prominence_db,
                        temporal_severity_db: m.temporal_severity_db,
                    })
                    .collect()
            })
            .unwrap_or_default();

    // Detect narrow nulls on the unsmoothed deviation curve and build a
    // per-sample suppression mask for RoomEQ flat/asymmetric loss dip branches.
    // High-Q dips = acoustic cancellation nulls that cannot be filled by
    // EQ boost; the mask drives their contribution to the loss toward
    // zero so the optimizer does not waste filters boosting into them.
    // Low-Q dips are left at full weight and stay legitimate correction
    // targets. The mask is built for RoomEQ flat/asymmetric objectives;
    // other loss types retain the evidence but safely ignore it.
    let null_suppression_mask = if config.asymmetric_loss
        || config.loss_type == "flat"
        || config.loss_type == "epa"
    {
        let null_config = impulse_analysis::NullDetectionConfig::default();
        let nulls = impulse_analysis::detect_narrow_nulls(
            &normalized_curve_unsmoothed.freq,
            &normalized_curve_unsmoothed.spl,
            &null_config,
        );
        log::info!(
            "  Narrow-null detection: {} high-Q dip(s) suppressed for RoomEQ flat/asymmetric loss",
            nulls.len()
        );
        for n in &nulls {
            log::info!(
                "    Null: {:.1} Hz, Q={:.1}, depth={:.1} dB",
                n.frequency,
                n.q,
                n.depth_db,
            );
        }
        let mut mask = impulse_analysis::build_null_suppression_mask(
            &normalized_curve_unsmoothed.freq,
            &nulls,
        );
        if config.asymmetric_loss
            && let Some(phase) = normalized_curve_unsmoothed.phase.as_ref()
            && phase.len() == normalized_curve_unsmoothed.freq.len()
            && phase.iter().all(|v| v.is_finite())
        {
            let (p_min, p_max) = phase
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                });
            if (p_max - p_min) > 1.0 {
                let gd_mask = autoeq_optim::roomeq::phase_utils::excess_group_delay_boost_mask(
                    &normalized_curve_unsmoothed.freq,
                    &normalized_curve_unsmoothed.spl,
                    phase,
                );
                // Only softly attenuate bins that are genuinely below the curve's
                // median level (local dips >= 3 dB deep) and keep the floor at 0.55
                // outside narrow-null detections so noisy measured room phase does
                // not trigger the hard `< 0.5` boost-drop filter on broad tonal dips.
                let mut sorted_spl: Vec<f64> = normalized_curve_unsmoothed
                    .spl
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .collect();
                sorted_spl.sort_by(|a, b| a.total_cmp(b));
                let median_spl = sorted_spl.get(sorted_spl.len() / 2).copied().unwrap_or(0.0);
                for i in 0..mask.len() {
                    if normalized_curve_unsmoothed.spl[i] < median_spl - 3.0 {
                        // Keep excess-GD floor at 0.55 outside explicit narrow-null
                        // detections so noisy measured room phase does not trigger
                        // the hard `< 0.5` boost-drop filter in helpers.rs on broad dips.
                        let soft_gd = 0.55 + 0.45 * gd_mask[i].clamp(0.0, 1.0);
                        mask[i] *= soft_gd;
                    }
                }
            }
        }
        Some(mask)
    } else {
        None
    };

    // Apply psychoacoustic smoothing if enabled: preserve high-resolution
    // modal detail below 200 Hz (`smooth_psychoacoustic`) and blend smoothly
    // into 64-band asymmetric Glasberg-Moore roex ERB power-mean smoothing
    // (alpha = 1.5, null-immune) above 200 Hz.
    let mut normalized_curve = normalized_curve_unsmoothed;
    if config.psychoacoustic {
        let smoothing_config = crate::config_adapter::to_measurement_smoothing(
            config.psychoacoustic_smoothing_config(),
        );
        let modal_smoothed =
            autoeq_optim::read::smooth_psychoacoustic(&normalized_curve, &smoothing_config);
        let mut erb_smoothed = autoeq_core::erb_roex::smooth_erb_power_curve(
            &normalized_curve,
            autoeq_core::erb_roex::DEFAULT_ERB_POWER_ALPHA,
        );
        // Remove the positive DC offset of the alpha=1.5 power mean over the
        // 300–800 Hz crossover splice (falling back to the active correction band
        // for band-limited subwoofer curves) using log-frequency quadrature so the
        // ERB curve joins the modal baseline without a step.
        let splice_lo = 300.0_f64.max(effective_min_freq);
        let splice_hi = 800.0_f64.min(effective_max_freq);
        let (align_lo, align_hi) = if splice_hi > splice_lo * 1.05 {
            (splice_lo, splice_hi)
        } else {
            (effective_min_freq, effective_max_freq)
        };
        let mut diff_w_sum = 0.0_f64;
        let mut diff_val_sum = 0.0_f64;
        let nf = modal_smoothed.freq.len();
        for i in 0..nf {
            let f = modal_smoothed.freq[i];
            if f >= align_lo && f <= align_hi && f > 0.0 {
                let d = erb_smoothed.spl[i] - modal_smoothed.spl[i];
                if d.is_finite() {
                    let w = if nf <= 1 {
                        1.0
                    } else if i == 0 {
                        (modal_smoothed.freq[1].max(1e-9) / f).ln().max(1e-6)
                    } else if i + 1 == nf {
                        (f / modal_smoothed.freq[nf - 2].max(1e-9)).ln().max(1e-6)
                    } else {
                        (0.5 * (modal_smoothed.freq[i + 1].max(1e-9)
                            / modal_smoothed.freq[i - 1].max(1e-9))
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
        for i in 0..blended.freq.len() {
            let f = blended.freq[i];
            let alpha = if f <= 300.0 {
                0.0
            } else if f >= 800.0 {
                1.0
            } else {
                (f.ln() - 300.0_f64.ln()) / (800.0_f64.ln() - 300.0_f64.ln())
            };
            blended.spl[i] = (1.0 - alpha) * modal_smoothed.spl[i] + alpha * erb_smoothed.spl[i];
            if f.is_finite() && f > 0.0 {
                let modal_w =
                    1.0 / autoeq_core::curve_transforms::calculate_variable_n(f, &smoothing_config);
                let erb_w = autoeq_core::erb_roex::erb_width_octaves(f);
                blended_widths.push((f, (1.0 - alpha) * modal_w + alpha * erb_w));
            }
        }
        blended.resolution = Some(
            normalized_curve
                .retained_resolution()
                .with_smoothing(blended_widths)
                .unwrap_or_else(|| {
                    std::sync::Arc::new(
                        autoeq_core::resolution::MeasurementResolution::unsupported(),
                    )
                }),
        );
        normalized_curve = blended;
    }

    // Parse PEQ model
    let peq_model = config
        .peq_model
        .parse::<PeqModel>()
        .map_err(|e| format!("Invalid PEQ model '{}': {}", config.peq_model, e))?;

    // Create target curve
    let target_curve = resources::target_curve(&normalized_curve, resources);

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

    // Build OptimParams template (num_filters and maxeval will be overridden per pass)
    let mut args_template = build_optim_params(
        config,
        effective_min_freq,
        effective_max_freq,
        sample_rate,
        loss_type,
        peq_model,
    );

    // Keep log10 -> Hz round trips strictly inside retained source edges.
    // The comparison/normalization band remains the exact physical interval.
    for _ in 0..8 {
        args_template.min_freq = args_template.min_freq.next_up();
        args_template.max_freq = args_template.max_freq.next_down();
    }

    // Create deviation curve. When SSIR/FDW analysis produced a frequency-dependent
    // windowed direct-sound magnitude curve, smoothly crossfade from the modal
    // steady-state curve below f_S to the level-aligned FDW direct curve above f_S
    // so upper-band EQ tracks direct sound rather than room reflections (B5).
    let effective_spl = match decomposed_result.as_ref().and_then(|r| {
        r.fdw_magnitude_db
            .as_ref()
            .filter(|fdw| {
                fdw.len() == normalized_curve.spl.len() && fdw.iter().all(|v| v.is_finite())
            })
            .map(|fdw| (fdw, r.schroeder_freq))
    }) {
        Some((fdw_spl, schroeder_freq)) => blend_modal_and_fdw_spl(
            &normalized_curve.freq,
            &normalized_curve.spl,
            fdw_spl,
            schroeder_freq,
        ),
        None => normalized_curve.spl.clone(),
    };
    let raw_deviation = &target_curve.spl - &effective_spl;
    let deviation_curve = Curve {
        freq: normalized_curve.freq.clone(),
        spl: raw_deviation,
        phase: None,
        ..Default::default()
    };

    // Log deviation at key frequencies for diagnostics
    {
        let key_freqs = [30.0, 55.0, 80.0, 100.0, 150.0, 200.0, 300.0];
        let mut diag = String::from("  Deviation at key freqs:");
        for &kf in &key_freqs {
            if kf >= effective_min_freq
                && kf <= effective_max_freq
                && let Some(idx) = deviation_curve
                    .freq
                    .iter()
                    .position(|&f| f >= kf * 0.95 && f <= kf * 1.05)
            {
                diag.push_str(&format!(
                    " {:.0}Hz={:+.1}dB",
                    deviation_curve.freq[idx], deviation_curve.spl[idx]
                ));
            }
        }
        log::info!("{}", diag);
    }

    // Setup objective data. This can now fail at construction time if the
    // chosen loss type requires data that was not provided (e.g. speaker-score
    // loss without spinorama curves).
    let spin_data = spin_data.cloned();
    let (mut objective_data, _use_cea) = setup_objective_data(
        &args_template,
        &normalized_curve,
        &target_curve,
        &deviation_curve,
        &spin_data,
    )?;

    apply_q_rail_penalty(&mut objective_data, config);
    super::super::super::helpers::apply_resolution_guard(
        &mut objective_data,
        &normalized_curve,
        config,
    );

    // Propagate frequency-dependent boost/cut envelopes for per-filter gain clamping
    objective_data.max_boost_envelope =
        crate::excursion::effective_max_boost_envelope(&normalized_curve, config);
    objective_data.min_cut_envelope = config.min_cut_envelope.clone();
    // Propagate EPA config so compute_base_fitness uses user-provided
    // weights when loss_type == LossType::Epa.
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
    objective_data.temporal_masking_modes = temporal_masking_modes;
    // Hand the SSIR / decomposed-correction mode list over to the DE
    // optimizer's smart initial-guess generator so filters actually
    // land on detected room modes instead of on whatever
    // `create_smart_initial_guesses::find_peaks` decides to flag.
    objective_data.detected_problems = detected_problems;
    objective_data.mode_proximity_evidence = decomposed_result
        .as_ref()
        .map(|result| {
            result
                .room_modes
                .iter()
                .map(|mode| autoeq_optim::roomeq::ModeProximityEvidence {
                    frequency_hz: mode.frequency,
                    q: mode.q,
                    prominence_db: mode.prominence_db,
                    temporal_severity_db: (mode.temporal_severity_db > 0.0)
                        .then_some(mode.temporal_severity_db),
                })
                .collect()
        })
        .unwrap_or_default();
    // Hand decomposed correction weights as per-bin loss weights (never
    // scaling the dB target deviation) and pass the narrow-null suppression mask.
    let combined_weights = match (
        decomposed_weights,
        resources.and_then(|r| r.external_per_bin_weights.as_ref()),
    ) {
        (Some(mut dec), Some((ext_freq, ext_w))) => {
            let ext_curve = Curve {
                freq: ext_freq.clone(),
                spl: ext_w.clone(),
                ..Default::default()
            };
            let interp = autoeq_core::interpolate_log_space(&normalized_curve.freq, &ext_curve).spl;
            for (d, &e) in dec.iter_mut().zip(interp.iter()) {
                *d *= e.max(0.0);
            }
            Some(dec)
        }
        (Some(dec), None) => Some(dec),
        (None, Some((ext_freq, ext_w))) => {
            let ext_curve = Curve {
                freq: ext_freq.clone(),
                spl: ext_w.clone(),
                ..Default::default()
            };
            Some(
                autoeq_core::interpolate_log_space(&normalized_curve.freq, &ext_curve)
                    .spl
                    .mapv(|v| v.max(0.0)),
            )
        }
        (None, None) => None,
    };
    // Couple low external prior precision weights (e.g. Spinorama directivity
    // mismatch where rho_dir -> 0) into `null_suppression` so `NullBoostPenalty`
    // actively prevents spare filters from boosting directivity-mismatch dips.
    let null_suppression_mask = match (
        null_suppression_mask,
        resources.and_then(|r| r.external_per_bin_weights.as_ref()),
    ) {
        (mask_opt, Some((ext_freq, ext_w))) => {
            let ext_curve = Curve {
                freq: ext_freq.clone(),
                spl: ext_w.clone(),
                ..Default::default()
            };
            let interp = autoeq_core::interpolate_log_space(&normalized_curve.freq, &ext_curve).spl;
            let mut mask =
                mask_opt.unwrap_or_else(|| ndarray::Array1::ones(normalized_curve.freq.len()));
            for (m, &w) in mask.iter_mut().zip(interp.iter()) {
                let guard = (w.max(0.0) / 0.25).clamp(0.0, 1.0);
                *m *= guard;
            }
            Some(mask)
        }
        (mask_opt, None) => mask_opt,
    };
    objective_data.per_bin_weights = combined_weights.map(std::sync::Arc::new);
    objective_data.null_suppression = null_suppression_mask.map(std::sync::Arc::new);

    // A measured decomposition may refine consumers whose contract calls for
    // it. Smoothness keeps its already-resolved split/explicit boundary and
    // only falls back to the decomposition when neither supplied one.
    let schroeder_hz = decomposed_result.as_ref().map(|r| r.schroeder_freq);
    if let Some(cfg) = objective_data.smoothness_penalty.as_mut()
        && cfg.schroeder_hz.is_none()
        && let Some(schroeder_hz) = schroeder_hz
    {
        cfg.schroeder_hz = Some(schroeder_hz);
    }
    if let Some(schroeder_hz) = schroeder_hz
        && let Some(deadband) = objective_data.audibility_deadband.as_mut()
    {
        deadband.schroeder_hz = schroeder_hz;
    }
    // Reset lazy prepared cache after post-builder field assignments, and keep
    // `objective = None` for prepared-fast-path loss types (including Epa) so
    // `compute.rs` dispatches through zero-allocation `PreparedObjective` with
    // full `per_bin_weights`, `null_suppression`, and `null_boost`.
    objective_data.prepared = Default::default();
    objective_data.objective = (!matches!(
        objective_data.loss_type,
        LossType::SpeakerFlat
            | LossType::HeadphoneFlat
            | LossType::SpeakerFlatAsymmetric
            | LossType::Epa
    ))
    .then(|| objective_data.build_objective());

    let mut acceptance_target = target_curve;
    acceptance_target.spl += mean_spl;
    // The template carries the tilt-mapped layout (if any); decode, clamps,
    // and roundtrips below must use the mapped model, not the base parse.
    let mapped_model = args_template.peq_model;
    Ok(PreparedSingleChannelEq {
        input_normalization,
        acceptance_target,
        objective_data,
        args_template,
        peq_model: mapped_model,
        sample_rate,
    })
}

#[cfg(test)]
mod level_reference_tests {
    use super::*;

    use ndarray::Array1;

    #[test]
    fn normalization_receipt_records_actual_gain_and_unsmoothed_identities() {
        let curve = Curve {
            freq: vec![100.0, 200.0, 400.0].into(),
            spl: vec![80.0, 82.0, 84.0].into(),
            ..Default::default()
        };
        let config = OptimizerConfig {
            min_freq: 100.0,
            max_freq: 400.0,
            ..Default::default()
        };
        for (supplied, expected_gain, expected_policy) in [
            (
                None,
                -82.0,
                roomeq_model::NormalizationReferencePolicy::CorrectionBandArithmeticMean,
            ),
            (
                Some(77.0),
                -77.0,
                roomeq_model::NormalizationReferencePolicy::ProvidedSharedReference,
            ),
        ] {
            let prep = prepare_single_channel_eq_with_spin(
                &curve, &config, None, 48_000.0, None, supplied,
            )
            .unwrap();
            let evidence = &prep.input_normalization;
            assert_eq!(evidence.applied_gain_db, expected_gain);
            assert_eq!(evidence.reference_policy, expected_policy);
            assert_eq!(evidence.correction_band_hz, [100.0, 400.0]);
            let normalized = Curve {
                spl: &curve.spl + expected_gain,
                ..curve.clone()
            };
            let fingerprint = |curve: &Curve| {
                roomeq_model::decision_ledger::canonical_value_identity(
                    &serde_json::to_value(curve).unwrap(),
                )
                .fingerprint
            };
            assert_eq!(evidence.input_curve_identity, fingerprint(&curve));
            assert_eq!(evidence.normalized_curve_identity, fingerprint(&normalized));
            assert!(evidence.reference_target_identity.is_none());
        }
        for invalid in [f64::NAN, f64::INFINITY] {
            assert!(
                prepare_single_channel_eq_with_normalization(
                    &curve,
                    &config,
                    None,
                    48_000.0,
                    Some(invalid)
                )
                .is_err()
            );
        }
    }

    #[test]
    fn limited_band_preparation_does_not_normalize_away_bass_excess() {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 512);
        let target_spl = freq.mapv(|f| -8.0 * (f / 20.0).log10() / 3.0);
        let target = Curve {
            freq: freq.clone(),
            spl: target_spl.clone(),
            ..Curve::default()
        };
        let curve = Curve {
            spl: &target_spl + &freq.mapv(|f| 80.0 + if f < 190.0 { 10.0 } else { 0.0 }),
            freq,
            ..Curve::default()
        };
        let config = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 200.0,
            psychoacoustic: false,
            ..OptimizerConfig::default()
        };
        let resources = EqResources {
            target: Some(resources::PreparedEqTarget::Curve(Box::new(target))),
            ..EqResources::default()
        };
        let target = resources::target_curve(&curve, Some(&resources));
        let corrected = Curve {
            freq: curve.freq.clone(),
            spl: &target_spl + 80.0,
            ..Curve::default()
        };
        let (before, after) =
            crate::eq::group_upper_reference_scores(&curve, &corrected, &config, Some(&resources))
                .unwrap();
        assert!(before > 9.0, "baseline must include the bass level error");
        assert!(after < 1e-6, "an aligned response must not be rejected");
        let reference =
            crate::spectral_align::upper_band_target_reference(&curve, &target, config.max_freq);
        for reference in [reference, None] {
            let prepared = prepare_single_channel_eq_with_normalization(
                &curve,
                &config,
                Some(&resources),
                48_000.0,
                reference,
            )
            .unwrap();
            let data = &prepared.objective_data;
            if let Some(reference) = reference {
                assert_eq!(prepared.input_normalization.applied_gain_db, -reference);
            } else {
                assert!(
                    prepared
                        .input_normalization
                        .reference_target_identity
                        .is_some()
                );
            }
            assert_eq!(
                prepared.input_normalization.reference_policy,
                if reference.is_some() {
                    roomeq_model::NormalizationReferencePolicy::ProvidedSharedReference
                } else {
                    roomeq_model::NormalizationReferencePolicy::LimitedCorrectionTargetReference
                }
            );
            let bass: Vec<_> = data
                .freqs
                .iter()
                .zip(data.deviation.iter())
                .filter(|(f, _)| **f >= 30.0 && **f <= 150.0)
                .map(|(_, d)| *d)
                .collect();
            assert!(!bass.is_empty());
            let mean = bass.iter().sum::<f64>() / bass.len() as f64;
            assert!(
                (mean + 10.0).abs() < 0.1,
                "bass must demand -10 dB, got {mean}"
            );
        }
    }

    #[test]
    fn fdw_schroeder_blend_tracks_modal_below_and_fdw_above_transition() {
        let freqs = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 256);
        let schroeder = 300.0;
        // Modal curve has a +6 dB bass peak at 60 Hz and a +5 dB reflection peak at 3 kHz.
        let modal = freqs.mapv(|f| {
            let bass = 6.0 * (-(f / 60.0).log2().powi(2) / 0.08).exp();
            let refl = 5.0 * (-(f / 3000.0).log2().powi(2) / 0.08).exp();
            80.0 + bass + refl
        });
        // FDW direct curve is flat (no 3 kHz reflection) with a +10 dB arbitrary level offset
        // to verify level alignment around f_S introduces no step.
        let fdw = freqs.mapv(|_| 90.0);

        let blended = blend_modal_and_fdw_spl(&freqs, &modal, &fdw, schroeder);
        let at_60 = freqs
            .iter()
            .zip(blended.iter())
            .min_by(|a, b| (*a.0 - 60.0).abs().total_cmp(&(*b.0 - 60.0).abs()))
            .map(|(_, &v)| v)
            .unwrap();
        let at_3000 = freqs
            .iter()
            .zip(blended.iter())
            .min_by(|a, b| (*a.0 - 3000.0).abs().total_cmp(&(*b.0 - 3000.0).abs()))
            .map(|(_, &v)| v)
            .unwrap();
        assert!(
            (at_60 - 86.0).abs() < 0.25,
            "below f_S/2 must track modal SPL (~86 dB), got {at_60:.2}"
        );
        assert!(
            (at_3000 - 80.0).abs() < 0.25,
            "above 2*f_S must track level-aligned FDW direct SPL (~80 dB), got {at_3000:.2}"
        );
    }
}
