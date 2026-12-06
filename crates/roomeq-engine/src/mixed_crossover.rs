//! Path-free frequency-split FIR/IIR processing for one prepared channel.

use autoeq_core::{AutoeqError, Curve, Result, response};
use autoeq_optim::optim::OptimProgressCallback;
use log::info;
use math_audio_iir_fir::Biquad;
use num_complex::Complex64;
use roomeq_analysis::crossover_utils::split_curve_at_frequency;
use roomeq_model::{CurveData, MixedModeConfig, OptimizerConfig};

use crate::channel_result::subtract_target_tilt;
use crate::channel_result::{
    ChannelProcessingResult, ConvolutionSidecarReference, GeneratedConvolutionSidecar,
};
use crate::channel_target::TargetContext;
use crate::eq::{self, EqResources};
use crate::output;

/// Complete in-memory request for the legacy frequency-split Hybrid topology.
pub struct MixedCrossoverRequest<'a> {
    pub channel_name: &'a str,
    /// Original per-position measurements for native channel optimization.
    pub prepared: Option<&'a crate::PreparedChannelInput>,
    pub curve: &'a Curve,
    pub target: &'a TargetContext,
    pub preference_filters: &'a [Biquad],
    /// Excursion protection applied to the optimization curve and serialized before the crossover.
    pub excursion_filters: &'a [Biquad],
    pub mixed_config: &'a MixedModeConfig,
    pub optimizer: &'a OptimizerConfig,
    pub eq_resources: &'a EqResources,
    pub sample_rate: f64,
    pub min_freq: f64,
    pub max_freq: f64,
    pub mean_spl: f64,
    pub pre_score: f64,
    pub arrival_time_ms: Option<f64>,
    pub sidecar_reference: ConvolutionSidecarReference,
    pub callback: Option<OptimProgressCallback>,
}

/// Process the group-specific Hybrid crossover without filesystem access.
pub fn process_mixed_crossover(
    request: MixedCrossoverRequest<'_>,
) -> Result<ChannelProcessingResult> {
    let crossover_freq = request.mixed_config.crossover_freq;
    let fir_uses_low = request.mixed_config.fir_band.to_lowercase() == "low";
    info!(
        "  Mixed mode crossover at {} Hz (FIR on {} band, IIR on {} band)",
        crossover_freq,
        if fir_uses_low { "low" } else { "high" },
        if fir_uses_low { "high" } else { "low" }
    );

    let usable_curve = match request.prepared {
        Some(prepared) => prepared.usable_curve(request.curve)?,
        None => std::borrow::Cow::Borrowed(request.curve),
    };
    let optimization_curve = subtract_target_tilt(&usable_curve, request.target);
    let (low_curve, high_curve) = split_curve_at_frequency(&optimization_curve, crossover_freq);
    let (fir_curve, iir_curve) = if fir_uses_low {
        (&low_curve, &high_curve)
    } else {
        (&high_curve, &low_curve)
    };
    let fir_min_freq = fir_curve
        .freq
        .first()
        .copied()
        .unwrap_or(request.min_freq)
        .max(request.min_freq);
    let fir_max_freq = fir_curve
        .freq
        .last()
        .copied()
        .unwrap_or(crossover_freq)
        .min(request.max_freq);
    let iir_min_freq = iir_curve
        .freq
        .first()
        .copied()
        .unwrap_or(crossover_freq)
        .max(request.min_freq);
    let iir_max_freq = iir_curve
        .freq
        .last()
        .copied()
        .unwrap_or(request.max_freq)
        .min(request.max_freq);
    info!(
        "  FIR band: {:.1}-{:.1} Hz, IIR band: {:.1}-{:.1} Hz",
        fir_min_freq, fir_max_freq, iir_min_freq, iir_max_freq
    );

    let eq_result = if iir_min_freq <= iir_max_freq {
        let iir_config = OptimizerConfig {
            min_freq: iir_min_freq,
            max_freq: iir_max_freq,
            ..request.optimizer.clone()
        };
        if let Some(prepared) = request.prepared {
            crate::channel_optimizer::optimize_maybe_multi(
                request.channel_name,
                prepared,
                &optimization_curve,
                &iir_config,
                request.eq_resources,
                request.sample_rate,
                request.callback,
                request.target.target_tilt_curve.as_ref(),
            )?
        } else {
            (if let Some(callback) = request.callback {
                eq::optimize_channel_eq_with_callback_detailed(
                    iir_curve,
                    &iir_config,
                    Some(request.eq_resources),
                    request.sample_rate,
                    callback,
                )
            } else {
                eq::optimize_channel_eq_detailed(
                    iir_curve,
                    &iir_config,
                    Some(request.eq_resources),
                    request.sample_rate,
                )
            })
            .map_err(|error| AutoeqError::OptimizationFailed {
                message: format!(
                    "IIR optimization failed for {} band: {error}",
                    if fir_uses_low { "high" } else { "low" }
                ),
            })?
        }
    } else {
        info!(
            "  IIR stage skipped: {} band does not overlap configured optimization range {:.1}-{:.1} Hz",
            if fir_uses_low { "high" } else { "low" },
            request.min_freq,
            request.max_freq,
        );
        eq::EqOptimizationResult {
            filters: Vec::new(),
            loss: request.pre_score,
            optimizer_evidence: Vec::new(),
            audibility_veto: Vec::new(),
            veto_adjudication: None,
            search_checkpoints: Vec::new(),
        }
    };
    info!(
        "  IIR stage: {} filters for {} band",
        eq_result.filters.len(),
        if fir_uses_low { "high" } else { "low" }
    );

    if fir_min_freq > fir_max_freq {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "FIR {} band does not overlap configured optimization range {:.1}-{:.1} Hz",
                if fir_uses_low { "low" } else { "high" },
                request.min_freq,
                request.max_freq,
            ),
        });
    }
    let fir_config = OptimizerConfig {
        min_freq: fir_min_freq,
        max_freq: fir_max_freq,
        ..request.optimizer.clone()
    };
    // Splitting the realization must not recalibrate the target from only
    // the FIR band's samples. Freeze its level on the complete channel,
    // then interpolate that same absolute target onto the design band.
    let full_target = crate::fir::prepared_fir_target_curve(
        &optimization_curve,
        request.optimizer.active_correction_band(),
        request.eq_resources,
    );
    let fir_target = autoeq_core::interpolate_log_space(&fir_curve.freq, &full_target);
    let fir_settings =
        crate::fir::FirDesignSettings::from_optimizer_config(&fir_config).map_err(|error| {
            AutoeqError::OptimizationFailed {
                message: format!(
                    "FIR generation failed for {} band: {error}",
                    if fir_uses_low { "low" } else { "high" }
                ),
            }
        })?;
    let fir_coefficients = crate::fir::generate_fir_correction_prepared(
        fir_curve,
        &fir_settings,
        &fir_target,
        request.sample_rate,
    )
    .map_err(|error| AutoeqError::OptimizationFailed {
        message: format!(
            "FIR generation failed for {} band: {error}",
            if fir_uses_low { "low" } else { "high" }
        ),
    })?;
    let fir_bulk_delay_ms =
        fir_bulk_delay_ms(&fir_coefficients, request.sample_rate, crossover_freq);

    let eq_filters = eq_result.filters;
    let mut reported_filters = eq_filters.clone();
    reported_filters.extend_from_slice(request.preference_filters);
    let mut channel = output::build_mixed_mode_crossover_chain_with_post_merge_eq(
        request.channel_name,
        request.mixed_config,
        &eq_filters,
        request.preference_filters,
        request.sidecar_reference.filename(),
        fir_uses_low,
        fir_bulk_delay_ms,
        None,
    );
    // A frequency split changes realization, not the requested acoustic target.
    let target_shape = request.target.target_tilt_curve.as_ref().map_or_else(
        || crate::eq::resources::target_curve(request.curve, Some(request.eq_resources)),
        |tilt| autoeq_core::interpolate_log_space(&request.curve.freq, tilt),
    );
    channel.target_curve = Some(CurveData {
        freq: target_shape.freq.to_vec(),
        spl: (&target_shape.spl + request.mean_spl).to_vec(),
        phase: None,
        ..Default::default()
    });
    if !request.excursion_filters.is_empty() {
        channel.plugins.insert(
            0,
            output::create_labeled_eq_plugin(request.excursion_filters, "excursion_protection"),
        );
    }
    // Preserve the designer's delay for correction-strength blending on the
    // FIR branch. The opposite band retains its serialized alignment delay.
    if let Some(fir) = fir_config.fir.as_ref()
        && fir.pre_ringing.is_none()
    {
        let samples = match fir.phase.to_ascii_lowercase().as_str() {
            "linear" | "kirkeby" => Some(fir.taps / 2),
            "minimum" => Some(0),
            _ => None,
        };
        if let Some(samples) = samples {
            for plugin in &mut channel.plugins {
                if plugin.plugin_type == "convolution" {
                    plugin.parameters["correction_design_delay_ms"] =
                        serde_json::json!(samples as f64 * 1000.0 / request.sample_rate);
                }
            }
        }
    }
    let neutral_output_curve = apply_crossover_response(
        request.curve,
        &eq_filters,
        &[],
        &fir_coefficients,
        &request.mixed_config.crossover_type,
        crossover_freq,
        fir_uses_low,
        fir_bulk_delay_ms,
        request.sample_rate,
    );
    let final_curve = apply_crossover_response(
        request.curve,
        &eq_filters,
        request.preference_filters,
        &fir_coefficients,
        &request.mixed_config.crossover_type,
        crossover_freq,
        fir_uses_low,
        fir_bulk_delay_ms,
        request.sample_rate,
    );
    let neutral_final = subtract_target_tilt(&neutral_output_curve, request.target);
    let (norm_range, mean_final) =
        roomeq_analysis::response_metrics::detect_fullrange_passband_and_mean(&neutral_final);
    let normalized_final_spl = &neutral_final.spl - mean_final;
    // Score on usable support only: multi-segment gap bins are display
    // samples, not measurements. Prepared-aware mixed requests select the
    // union of declared segments; the unprepared path keeps legacy scoring.
    let post_score = match request.prepared {
        Some(prepared) => {
            let score_curve = Curve {
                freq: final_curve.freq.clone(),
                spl: normalized_final_spl.clone(),
                phase: final_curve.phase.clone(),
                ..Curve::default()
            };
            let usable = prepared.usable_curve(&score_curve)?;
            autoeq_optim::loss::flat_loss(
                &usable.freq,
                &usable.spl,
                request.min_freq,
                request.max_freq,
            )
        }
        None => autoeq_optim::loss::flat_loss(
            &final_curve.freq,
            &normalized_final_spl,
            request.min_freq,
            request.max_freq,
        ),
    };
    info!(
        "  Pre-score: {:.6}, Post-score: {:.6}",
        request.pre_score, post_score
    );

    let display_initial = output::extend_curve_to_full_range(request.curve);
    let display_final = apply_crossover_response(
        &display_initial,
        &eq_filters,
        request.preference_filters,
        &fir_coefficients,
        &request.mixed_config.crossover_type,
        crossover_freq,
        fir_uses_low,
        fir_bulk_delay_ms,
        request.sample_rate,
    );
    let mut initial_data: CurveData = (&display_initial).into();
    initial_data.norm_range = norm_range;
    let mut final_data: CurveData = (&display_final).into();
    final_data.norm_range = norm_range;
    channel.initial_curve = Some(initial_data.clone());
    channel.final_curve = Some(final_data.clone());
    channel.eq_response = Some(output::compute_eq_response(&initial_data, &final_data));

    let audibility_veto = eq_result.audibility_veto.clone();
    let veto_adjudication = eq_result
        .veto_adjudication
        .as_ref()
        .map(crate::eq::audibility_veto::VetoAdjudicationSummary::to_report);
    Ok(ChannelProcessingResult {
        channel,
        pre_score: request.pre_score,
        post_score,
        raw_pre_eq_curve: request.curve.clone(),
        raw_post_eq_curve: final_curve,
        filters: reported_filters,
        mean_spl: request.mean_spl,
        arrival_time_ms: request.arrival_time_ms,
        fir_coeffs: Some(fir_coefficients),
        convolution_sidecar: Some(GeneratedConvolutionSidecar {
            reference: request.sidecar_reference,
            required: true,
        }),
        optimizer_evidence: eq_result.optimizer_evidence,
        audibility_veto,
        veto_adjudication,
        // Multi-segment authorization runs once per channel in
        // `execute_prepared_channel`, after every processing mode assembles.
        segment_support: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_crossover_response(
    curve: &Curve,
    eq_filters: &[math_audio_iir_fir::Biquad],
    post_merge_filters: &[math_audio_iir_fir::Biquad],
    fir_coefficients: &[f64],
    crossover_type: &str,
    crossover_freq: f64,
    fir_uses_low: bool,
    fir_bulk_delay_ms: f64,
    sample_rate: f64,
) -> Curve {
    let iir_response = response::compute_peq_complex_response(eq_filters, &curve.freq, sample_rate);
    let post_merge_response =
        response::compute_peq_complex_response(post_merge_filters, &curve.freq, sample_rate);
    let fir_response =
        response::compute_fir_complex_response(fir_coefficients, &curve.freq, sample_rate);
    let lowpass = crate::topology::compute_crossover_complex_response(
        crossover_type,
        crossover_freq,
        sample_rate,
        true,
        &curve.freq,
    );
    let highpass = crate::topology::compute_crossover_complex_response(
        crossover_type,
        crossover_freq,
        sample_rate,
        false,
        &curve.freq,
    );
    let combined = lowpass
        .iter()
        .zip(highpass.iter())
        .zip(fir_response.iter().zip(iir_response.iter()))
        .zip(curve.freq.iter())
        .map(|(((lowpass, highpass), (fir, iir)), frequency)| {
            let iir_delay = Complex64::from_polar(
                1.0,
                -2.0 * std::f64::consts::PI * frequency * fir_bulk_delay_ms / 1000.0,
            );
            if fir_uses_low {
                lowpass * fir + highpass * iir * iir_delay
            } else {
                lowpass * iir * iir_delay + highpass * fir
            }
        })
        .collect::<Vec<_>>();
    let combined = combined
        .into_iter()
        .zip(post_merge_response)
        .map(|(mixed, post_merge)| mixed * post_merge)
        .collect::<Vec<_>>();
    response::apply_complex_response_with_min_db(
        curve,
        &combined,
        response::MIN_REALIZATION_RESPONSE_DB,
    )
}

fn fir_bulk_delay_ms(coefficients: &[f64], sample_rate: f64, frequency_hz: f64) -> f64 {
    if coefficients.is_empty()
        || !sample_rate.is_finite()
        || sample_rate <= 0.0
        || !frequency_hz.is_finite()
        || frequency_hz <= 0.0
        || frequency_hz >= sample_rate * 0.5
    {
        return 0.0;
    }

    let omega = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate;
    let delta = (omega * 1e-3).clamp(1e-6, 1e-3);
    let omega_low = (omega - delta).max(0.0);
    let omega_high = (omega + delta).min(std::f64::consts::PI);
    let response_at = |evaluation_omega: f64| {
        coefficients
            .iter()
            .enumerate()
            .map(|(index, coefficient)| {
                Complex64::from_polar(*coefficient, -evaluation_omega * index as f64)
            })
            .sum::<Complex64>()
    };
    let low = response_at(omega_low);
    let high = response_at(omega_high);
    let phase_delta = (high * low.conj()).arg();
    let delay_samples = -phase_delta / (omega_high - omega_low);
    if delay_samples.is_finite() && delay_samples >= 0.0 {
        return delay_samples * 1000.0 / sample_rate;
    }

    // Near a response null the phase derivative is ill-conditioned. The
    // energy centroid is a stable broadband fallback and remains exact for a
    // pure delayed impulse.
    let energy = coefficients
        .iter()
        .map(|coefficient| coefficient * coefficient)
        .sum::<f64>();
    if energy <= f64::EPSILON {
        return 0.0;
    }
    let centroid_samples = coefficients
        .iter()
        .enumerate()
        .map(|(index, coefficient)| index as f64 * coefficient * coefficient)
        .sum::<f64>()
        / energy;
    centroid_samples * 1000.0 / sample_rate
}

#[cfg(test)]
mod tests {
    use ndarray::Array1;
    use roomeq_model::{FirConfig, MixedModeConfig};

    use super::*;

    fn curve() -> Curve {
        let freq = Array1::logspace(10.0, f64::log10(100.0), f64::log10(1_600.0), 64);
        Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(freq.len(), 80.0),
            ..Curve::default()
        }
    }

    #[test]
    fn split_fir_preserves_the_full_channel_level_reference() {
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 128);
        let measurement = Curve {
            spl: freq.mapv(|f| if f < 300.0 { 80.0 } else { 90.0 }),
            phase: Some(Array1::zeros(freq.len())),
            freq,
            ..Default::default()
        };
        let level = measurement.spl.sum() / measurement.spl.len() as f64;
        let optimizer = OptimizerConfig {
            min_freq: 20.0,
            max_freq: 20_000.0,
            num_filters: 0,
            fir: Some(FirConfig {
                taps: 8192,
                phase: "linear".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let target = TargetContext {
            target_tilt_curve: None,
            min_freq: 20.0,
            max_freq: 20_000.0,
            mean_spl: level,
            pre_score: 1.0,
            cea2034_active: false,
        };
        let mixed = MixedModeConfig {
            crossover_freq: 300.0,
            fir_band: "high".into(),
            ..Default::default()
        };
        let result = process_mixed_crossover(MixedCrossoverRequest {
            channel_name: "L",
            prepared: None,
            curve: &measurement,
            target: &target,
            preference_filters: &[],
            excursion_filters: &[],
            mixed_config: &mixed,
            optimizer: &optimizer,
            eq_resources: &EqResources::default(),
            sample_rate: 48_000.0,
            min_freq: 20.0,
            max_freq: 20_000.0,
            mean_spl: level,
            pre_score: 1.0,
            arrival_time_ms: None,
            sidecar_reference: ConvolutionSidecarReference::new("level.wav").unwrap(),
            callback: None,
        })
        .unwrap();
        let response = response::compute_fir_complex_response(
            result.fir_coeffs.as_ref().unwrap(),
            &ndarray::array![2000.0],
            48_000.0,
        );
        let correction_db = 20.0 * response[0].norm().log10();
        assert!(
            (correction_db - (level - 90.0)).abs() < 0.05,
            "full-channel reference requires {:.3} dB, got {correction_db:.3}",
            level - 90.0
        );
    }

    #[test]
    fn mixed_crossover_returns_required_path_free_sidecar() {
        for phase in ["linear", "kirkeby"] {
            // Analytic zero-phase fixture for the requested excess-phase design;
            // missing phase falls back to magnitude-only in the prepared FIR
            // entry point, which would not exercise the excess-phase path.
            let mut curve = curve();
            curve.phase = Some(ndarray::Array1::zeros(curve.freq.len()));
            let mixed_config = MixedModeConfig {
                crossover_freq: 500.0,
                fir_band: "low".to_string(),
                ..MixedModeConfig::default()
            };
            let optimizer = OptimizerConfig {
                min_freq: 100.0,
                max_freq: 1_600.0,
                num_filters: 1,
                max_iter: 64,
                population: 4,
                seed: Some(2),
                refine: false,
                fir: Some(FirConfig {
                    taps: 64,
                    phase: phase.into(),
                    correct_excess_phase: true,
                    ..FirConfig::default()
                }),
                ..OptimizerConfig::default()
            };
            let target = TargetContext {
                target_tilt_curve: None,
                min_freq: 100.0,
                max_freq: 1_600.0,
                pre_score: 1.0,
                mean_spl: 80.0,
                cea2034_active: false,
            };
            let result = process_mixed_crossover(MixedCrossoverRequest {
                channel_name: "left",
                prepared: None,
                curve: &curve,
                target: &target,
                preference_filters: &[],
                excursion_filters: &[],
                mixed_config: &mixed_config,
                optimizer: &optimizer,
                eq_resources: &EqResources::default(),
                sample_rate: 48_000.0,
                min_freq: 100.0,
                max_freq: 1_600.0,
                mean_spl: 80.0,
                pre_score: 1.0,
                arrival_time_ms: Some(2.5),
                sidecar_reference: ConvolutionSidecarReference::new("left_band_fir_48000hz.wav")
                    .unwrap(),
                callback: None,
            })
            .unwrap();

            assert_eq!(result.arrival_time_ms, Some(2.5));
            assert_eq!(result.fir_coeffs.as_ref().unwrap().len(), 64);
            let generated = result.convolution_sidecar.unwrap();
            assert!(generated.required);
            assert_eq!(generated.reference.filename(), "left_band_fir_48000hz.wav");
            assert_eq!(result.channel.plugins[0].plugin_type, "band_split");
            assert!(result.channel.plugins.iter().any(|plugin| {
                plugin.plugin_type == "convolution"
                    && plugin.parameters["ir_file"] == "left_band_fir_48000hz.wav"
            }));
            let alignment = result
                .channel
                .plugins
                .iter()
                .find(|plugin| plugin.parameters["label"] == "hybrid_fir_latency_alignment")
                .expect("hybrid branch alignment delay");
            assert_eq!(alignment.plugin_type, "delay");
            assert_eq!(alignment.parameters["channels"], serde_json::json!([2, 3]));
            assert_eq!(
                alignment.parameters["delay_ms"].as_f64().unwrap(),
                fir_bulk_delay_ms(result.fir_coeffs.as_ref().unwrap(), 48_000.0, 500.0)
            );
            assert_eq!(
                result.channel.plugins.last().unwrap().plugin_type,
                "band_merge"
            );

            if matches!(phase, "linear" | "kirkeby" | "minimum") {
                let plugin = result
                    .channel
                    .plugins
                    .iter()
                    .find(|p| p.plugin_type == "convolution")
                    .unwrap();
                assert_eq!(
                    plugin.parameters["correction_design_delay_ms"],
                    serde_json::json!(if phase == "minimum" {
                        0.0
                    } else {
                        32.0 * 1000.0 / 48000.0
                    })
                );
            }
        }
    }

    #[test]
    fn mixed_crossover_skips_branch_outside_configured_optimizer_band() {
        let curve = curve();
        let mixed_config = MixedModeConfig {
            crossover_freq: 500.0,
            fir_band: "low".to_string(),
            ..MixedModeConfig::default()
        };
        let optimizer = OptimizerConfig {
            min_freq: 100.0,
            max_freq: 400.0,
            num_filters: 1,
            max_iter: 64,
            population: 4,
            seed: Some(2),
            refine: false,
            fir: Some(FirConfig {
                taps: 64,
                ..FirConfig::default()
            }),
            ..OptimizerConfig::default()
        };
        let target = TargetContext {
            target_tilt_curve: None,
            min_freq: 100.0,
            max_freq: 400.0,
            pre_score: 1.0,
            mean_spl: 80.0,
            cea2034_active: false,
        };

        let result = process_mixed_crossover(MixedCrossoverRequest {
            channel_name: "sub",
            prepared: None,
            curve: &curve,
            target: &target,
            preference_filters: &[],
            excursion_filters: &[],
            mixed_config: &mixed_config,
            optimizer: &optimizer,
            eq_resources: &EqResources::default(),
            sample_rate: 48_000.0,
            min_freq: 100.0,
            max_freq: 400.0,
            mean_spl: 80.0,
            pre_score: 1.0,
            arrival_time_ms: None,
            sidecar_reference: ConvolutionSidecarReference::new("sub_band_fir_48000hz.wav")
                .unwrap(),
            callback: None,
        })
        .unwrap();

        assert!(result.filters.is_empty());
        assert!(
            result
                .channel
                .plugins
                .iter()
                .all(|plugin| plugin.plugin_type != "eq")
        );
    }

    #[test]
    fn mixed_crossover_applies_preference_eq_after_full_band_merge() {
        let curve = curve();
        let preference = [Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Lowshelf,
            250.0,
            48_000.0,
            0.707,
            4.0,
        )];
        let neutral =
            apply_crossover_response(&curve, &[], &[], &[1.0], "LR24", 500.0, true, 0.0, 48_000.0);
        let voiced = apply_crossover_response(
            &curve,
            &[],
            &preference,
            &[1.0],
            "LR24",
            500.0,
            true,
            0.0,
            48_000.0,
        );
        let preference_response =
            response::compute_peq_complex_response(&preference, &curve.freq, 48_000.0);
        for ((voiced_level, neutral_level), expected) in voiced
            .spl
            .iter()
            .zip(neutral.spl.iter())
            .zip(preference_response.iter())
        {
            let expected_db = 20.0 * expected.norm().max(1e-12).log10();
            assert!((voiced_level - neutral_level - expected_db).abs() < 1e-9);
        }

        let chain = output::build_mixed_mode_crossover_chain_with_post_merge_eq(
            "left",
            &MixedModeConfig {
                crossover_freq: 500.0,
                ..MixedModeConfig::default()
            },
            &[],
            &preference,
            "left_fir.wav",
            true,
            0.0,
            None,
        );
        let merge_index = chain
            .plugins
            .iter()
            .position(|plugin| plugin.plugin_type == "band_merge")
            .expect("band merge");
        let preference_index = chain
            .plugins
            .iter()
            .rposition(|plugin| plugin.plugin_type == "eq")
            .expect("preference EQ");
        assert!(preference_index > merge_index);
    }

    #[test]
    fn fir_bulk_delay_tracks_group_delay_at_crossover() {
        assert!((fir_bulk_delay_ms(&[0.0, 0.0, 1.0], 1_000.0, 100.0) - 2.0).abs() < 1e-9);
        assert_eq!(fir_bulk_delay_ms(&[], 48_000.0, 500.0), 0.0);
        assert_eq!(fir_bulk_delay_ms(&[1.0], 0.0, 500.0), 0.0);
    }

    #[test]
    fn mixed_crossover_model_preserves_deep_realized_attenuation() {
        let curve = curve();
        let corrected = apply_crossover_response(
            &curve,
            &[],
            &[],
            &[0.001],
            "LR24",
            1_000.0,
            true,
            0.0,
            48_000.0,
        );
        let correction_db = corrected.spl[0] - curve.spl[0];
        assert!(
            correction_db < -45.0,
            "mixed response was clipped to a display floor: {correction_db:.3} dB"
        );
    }

    #[test]
    fn mixed_crossover_models_configured_slope() {
        let curve = curve();
        let lr24 =
            apply_crossover_response(&curve, &[], &[], &[0.5], "LR24", 500.0, true, 0.0, 48_000.0);
        let lr48 =
            apply_crossover_response(&curve, &[], &[], &[0.5], "LR48", 500.0, true, 0.0, 48_000.0);
        let difference = lr24
            .spl
            .iter()
            .zip(lr48.spl.iter())
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max);
        assert!(
            difference > 0.1,
            "configured crossover slope was ignored by modeled output"
        );
    }
}
