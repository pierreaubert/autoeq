//! Pure CEA-2034 speaker pre-correction for the three-pass RoomEQ pipeline.

use std::collections::HashMap;

use autoeq_core::{
    AutoeqError, Curve, Result, SpinoramaBundle, interpolate_log_space, mean_over_log_frequency,
    normalize_and_interpolate_response, response,
};
use autoeq_measurements::{
    bayesian_room_residual, compute_directivity_coherence, post_eq_pir_target,
};
use log::{debug, info};
use math_audio_iir_fir::{Biquad, BiquadFilterType, DEFAULT_Q_HIGH_LOW_PASS};
use ndarray::Array1;
use roomeq_model::{
    Cea2034CorrectionConfig, Cea2034CorrectionMode, OptimizerConfig, SpinoramaPriorMetadata,
    UserPreference,
};

/// Speed of sound in m/s at approximately 20 °C.
const SPEED_OF_SOUND: f64 = 343.0;

pub struct SpeakerCorrectionResult {
    pub filters: Vec<Biquad>,
    pub corrected_curve: Curve,
    pub optimizer_evidence: Vec<autoeq_optim::optim::OptimizerRunEvidence>,
    /// Post-Pass-1 intrinsic in-room steady-state target $T_{\text{room}}(f) = \text{PIR}(f) + C_1(f)$.
    pub post_eq_pir_target: Curve,
    /// Estimated slope (dB/octave) of [`Self::post_eq_pir_target`] above Schroeder.
    pub pir_slope_db_oct: f64,
    /// Directional coherence $\rho_{\text{dir}}(f) \in [0, 1]$ interpolated onto `room_curve.freq`.
    pub directivity_coherence: Array1<f64>,
    /// Bayesian Pass-2 per-bin room EQ precision weights on `room_curve.freq`.
    pub bayesian_room_weights: Array1<f64>,
}

/// Build [`SpinoramaPriorMetadata`] for `dsp.json` persistence (§5.2).
#[must_use]
pub fn build_spinorama_prior_metadata(
    speaker_name: &str,
    version: Option<&str>,
    result: &SpeakerCorrectionResult,
) -> SpinoramaPriorMetadata {
    let trimmed = speaker_name.trim();
    let brand = trimmed
        .split_whitespace()
        .next()
        .filter(|first| *first != trimmed && !first.is_empty())
        .map(ToOwned::to_owned);
    let mean_coh = if result.directivity_coherence.is_empty() {
        None
    } else {
        Some(
            result.directivity_coherence.iter().copied().sum::<f64>()
                / result.directivity_coherence.len() as f64,
        )
    };
    SpinoramaPriorMetadata {
        speaker_name: trimmed.to_owned(),
        brand,
        version: version.filter(|v| !v.is_empty()).map(ToOwned::to_owned),
        pir_slope_db_oct: result.pir_slope_db_oct,
        pass1_filter_count: result.filters.len(),
        mean_directivity_coherence: mean_coh,
    }
}

/// Build a zero-referenced Pass-2 target tilt curve anchored to flat (`0 dB`)
/// below `schroeder_freq` and smoothly following `post_eq_pir` above `schroeder_freq`.
#[must_use]
pub fn build_pass2_pir_tilt_curve(
    grid: &Array1<f64>,
    post_eq_pir: &Curve,
    schroeder_freq: f64,
) -> Curve {
    let pir_interp = interpolate_log_space(grid, post_eq_pir);
    let fs = schroeder_freq.max(60.0);
    let anchor = mean_over_log_frequency(grid, &pir_interp.spl, fs * 0.85, fs * 1.25)
        .or_else(|| mean_over_log_frequency(grid, &pir_interp.spl, 200.0, 1_000.0))
        .unwrap_or(0.0);
    let mut spl = Array1::zeros(grid.len());
    for (i, &f) in grid.iter().enumerate() {
        let pir_rel = pir_interp.spl[i] - anchor;
        if f <= fs * 0.75 {
            spl[i] = 0.0;
        } else if f < fs * 1.25 {
            let alpha = ((f - fs * 0.75) / (fs * 0.50)).clamp(0.0, 1.0);
            spl[i] = alpha * pir_rel;
        } else {
            spl[i] = pir_rel;
        }
    }
    Curve {
        freq: grid.clone(),
        spl,
        ..Default::default()
    }
}

pub fn compute_speaker_correction(
    cea2034_data: &SpinoramaBundle,
    config: &Cea2034CorrectionConfig,
    room_curve: &Curve,
    schroeder_freq: f64,
    arrival_time_ms: Option<f64>,
    sample_rate: f64,
) -> Result<(Vec<Biquad>, Curve)> {
    compute_speaker_correction_detailed(
        cea2034_data,
        config,
        room_curve,
        schroeder_freq,
        arrival_time_ms,
        sample_rate,
    )
    .map(|result| (result.filters, result.corrected_curve))
}

pub fn compute_speaker_correction_detailed(
    cea2034_data: &SpinoramaBundle,
    config: &Cea2034CorrectionConfig,
    room_curve: &Curve,
    schroeder_freq: f64,
    arrival_time_ms: Option<f64>,
    sample_rate: f64,
) -> Result<SpeakerCorrectionResult> {
    match resolve_correction_mode(config, arrival_time_ms) {
        Cea2034CorrectionMode::Flat => compute_flat_lw_correction(
            cea2034_data,
            config,
            room_curve,
            schroeder_freq,
            sample_rate,
        ),
        Cea2034CorrectionMode::Score => compute_score_correction(
            cea2034_data,
            config,
            room_curve,
            schroeder_freq,
            sample_rate,
        ),
        Cea2034CorrectionMode::Auto => unreachable!("Auto mode should have been resolved"),
    }
}

fn compute_flat_lw_correction(
    cea2034_data: &SpinoramaBundle,
    config: &Cea2034CorrectionConfig,
    room_curve: &Curve,
    schroeder_freq: f64,
    sample_rate: f64,
) -> Result<SpeakerCorrectionResult> {
    if room_curve.freq.is_empty() {
        return Err(AutoeqError::InvalidMeasurement {
            message: "Room curve has no frequency data for CEA2034 correction".to_string(),
        });
    }

    let coh_native = compute_directivity_coherence(cea2034_data);
    let coh_curve = Curve {
        freq: cea2034_data.on_axis.freq.clone(),
        spl: coh_native,
        ..Default::default()
    };
    let directivity_coherence = interpolate_log_space(&room_curve.freq, &coh_curve)
        .spl
        .mapv(|v| v.clamp(0.0, 1.0));
    let pass1_weights = directivity_coherence.mapv(|rho| (rho * rho * rho).max(1e-4));

    // Anchor Listening Window 0 dB reference using a log-frequency-weighted
    // median over coherent bins (`rho_dir >= 0.5`) above Schroeder so neither
    // the 4-Hz dense bass portion of RoomEQ's hybrid grid nor localized
    // directivity dips shift the transducer baseline.
    let mut listening_window =
        interpolate_log_space(&room_curve.freq, &cea2034_data.listening_window);
    let ref_level = {
        let mut weighted_samples: Vec<(f64, f64)> = Vec::new();
        for i in 0..listening_window.freq.len() {
            let f = listening_window.freq[i];
            let s = listening_window.spl[i];
            let rho = directivity_coherence[i];
            if f >= schroeder_freq.max(100.0) && f <= 16_000.0 && s.is_finite() && rho >= 0.5 {
                let f_lo = if i > 0 {
                    (listening_window.freq[i - 1] * f).sqrt()
                } else {
                    f
                };
                let f_hi = if i + 1 < listening_window.freq.len() {
                    (f * listening_window.freq[i + 1]).sqrt()
                } else {
                    f
                };
                let d_log_f = (f_hi / f_lo.max(1e-9)).ln().max(1e-6) * rho;
                weighted_samples.push((s, d_log_f));
            }
        }
        if weighted_samples.is_empty() {
            let fallback = normalize_and_interpolate_response(
                &room_curve.freq,
                &cea2034_data.listening_window,
            );
            listening_window.spl[0] - fallback.spl[0]
        } else {
            weighted_samples.sort_by(|a, b| a.0.total_cmp(&b.0));
            let half: f64 = 0.5 * weighted_samples.iter().map(|(_, w)| *w).sum::<f64>();
            let mut acc = 0.0;
            let mut med = weighted_samples[weighted_samples.len() / 2].0;
            for (val, w) in &weighted_samples {
                acc += *w;
                if acc >= half {
                    med = *val;
                    break;
                }
            }
            med
        }
    };
    listening_window.spl -= ref_level;

    let pass1_resources = crate::eq::EqResources {
        external_per_bin_weights: Some((room_curve.freq.clone(), pass1_weights)),
        ..Default::default()
    };
    info!(
        "  Flat LW correction: {} filters, {:.0}-{:.0} Hz, max_db={:.1}, min_db={:.1}",
        config.num_filters,
        schroeder_freq,
        room_curve.freq[room_curve.freq.len() - 1],
        config.max_db,
        config.min_db
    );

    let optimizer_config = OptimizerConfig {
        num_filters: config.num_filters,
        min_freq: schroeder_freq,
        max_freq: 20_000.0,
        min_q: 0.5,
        max_q: config.max_q,
        min_db: config.min_db,
        max_db: config.max_db,
        loss_type: "flat".to_string(),
        asymmetric_loss: false,
        psychoacoustic: false,
        smooth_n: 12,
        audibility_deadband: Some(roomeq_model::AudibilityDeadbandConfig {
            enabled: false,
            ..Default::default()
        }),
        smoothness_penalty: None,
        min_filter_improvement: 0.0,
        elimination_threshold: 0.0,
        refine: true,
        ..OptimizerConfig::default()
    };
    let result = crate::eq::optimize_channel_eq_detailed_with_normalization_mean(
        &listening_window,
        &optimizer_config,
        Some(&pass1_resources),
        sample_rate,
        0.0,
    )
    .map_err(|error| AutoeqError::OptimizationFailed {
        message: format!("CEA2034 flat LW correction failed: {error}"),
    })?;

    info!(
        "  CEA2034 flat LW correction: {} filters, final loss={:.4}",
        result.filters.len(),
        result.loss
    );
    for filter in &result.filters {
        debug!(
            "    {:.0} Hz, Q={:.2}, {:.1} dB",
            filter.freq, filter.q, filter.db_gain
        );
    }

    let corrected_curve = simulate_correction(&result.filters, room_curve, sample_rate);
    let post_eq_pir = post_eq_pir_target(cea2034_data, &result.filters);
    let pir_slope_db_oct = crate::analysis::slope::estimate_slope_db_per_octave(
        &post_eq_pir,
        crate::analysis::slope::DEFAULT_SLOPE_MIN_FREQ,
        crate::analysis::slope::DEFAULT_SLOPE_MAX_FREQ,
    )
    .unwrap_or(-0.8);
    let (_residual, bayesian_room_weights) =
        bayesian_room_residual(&corrected_curve, &post_eq_pir, cea2034_data, schroeder_freq);

    Ok(SpeakerCorrectionResult {
        corrected_curve,
        filters: result.filters,
        optimizer_evidence: result.optimizer_evidence,
        post_eq_pir_target: post_eq_pir,
        pir_slope_db_oct,
        directivity_coherence,
        bayesian_room_weights,
    })
}

fn compute_score_correction(
    cea2034_data: &SpinoramaBundle,
    config: &Cea2034CorrectionConfig,
    room_curve: &Curve,
    schroeder_freq: f64,
    sample_rate: f64,
) -> Result<SpeakerCorrectionResult> {
    room_curve.validate("CEA2034 score room curve")?;
    for (name, curve) in [
        ("On Axis", &cea2034_data.on_axis),
        ("Listening Window", &cea2034_data.listening_window),
        ("Sound Power", &cea2034_data.sound_power),
        (
            "Estimated In-Room Response",
            &cea2034_data.estimated_in_room,
        ),
    ] {
        curve.validate(&format!("CEA2034 {name}"))?;
    }

    let grid = &room_curve.freq;
    let mut spin_data: HashMap<String, Curve> = [
        ("On Axis", &cea2034_data.on_axis),
        ("Listening Window", &cea2034_data.listening_window),
        ("Sound Power", &cea2034_data.sound_power),
        (
            "Estimated In-Room Response",
            &cea2034_data.estimated_in_room,
        ),
    ]
    .into_iter()
    .map(|(name, curve)| (name.to_string(), interpolate_log_space(grid, curve)))
    .collect();
    // Normalize all Spinorama curves by a single shared Listening Window
    // 1-2 kHz reference offset so relative directivity differences are
    // preserved without an 85 dB scale mismatch in score/auto mode.
    let lw_ref_offset = spin_data
        .get("Listening Window")
        .map(|lw| {
            let mut sum = 0.0_f64;
            let mut count = 0usize;
            for (&f, &s) in lw.freq.iter().zip(lw.spl.iter()) {
                if (1000.0..=2000.0).contains(&f) && s.is_finite() {
                    sum += s;
                    count += 1;
                }
            }
            if count > 0 { sum / count as f64 } else { 0.0 }
        })
        .unwrap_or(0.0);
    if lw_ref_offset.is_finite() && lw_ref_offset != 0.0 {
        for curve in spin_data.values_mut() {
            curve.spl -= lw_ref_offset;
        }
    }
    let listening_window =
        spin_data
            .get("Listening Window")
            .ok_or_else(|| AutoeqError::MissingCea2034Curve {
                curve_name: "Listening Window".to_string(),
            })?;
    let optimizer_config = OptimizerConfig {
        num_filters: config.num_filters,
        min_freq: schroeder_freq,
        max_freq: 20_000.0,
        min_q: 0.5,
        max_q: config.max_q,
        min_db: config.min_db,
        max_db: config.max_db,
        loss_type: "score".to_string(),
        asymmetric_loss: false,
        psychoacoustic: false,
        refine: true,
        ..OptimizerConfig::default()
    };
    let result = crate::eq::optimize_channel_eq_with_spin_detailed(
        listening_window,
        &spin_data,
        &optimizer_config,
        None,
        sample_rate,
    )
    .map_err(|error| AutoeqError::OptimizationFailed {
        message: format!("CEA2034 score correction failed: {error}"),
    })?;

    info!(
        "  CEA2034 score correction: {} filters, final loss={:.4}",
        result.filters.len(),
        result.loss
    );
    for filter in &result.filters {
        debug!(
            "    {:.0} Hz, Q={:.2}, {:+.1} dB",
            filter.freq, filter.q, filter.db_gain
        );
    }

    let corrected_curve = simulate_correction(&result.filters, room_curve, sample_rate);
    let coh_native = compute_directivity_coherence(cea2034_data);
    let coh_curve = Curve {
        freq: cea2034_data.on_axis.freq.clone(),
        spl: coh_native,
        ..Default::default()
    };
    let directivity_coherence = interpolate_log_space(&room_curve.freq, &coh_curve)
        .spl
        .mapv(|v| v.clamp(0.0, 1.0));
    let post_eq_pir = post_eq_pir_target(cea2034_data, &result.filters);
    let pir_slope_db_oct = crate::analysis::slope::estimate_slope_db_per_octave(
        &post_eq_pir,
        crate::analysis::slope::DEFAULT_SLOPE_MIN_FREQ,
        crate::analysis::slope::DEFAULT_SLOPE_MAX_FREQ,
    )
    .unwrap_or(-0.8);
    let (_residual, bayesian_room_weights) =
        bayesian_room_residual(&corrected_curve, &post_eq_pir, cea2034_data, schroeder_freq);

    Ok(SpeakerCorrectionResult {
        corrected_curve,
        filters: result.filters,
        optimizer_evidence: result.optimizer_evidence,
        post_eq_pir_target: post_eq_pir,
        pir_slope_db_oct,
        directivity_coherence,
        bayesian_room_weights,
    })
}

pub fn resolve_correction_mode(
    config: &Cea2034CorrectionConfig,
    arrival_time_ms: Option<f64>,
) -> Cea2034CorrectionMode {
    match config.correction_mode {
        Cea2034CorrectionMode::Flat => Cea2034CorrectionMode::Flat,
        Cea2034CorrectionMode::Score => Cea2034CorrectionMode::Score,
        Cea2034CorrectionMode::Auto => {
            let distance_m = config.listening_distance_m.or_else(|| {
                arrival_time_ms.map(|arrival_ms| {
                    let latency_ms = config.system_latency_ms.unwrap_or(0.0);
                    (arrival_ms - latency_ms).max(0.0) * 0.001 * SPEED_OF_SOUND
                })
            });
            let Some(distance_m) = distance_m else {
                info!("  Auto mode: no distance info available, defaulting to Flat LW correction");
                return Cea2034CorrectionMode::Flat;
            };
            if !distance_m.is_finite() || !config.nearfield_threshold_m.is_finite() {
                info!("  Auto mode: invalid distance metadata, defaulting to Flat LW correction");
                return Cea2034CorrectionMode::Flat;
            }
            if distance_m >= config.nearfield_threshold_m {
                info!(
                    "  Auto mode: distance={:.2}m >= threshold={:.1}m -> CEA2034 score correction",
                    distance_m, config.nearfield_threshold_m
                );
                Cea2034CorrectionMode::Score
            } else {
                info!(
                    "  Auto mode: distance={:.2}m < threshold={:.1}m -> Flat LW correction",
                    distance_m, config.nearfield_threshold_m
                );
                Cea2034CorrectionMode::Flat
            }
        }
    }
}

pub fn simulate_correction(filters: &[Biquad], curve: &Curve, sample_rate: f64) -> Curve {
    if filters.is_empty() {
        return curve.clone();
    }
    let filter_response = response::compute_peq_complex_response(filters, &curve.freq, sample_rate);
    response::apply_complex_response(curve, &filter_response)
}

pub fn generate_preference_filters(preference: &UserPreference, sample_rate: f64) -> Vec<Biquad> {
    let mut filters = Vec::new();
    if preference.bass_shelf_db.abs() > 0.1 {
        filters.push(Biquad::new(
            BiquadFilterType::Lowshelf,
            preference.bass_shelf_freq,
            sample_rate,
            DEFAULT_Q_HIGH_LOW_PASS,
            preference.bass_shelf_db,
        ));
        info!(
            "  Pass 3 preference: bass shelf {:+.1} dB at {:.0} Hz",
            preference.bass_shelf_db, preference.bass_shelf_freq
        );
    }
    if preference.treble_shelf_db.abs() > 0.1 {
        filters.push(Biquad::new(
            BiquadFilterType::Highshelf,
            preference.treble_shelf_freq,
            sample_rate,
            DEFAULT_Q_HIGH_LOW_PASS,
            preference.treble_shelf_db,
        ));
        info!(
            "  Pass 3 preference: treble shelf {:+.1} dB at {:.0} Hz",
            preference.treble_shelf_db, preference.treble_shelf_freq
        );
    }
    filters
}

#[cfg(test)]
mod tests {
    use ndarray::Array1;

    use super::*;

    fn flat_curve(points: usize) -> Curve {
        Curve {
            freq: Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), points),
            spl: Array1::from_elem(points, 85.0),
            ..Curve::default()
        }
    }

    fn spinorama(points: usize) -> SpinoramaBundle {
        SpinoramaBundle {
            on_axis: flat_curve(points),
            listening_window: flat_curve(points),
            early_reflections: flat_curve(points),
            sound_power: flat_curve(points),
            estimated_in_room: flat_curve(points),
            er_di: flat_curve(points),
            sp_di: flat_curve(points),
            curves: HashMap::new(),
        }
    }

    #[test]
    fn preference_filters_cover_both_shelves_and_thresholds() {
        let filters = generate_preference_filters(
            &UserPreference {
                bass_shelf_db: 3.0,
                bass_shelf_freq: 200.0,
                treble_shelf_db: -1.5,
                treble_shelf_freq: 8_000.0,
            },
            48_000.0,
        );
        assert_eq!(filters.len(), 2);
        assert_eq!(filters[0].filter_type, BiquadFilterType::Lowshelf);
        assert_eq!(filters[1].filter_type, BiquadFilterType::Highshelf);

        let filters = generate_preference_filters(
            &UserPreference {
                bass_shelf_db: 5.0,
                bass_shelf_freq: 150.0,
                treble_shelf_db: 0.05,
                treble_shelf_freq: 8_000.0,
            },
            48_000.0,
        );
        assert_eq!(filters.len(), 1);
        assert!(generate_preference_filters(&UserPreference::default(), 48_000.0).is_empty());
    }

    #[test]
    fn correction_mode_resolves_manual_distance_and_arrival_paths() {
        for mode in [Cea2034CorrectionMode::Flat, Cea2034CorrectionMode::Score] {
            assert_eq!(
                resolve_correction_mode(
                    &Cea2034CorrectionConfig {
                        correction_mode: mode.clone(),
                        ..Cea2034CorrectionConfig::default()
                    },
                    None,
                ),
                mode
            );
        }
        let near = Cea2034CorrectionConfig {
            correction_mode: Cea2034CorrectionMode::Auto,
            nearfield_threshold_m: 2.0,
            listening_distance_m: Some(1.5),
            ..Cea2034CorrectionConfig::default()
        };
        assert_eq!(
            resolve_correction_mode(&near, None),
            Cea2034CorrectionMode::Flat
        );
        let far = Cea2034CorrectionConfig {
            listening_distance_m: Some(3.0),
            ..near.clone()
        };
        assert_eq!(
            resolve_correction_mode(&far, None),
            Cea2034CorrectionMode::Score
        );
        let arrival = Cea2034CorrectionConfig {
            listening_distance_m: None,
            system_latency_ms: Some(2.0),
            ..near
        };
        assert_eq!(
            resolve_correction_mode(&arrival, Some(8.83)),
            Cea2034CorrectionMode::Score
        );
        assert_eq!(
            resolve_correction_mode(&arrival, Some(5.0)),
            Cea2034CorrectionMode::Flat
        );
        assert_eq!(
            resolve_correction_mode(&arrival, None),
            Cea2034CorrectionMode::Flat
        );
    }

    #[test]
    fn score_correction_uses_spinorama_objective() {
        let room_curve = flat_curve(32);
        let config = Cea2034CorrectionConfig {
            enabled: true,
            correction_mode: Cea2034CorrectionMode::Score,
            num_filters: 1,
            ..Cea2034CorrectionConfig::default()
        };
        let (filters, corrected) =
            compute_speaker_correction(&spinorama(32), &config, &room_curve, 300.0, None, 48_000.0)
                .unwrap();
        assert!(filters.len() <= config.num_filters);
        assert_eq!(corrected.freq, room_curve.freq);
        assert!(corrected.spl.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn empty_room_curve_is_rejected_and_empty_filter_simulation_is_identity() {
        let empty = Curve {
            freq: Array1::zeros(0),
            spl: Array1::zeros(0),
            ..Curve::default()
        };
        assert!(
            compute_speaker_correction(
                &spinorama(32),
                &Cea2034CorrectionConfig {
                    enabled: true,
                    correction_mode: Cea2034CorrectionMode::Flat,
                    ..Cea2034CorrectionConfig::default()
                },
                &empty,
                300.0,
                None,
                48_000.0,
            )
            .is_err()
        );

        let curve = flat_curve(32);
        assert_eq!(simulate_correction(&[], &curve, 48_000.0).spl, curve.spl);
    }

    #[test]
    fn bayesian_spinorama_split_fixes_transducer_error_without_boosting_directivity_mismatch() {
        let sr = 48_000.0;
        let n = 160;
        let freq = Array1::logspace(10.0, 25.0_f64.log10(), 16_000.0_f64.log10(), n);

        let transducer_peak =
            Biquad::new(BiquadFilterType::Peak, 850.0, sr, 2.2, 3.5).np_log_result(&freq);
        let dir_dip_front =
            Biquad::new(BiquadFilterType::Peak, 2_400.0, sr, 2.5, -3.5).np_log_result(&freq);
        let dir_flare_sp =
            Biquad::new(BiquadFilterType::Peak, 2_400.0, sr, 2.5, 4.0).np_log_result(&freq);
        let room_mode_80 =
            Biquad::new(BiquadFilterType::Peak, 80.0, sr, 4.0, 5.0).np_log_result(&freq);

        let smooth_di = freq.mapv(|f| -1.0 * (f / 250.0).max(1.0).log2());
        let mk = |spl: Array1<f64>| Curve {
            freq: freq.clone(),
            spl,
            ..Default::default()
        };

        let on = mk(Array1::from_elem(n, 85.0) + &transducer_peak + &dir_dip_front);
        let lw = mk(Array1::from_elem(n, 85.0) + &transducer_peak + &dir_dip_front);
        let er = mk(Array1::from_elem(n, 83.5)
            + &(&smooth_di * 0.5)
            + &transducer_peak
            + &(&dir_flare_sp * 0.25));
        let sp = mk(Array1::from_elem(n, 82.0) + &smooth_di + &transducer_peak + &dir_flare_sp);

        let spin = autoeq_measurements::SpinoramaBundleBuilder::new()
            .on_axis(on)
            .listening_window(lw)
            .early_reflections(er)
            .sound_power(sp)
            .build()
            .unwrap();

        let in_room = mk(&spin.estimated_in_room.spl + &room_mode_80 + &(&dir_dip_front * 0.5));

        let cea_cfg = Cea2034CorrectionConfig {
            enabled: true,
            correction_mode: Cea2034CorrectionMode::Flat,
            num_filters: 3,
            max_q: 4.0,
            max_db: 4.0,
            min_db: -8.0,
            ..Default::default()
        };
        let pass1 = compute_speaker_correction_detailed(&spin, &cea_cfg, &in_room, 300.0, None, sr)
            .expect("Pass-1 speaker correction");

        let idx_850 = freq
            .iter()
            .enumerate()
            .min_by(|a, b| (*a.1 - 850.0).abs().total_cmp(&(*b.1 - 850.0).abs()))
            .unwrap()
            .0;
        let idx_2400 = freq
            .iter()
            .enumerate()
            .min_by(|a, b| (*a.1 - 2_400.0).abs().total_cmp(&(*b.1 - 2_400.0).abs()))
            .unwrap()
            .0;

        let mut pass1_eq_db = Array1::<f64>::zeros(n);
        for f in &pass1.filters {
            pass1_eq_db += &f.np_log_result(&freq);
        }
        let residual_transducer_err_850 = (transducer_peak[idx_850] + pass1_eq_db[idx_850]).abs();
        assert!(
            residual_transducer_err_850 <= 0.5,
            "Pass-1 must correct 850 Hz transducer error within ±0.5 dB, got residual {:.3} dB (eq={:+.2} dB)",
            residual_transducer_err_850,
            pass1_eq_db[idx_850]
        );

        let tilt = build_pass2_pir_tilt_curve(&freq, &pass1.post_eq_pir_target, 300.0);
        let pass2_input = Curve {
            freq: freq.clone(),
            spl: &pass1.corrected_curve.spl - &tilt.spl,
            ..Default::default()
        };
        let pass2_resources = crate::eq::EqResources {
            external_per_bin_weights: Some((freq.clone(), pass1.bayesian_room_weights.clone())),
            ..Default::default()
        };
        let pass2_opt = OptimizerConfig {
            num_filters: 3,
            min_freq: 30.0,
            max_freq: 6_000.0,
            min_q: 0.5,
            max_q: 6.0,
            min_db: -10.0,
            max_db: 4.0,
            asymmetric_loss: true,
            ..Default::default()
        };
        let pass2 = crate::eq::optimize_channel_eq_detailed(
            &pass2_input,
            &pass2_opt,
            Some(&pass2_resources),
            sr,
        )
        .expect("Pass-2 room correction");

        let mut pass2_eq_db = Array1::<f64>::zeros(n);
        for f in &pass2.filters {
            pass2_eq_db += &f.np_log_result(&freq);
        }
        assert!(
            pass2_eq_db[idx_2400] < 0.3,
            "Pass-2 must leave 2.4 kHz directivity-mismatch dip unboosted (< 0.3 dB false boost), got {:+.3} dB",
            pass2_eq_db[idx_2400]
        );
    }
}
