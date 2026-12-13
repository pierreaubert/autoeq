//! Excursion protection for bookshelf speakers
//!
//! Detects the speaker's F3 rolloff point and generates a highpass filter
//! to prevent dangerous over-boost of bass frequencies during room correction.

use crate::Curve;
use crate::error::{AutoeqError, Result};
use log::info;
use math_audio_iir_fir::Biquad;
use ndarray::Array1;

use roomeq_model::{ExcursionProtectionConfig, HighpassType};

/// Result of F3 detection
#[derive(Debug, Clone)]
pub struct F3DetectionResult {
    /// Detected F3 frequency in Hz
    pub f3_hz: f64,
    /// Reference level used (dB)
    pub reference_level_db: f64,
    /// Method used for detection
    pub method: String,
}

/// Result of excursion protection
#[derive(Debug, Clone)]
pub struct ExcursionProtectionResult {
    /// Highpass filter frequency in Hz
    pub hpf_frequency: f64,
    /// Highpass filters (biquads)
    pub filters: Vec<Biquad>,
    /// Detected or specified F3
    pub f3_hz: f64,
    /// Whether F3 was auto-detected
    pub auto_detected: bool,
}

/// Detect F3 (-3dB point) from a frequency response curve.
///
/// # Algorithm
/// 1. Smooth the measurement curve (1/3 octave)
/// 2. Find reference level at ~100-200Hz
/// 3. Search downward for -3dB point
///
/// # Arguments
/// * `curve` - Frequency response measurement
/// * `smoothing_octaves` - Smoothing width in octaves (default: 1/3)
///
/// # Returns
/// * F3 detection result with frequency and method
pub fn detect_f3(curve: &Curve, smoothing_octaves: Option<f64>) -> Result<F3DetectionResult> {
    detect_f3_with_reference_band(curve, smoothing_octaves, 100.0, 200.0)
}

/// Detect F3 (-3dB point) using a configurable reference band.
pub fn detect_f3_with_reference_band(
    curve: &Curve,
    smoothing_octaves: Option<f64>,
    reference_min_hz: f64,
    reference_max_hz: f64,
) -> Result<F3DetectionResult> {
    if reference_min_hz <= 0.0 || reference_max_hz <= reference_min_hz {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "Invalid F3 reference band: min={reference_min_hz:.1} Hz, max={reference_max_hz:.1} Hz"
            ),
        });
    }

    let smoothing = smoothing_octaves.unwrap_or(1.0 / 3.0);
    if !smoothing.is_finite() || smoothing <= 0.0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!("F3 smoothing width must be finite and positive, got {smoothing}"),
        });
    }

    let smoothed = smooth_curve_fractional_octave(curve, smoothing);

    // Find log-frequency-weighted reference level in the configured band
    // (falling back to arithmetic mean for a single in-band sample).
    let reference_level = autoeq_core::mean_over_log_frequency(
        &smoothed.freq,
        &smoothed.spl,
        reference_min_hz,
        reference_max_hz,
    )
    .or_else(|| {
        let mut ref_sum = 0.0;
        let mut ref_count = 0usize;
        for i in 0..smoothed.freq.len() {
            if smoothed.freq[i] >= reference_min_hz && smoothed.freq[i] <= reference_max_hz {
                ref_sum += smoothed.spl[i];
                ref_count += 1;
            }
        }
        (ref_count > 0).then(|| ref_sum / ref_count as f64)
    })
    .ok_or_else(|| AutoeqError::InvalidMeasurement {
        message: format!(
            "No data points in {:.1}-{:.1} Hz range for F3 detection",
            reference_min_hz, reference_max_hz
        ),
    })?;

    let target_level = reference_level - 3.0;

    // Scan upward from the lowest frequency so a localized SBIR/boundary dip
    // below `reference_min_hz` (e.g. 75–90 Hz) is not mistaken for woofer
    // rolloff when strong response recovers below it.
    let mut f3_hz = None;
    let first_ref_idx = smoothed
        .freq
        .iter()
        .position(|&f| f >= reference_min_hz)
        .unwrap_or(smoothed.freq.len());
    if first_ref_idx > 0 && smoothed.spl[0] < target_level {
        // Find the lowest frequency below/at `reference_min_hz` where the
        // smoothed response rises to >= target_level and stays supported.
        let mut crossing_idx = None;
        for i in 1..=first_ref_idx.min(smoothed.freq.len().saturating_sub(1)) {
            if smoothed.spl[i] >= target_level && smoothed.spl[i - 1] < target_level {
                // Require at least ~1/6 octave (or reaching reference band) of
                // non-isolated support above target_level so a single low-freq
                // noise spike does not masquerade as passband.
                let f_start = smoothed.freq[i];
                let mut supported_to = f_start;
                for j in i..smoothed.freq.len() {
                    if smoothed.spl[j] < target_level {
                        break;
                    }
                    supported_to = smoothed.freq[j];
                    if supported_to >= f_start * 2.0_f64.powf(1.0 / 6.0)
                        || supported_to >= reference_min_hz
                    {
                        break;
                    }
                }
                if supported_to >= f_start * 2.0_f64.powf(1.0 / 6.0)
                    || supported_to >= reference_min_hz
                    || i == first_ref_idx
                {
                    crossing_idx = Some(i - 1);
                    break;
                }
            }
        }
        if let Some(i) = crossing_idx {
            let f_low = smoothed.freq[i];
            let f_high = smoothed.freq[i + 1];
            let spl_low = smoothed.spl[i];
            let spl_high = smoothed.spl[i + 1];
            let spl_delta = spl_high - spl_low;
            if spl_delta.abs() <= f64::EPSILON {
                f3_hz = Some(f_low);
            } else {
                let t = ((target_level - spl_low) / spl_delta).clamp(0.0, 1.0);
                let log_f = f_low.log10() + t * (f_high.log10() - f_low.log10());
                f3_hz = Some(10.0_f64.powf(log_f));
            }
        } else {
            // Entire band below reference_min_hz is below target_level:
            // rolloff sits at the top edge below reference_min_hz.
            f3_hz = Some(smoothed.freq[first_ref_idx - 1]);
        }
    }

    let f3_hz = f3_hz.ok_or_else(|| AutoeqError::InvalidMeasurement {
        message: format!(
            "No -3 dB rolloff found below the {:.1}-{:.1} Hz F3 reference band",
            reference_min_hz, reference_max_hz
        ),
    })?;

    Ok(F3DetectionResult {
        f3_hz,
        reference_level_db: reference_level,
        method: format!(
            "smoothed_threshold_{:.0}_{:.0}hz",
            reference_min_hz, reference_max_hz
        ),
    })
}

/// Detect F3 using the reference band from excursion-protection config when present.
pub fn detect_f3_with_config(
    curve: &Curve,
    smoothing_octaves: Option<f64>,
    config: Option<&ExcursionProtectionConfig>,
) -> Result<F3DetectionResult> {
    if let Some(config) = config {
        detect_f3_with_reference_band(
            curve,
            smoothing_octaves,
            config.f3_reference_min_hz,
            config.f3_reference_max_hz,
        )
    } else {
        detect_f3(curve, smoothing_octaves)
    }
}

/// Smooth in a constant-width fractional-octave window.
fn smooth_curve_fractional_octave(curve: &Curve, smoothing_octaves: f64) -> Curve {
    let half_band_ratio = 2.0_f64.powf(smoothing_octaves * 0.5);
    let mut smoothed_spl = Array1::zeros(curve.spl.len());

    for i in 0..curve.spl.len() {
        let center = curve.freq[i];
        let lower = center / half_band_ratio;
        let upper = center * half_band_ratio;
        let mut sum = 0.0;
        let mut count = 0;
        for j in 0..curve.spl.len() {
            if curve.freq[j] >= lower && curve.freq[j] <= upper {
                sum += curve.spl[j];
                count += 1;
            }
        }
        smoothed_spl[i] = if count == 0 {
            curve.spl[i]
        } else {
            sum / count as f64
        };
    }

    Curve {
        freq: curve.freq.clone(),
        spl: smoothed_spl,
        phase: curve.phase.clone(),
        ..Default::default()
    }
}

/// Generate excursion protection highpass filter
///
/// # Arguments
/// * `curve` - Frequency response measurement
/// * `config` - Excursion protection configuration
/// * `sample_rate` - Sample rate for filter design
///
/// # Returns
/// * Excursion protection result with HPF filters
pub fn generate_excursion_protection(
    curve: &Curve,
    config: &ExcursionProtectionConfig,
    sample_rate: f64,
) -> Result<ExcursionProtectionResult> {
    // Determine F3
    let (f3_hz, auto_detected) = if config.auto_detect_f3 {
        let detection = detect_f3_with_reference_band(
            curve,
            None,
            config.f3_reference_min_hz,
            config.f3_reference_max_hz,
        )?;
        info!(
            "  Auto-detected F3: {:.1} Hz (ref {:.0}-{:.0} Hz level: {:.1} dB)",
            detection.f3_hz,
            config.f3_reference_min_hz,
            config.f3_reference_max_hz,
            detection.reference_level_db
        );
        (detection.f3_hz, true)
    } else {
        let f3 = config
            .manual_f3_hz
            .ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: "Manual F3 not specified and auto-detection disabled".to_string(),
            })?;
        info!("  Using manual F3: {:.1} Hz", f3);
        (f3, false)
    };

    // Calculate HPF frequency with safety margin
    // HPF at F3 * 2^(-margin_octaves)
    let hpf_frequency = f3_hz * 2.0_f64.powf(-config.margin_octaves);
    info!(
        "  HPF frequency: {:.1} Hz (F3 - {:.2} octaves)",
        hpf_frequency, config.margin_octaves
    );

    // Generate highpass filters
    let filters = generate_highpass_filters(
        hpf_frequency,
        config.filter_order,
        &config.filter_type,
        sample_rate,
    );

    Ok(ExcursionProtectionResult {
        hpf_frequency,
        filters,
        f3_hz,
        auto_detected,
    })
}

/// Generate highpass biquad filters
///
/// # Arguments
/// * `frequency` - Cutoff frequency in Hz
/// * `order` - Filter order (2 = 12dB/oct, 4 = 24dB/oct)
/// * `filter_type` - Butterworth or Linkwitz-Riley
/// * `sample_rate` - Sample rate in Hz
fn generate_highpass_filters(
    frequency: f64,
    order: usize,
    filter_type: &HighpassType,
    sample_rate: f64,
) -> Vec<Biquad> {
    match filter_type {
        HighpassType::Butterworth => {
            math_audio_iir_fir::peq_butterworth_highpass(order, frequency, sample_rate)
                .into_iter()
                .map(|(_, biquad)| biquad)
                .collect()
        }
        HighpassType::LinkwitzRiley => {
            math_audio_iir_fir::peq_linkwitzriley_highpass(order, frequency, sample_rate)
                .into_iter()
                .map(|(_, biquad)| biquad)
                .collect()
        }
    }
}

/// Convert excursion protection result to plugin configuration
pub fn excursion_result_to_plugin_params(result: &ExcursionProtectionResult) -> serde_json::Value {
    let filters: Vec<serde_json::Value> = result
        .filters
        .iter()
        .map(crate::output::biquad_to_json)
        .collect();

    serde_json::json!({
        "filters": filters
    })
}

/// Frequency-dependent perceptual harmonic distortion ceiling $L_{\text{THD,limit}}(f)$
/// in dB relative to fundamental (§5.5, Geddes / Voishvillo bass masking):
/// `-20.0 dB` (`10%`) at `<= 30 Hz`, log-linearly tapering to `-30.0 dB`
/// (`~3%`) at `>= 200 Hz`.
#[must_use]
pub fn perceptual_thd_limit_db(freq_hz: f64) -> f64 {
    if freq_hz <= 30.0 {
        -20.0
    } else if freq_hz >= 200.0 {
        -30.0
    } else {
        let t = (freq_hz.ln() - 30.0_f64.ln()) / (200.0_f64.ln() - 30.0_f64.ln());
        -20.0 - 10.0 * t
    }
}

/// Evaluate a `(frequency_hz, max_boost_db)` log-linear envelope at `freq_hz`.
fn eval_boost_envelope(envelope: &[(f64, f64)], freq_hz: f64) -> f64 {
    if envelope.is_empty() {
        return f64::INFINITY;
    }
    if freq_hz <= envelope[0].0 {
        return envelope[0].1;
    }
    let last = envelope[envelope.len() - 1];
    if freq_hz >= last.0 {
        return last.1;
    }
    for pair in envelope.windows(2) {
        let (f0, g0) = pair[0];
        let (f1, g1) = pair[1];
        if freq_hz >= f0 && freq_hz <= f1 {
            let denom = f1.ln() - f0.ln();
            if denom.abs() <= 1e-12 {
                return g0.min(g1);
            }
            let t = (freq_hz.ln() - f0.ln()) / denom;
            return g0 + t * (g1 - g0);
        }
    }
    last.1
}

/// Compute physics-based per-frequency maximum boost envelope `(freq_hz, max_boost_db)`
/// from measured large-signal harmonic distortion (`curve.thd_db`) and optional
/// two-level compression (`curve.compression_db`, §5.5):
///
/// $$G_{\max}^+(f) = \min\!\Bigl(G_{\max,\text{user}},\; \max\bigl(0,\; L_{\text{THD,limit}}(f) - L_{\text{THD,meas}}(f)\bigr),\; \max\bigl(0,\; 6.0 + 3.0\,\Delta_{\text{comp}}(f)\bigr)\Bigr)$$
#[must_use]
pub fn compute_thd_boost_envelope(curve: &Curve, user_max_boost_db: f64) -> Vec<(f64, f64)> {
    let user_cap = user_max_boost_db.max(0.0);
    let n = curve.freq.len();
    if n == 0 {
        return Vec::new();
    }
    let thd_arr = curve.thd_db.as_ref().filter(|arr| arr.len() == n);
    let comp_arr = curve.compression_db.as_ref().filter(|arr| arr.len() == n);

    let mut knots: Vec<(f64, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let f = curve.freq[i];
        if !f.is_finite() || f <= 0.0 {
            continue;
        }
        let mut cap = user_cap;
        if let Some(thd) = thd_arr {
            let thd_meas = thd[i];
            if thd_meas.is_finite() {
                let thd_headroom = (perceptual_thd_limit_db(f) - thd_meas).max(0.0);
                cap = cap.min(thd_headroom);
            }
        }
        if let Some(comp) = comp_arr {
            let delta_comp = comp[i].min(0.0);
            if delta_comp.is_finite() {
                let comp_headroom = (6.0 + 3.0 * delta_comp).max(0.0);
                cap = cap.min(comp_headroom);
            }
        }
        if let Some(prev) = knots.last_mut()
            && f <= prev.0
        {
            prev.1 = prev.1.min(cap);
            continue;
        }
        knots.push((f, cap));
    }
    knots
}

/// Merge user `config.max_boost_envelope` with measured THD/compression boost
/// ceilings and $F_3$ sub-rolloff protection whenever nonlinear evidence is
/// present on `curve`. Returns `config.max_boost_envelope.clone()` unchanged
/// when `curve` carries neither `thd_db` nor `compression_db`.
#[must_use]
pub fn effective_max_boost_envelope(
    curve: &Curve,
    config: &roomeq_model::OptimizerConfig,
) -> Option<Vec<(f64, f64)>> {
    if curve.thd_db.is_none() && curve.compression_db.is_none() {
        return config.max_boost_envelope.clone();
    }
    let mut knots = compute_thd_boost_envelope(curve, config.max_db);
    if knots.len() < 2 {
        return config.max_boost_envelope.clone();
    }

    // Merge with F3 rolloff protection when excursion protection is configured
    // or F3 rolloff is detectable on the curve.
    let detected_f3 = if let Some(ref exc_cfg) = config.excursion_protection
        && exc_cfg.enabled
    {
        if exc_cfg.auto_detect_f3 {
            detect_f3_with_config(curve, None, Some(exc_cfg))
                .ok()
                .map(|r| r.f3_hz)
        } else {
            exc_cfg.manual_f3_hz
        }
    } else {
        None
    };

    for (f, cap) in &mut knots {
        if let Some(ref existing) = config.max_boost_envelope {
            *cap = (*cap).min(eval_boost_envelope(existing, *f));
        }
        if let Some(f3) = detected_f3
            && f3.is_finite()
            && f3 > 0.0
            && *f < f3
        {
            // Linearly taper boost from 100% at F3 down to 0 dB half an octave below F3.
            let f_zero = f3 * 2.0_f64.powf(-0.5);
            let scale = if *f <= f_zero {
                0.0
            } else {
                ((*f).ln() - f_zero.ln()) / (f3.ln() - f_zero.ln())
            };
            *cap *= scale.clamp(0.0, 1.0);
        }
    }

    Some(knots)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_curve_with_rolloff() -> Curve {
        // Simulate a bookshelf speaker with rolloff below ~80 Hz
        let freqs: Vec<f64> = (0..100)
            .map(|i| 20.0 * (1000.0 / 20.0_f64).powf(i as f64 / 99.0))
            .collect();

        let spl: Vec<f64> = freqs
            .iter()
            .map(|&f| {
                // Flat at 0 dB above 100 Hz, rolling off below
                // Use 2nd order highpass characteristic
                let fc = 60.0; // Simulated F3 around 60 Hz
                let ratio = f / fc;
                let magnitude = ratio.powi(2) / (1.0 + ratio.powi(2));
                20.0 * magnitude.max(1e-6).log10()
            })
            .collect();

        Curve {
            freq: Array1::from(freqs),
            spl: Array1::from(spl),
            phase: None,
            ..Default::default()
        }
    }

    #[test]
    fn excursion_plugin_uses_the_canonical_biquad_json_schema() {
        let filters = generate_highpass_filters(80.0, 2, &HighpassType::Butterworth, 48_000.0);
        let result = ExcursionProtectionResult {
            hpf_frequency: 80.0,
            filters,
            f3_hz: 70.0,
            auto_detected: true,
        };

        let params = excursion_result_to_plugin_params(&result);
        let filter = params["filters"][0].as_object().expect("filter object");
        assert_eq!(filter.len(), 4);
        assert_eq!(filter["filter_type"], "highpass");
        assert_eq!(filter["freq"], 80.0);
        assert_eq!(filter["db_gain"], 0.0);
        assert!(filter["q"].as_f64().is_some_and(|q| q > 0.0));
        assert!(!filter.contains_key("type"));
        assert!(!filter.contains_key("frequency"));
    }

    #[test]
    fn test_f3_detection() {
        let curve = create_test_curve_with_rolloff();
        let result = detect_f3(&curve, None).expect("F3 detection should succeed");

        // F3 should be detected around 60 Hz (our simulated rolloff point)
        assert!(
            result.f3_hz > 40.0 && result.f3_hz < 80.0,
            "F3 should be around 60 Hz, got {:.1} Hz",
            result.f3_hz
        );
    }

    #[test]
    fn flat_curve_reports_missing_rolloff() {
        let curve = Curve {
            freq: Array1::from(vec![20.0, 40.0, 80.0, 100.0, 150.0, 200.0]),
            spl: Array1::from(vec![80.0; 6]),
            phase: None,
            ..Default::default()
        };

        assert!(detect_f3(&curve, None).is_err());
    }

    #[test]
    fn test_f3_detection_custom_reference_band() {
        let freqs = vec![20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        let spl = vec![71.0, 76.5, 79.0, 80.0, 80.0, 80.0, 80.0, 80.0];
        let curve = Curve {
            freq: Array1::from(freqs),
            spl: Array1::from(spl),
            phase: None,
            ..Default::default()
        };

        assert!(
            detect_f3(&curve, None).is_err(),
            "legacy 100-200 Hz reference should fail without data"
        );

        let result = detect_f3_with_reference_band(&curve, None, 40.0, 80.0)
            .expect("custom lower reference band should detect F3");
        assert!(
            result.f3_hz > 20.0 && result.f3_hz < 35.0,
            "expected lower-band F3 around 25-30 Hz, got {:.1} Hz",
            result.f3_hz
        );
    }

    #[test]
    fn test_excursion_protection_auto() {
        let curve = create_test_curve_with_rolloff();
        let config = ExcursionProtectionConfig {
            enabled: true,
            auto_detect_f3: true,
            manual_f3_hz: None,
            filter_order: 4,
            filter_type: HighpassType::LinkwitzRiley,
            margin_octaves: 0.25,
            ..ExcursionProtectionConfig::default()
        };

        let result = generate_excursion_protection(&curve, &config, 48000.0)
            .expect("Excursion protection should succeed");

        assert!(result.auto_detected);
        assert!(
            result.hpf_frequency < result.f3_hz,
            "HPF should be below F3"
        );
        assert_eq!(result.filters.len(), 2, "LR4 should have 2 biquad sections");
    }

    #[test]
    fn test_excursion_protection_custom_reference_band() {
        let freqs = vec![20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        let spl = vec![71.0, 76.5, 79.0, 80.0, 80.0, 80.0, 80.0, 80.0];
        let curve = Curve {
            freq: Array1::from(freqs),
            spl: Array1::from(spl),
            phase: None,
            ..Default::default()
        };
        let config = ExcursionProtectionConfig {
            enabled: true,
            f3_reference_min_hz: 40.0,
            f3_reference_max_hz: 80.0,
            ..ExcursionProtectionConfig::default()
        };

        let result = generate_excursion_protection(&curve, &config, 48000.0)
            .expect("custom reference-band excursion protection should succeed");

        assert!(result.auto_detected);
        assert!(
            result.f3_hz > 20.0 && result.f3_hz < 35.0,
            "custom reference band should detect lower F3, got {:.1}",
            result.f3_hz
        );
    }

    #[test]
    fn test_excursion_protection_manual() {
        let curve = create_test_curve_with_rolloff();
        let config = ExcursionProtectionConfig {
            enabled: true,
            auto_detect_f3: false,
            manual_f3_hz: Some(50.0),
            filter_order: 4,
            filter_type: HighpassType::LinkwitzRiley,
            margin_octaves: 0.25,
            ..ExcursionProtectionConfig::default()
        };

        let result = generate_excursion_protection(&curve, &config, 48000.0)
            .expect("Excursion protection should succeed");

        assert!(!result.auto_detected);
        assert_eq!(result.f3_hz, 50.0);

        // HPF at 50 * 2^(-0.25) ≈ 42 Hz
        let expected_hpf = 50.0 * 2.0_f64.powf(-0.25);
        assert!((result.hpf_frequency - expected_hpf).abs() < 0.1);
    }

    #[test]
    fn test_butterworth_filters() {
        let filters = generate_highpass_filters(80.0, 4, &HighpassType::Butterworth, 48000.0);
        assert_eq!(
            filters.len(),
            2,
            "4th order Butterworth should have 2 sections"
        );
    }

    #[test]
    fn test_linkwitz_riley_filters() {
        let filters = generate_highpass_filters(80.0, 4, &HighpassType::LinkwitzRiley, 48000.0);
        assert_eq!(filters.len(), 2, "LR4 should have 2 sections");
    }

    #[test]
    fn highpass_sections_have_reference_cutoff_response_across_orders() {
        let frequency = 80.0;
        let sample_rate = 48_000.0;
        for order in [4, 6, 8] {
            let filters = generate_highpass_filters(
                frequency,
                order,
                &HighpassType::Butterworth,
                sample_rate,
            );
            assert_eq!(filters.len(), order / 2);
            let response = autoeq_core::response::compute_peq_complex_response(
                &filters,
                &ndarray::array![frequency],
                sample_rate,
            );
            let cutoff_db = 20.0 * response[0].norm().log10();
            assert!(
                (cutoff_db + 3.010_299_956_64).abs() < 1e-6,
                "BW{order} cutoff was {cutoff_db} dB"
            );
        }

        for order in [4, 8] {
            let filters = generate_highpass_filters(
                frequency,
                order,
                &HighpassType::LinkwitzRiley,
                sample_rate,
            );
            assert_eq!(filters.len(), order / 2);
            let response = autoeq_core::response::compute_peq_complex_response(
                &filters,
                &ndarray::array![frequency],
                sample_rate,
            );
            let cutoff_db = 20.0 * response[0].norm().log10();
            assert!(
                (cutoff_db + 6.020_599_913_28).abs() < 1e-6,
                "LR{order} cutoff was {cutoff_db} dB"
            );
        }
    }

    #[test]
    fn audit_f3_detection_uses_requested_smoothing_width() {
        let curve = create_test_curve_with_rolloff();
        let narrow = detect_f3(&curve, Some(1.0 / 48.0)).expect("narrow smoothing");
        let wide = detect_f3(&curve, Some(1.0)).expect("wide smoothing");

        assert!(
            (narrow.f3_hz - wide.f3_hz).abs() > 0.1,
            "smoothing widths produced the same F3: {}",
            narrow.f3_hz
        );
    }

    #[test]
    fn audit_f3_flat_interpolation_segment_stays_finite() {
        let curve = Curve {
            freq: Array1::from_vec(vec![20.0, 30.0, 40.0, 50.0, 100.0, 150.0, 200.0]),
            spl: Array1::from_vec(vec![-10.0, -10.0, -10.0, -10.0, -10.0, 0.0, 0.0]),
            phase: None,
            ..Default::default()
        };
        let result =
            detect_f3_with_reference_band(&curve, Some(0.01), 100.0, 200.0).expect("F3 detection");

        assert!(result.f3_hz.is_finite(), "F3 must be finite");
        assert!(result.f3_hz > 0.0);
    }

    #[test]
    fn f3_detection_ignores_sbir_null_when_lower_bass_recovers() {
        // Full-range speaker rolling off at ~30 Hz, with a deep front-wall SBIR dip at 75-90 Hz.
        let freq = Array1::logspace(10.0, 15.0_f64.log10(), 400.0_f64.log10(), 120);
        let spl = freq.mapv(|f| {
            let rolloff = if f < 30.0 {
                -24.0 * (30.0 / f).log2()
            } else {
                0.0
            };
            let sbir = -10.0 * (-0.5 * ((f - 82.0) / 5.0).powi(2)).exp();
            80.0 + rolloff + sbir
        });
        let curve = Curve {
            freq,
            spl,
            phase: None,
            ..Default::default()
        };
        let result = detect_f3(&curve, Some(1.0 / 6.0)).expect("F3 detection should succeed");
        assert!(
            result.f3_hz < 45.0,
            "SBIR dip near 82 Hz was mistaken for F3: got {:.1} Hz",
            result.f3_hz
        );
    }

    #[test]
    fn thd_boost_envelope_caps_high_distortion_bass_and_allows_clean_upper_band() {
        // §5.5.4 verification gate:
        // Synthetic driver with 12% THD below 45 Hz and 0.5% THD above 100 Hz.
        let freq = Array1::logspace(10.0, 20.0_f64.log10(), 500.0_f64.log10(), 120);
        let spl = Array1::from_elem(120, 80.0);
        let thd_db = freq.mapv(|f| {
            let pct: f64 = if f < 45.0 {
                12.0
            } else if f > 100.0 {
                0.5
            } else {
                let t = (f.ln() - 45.0_f64.ln()) / (100.0_f64.ln() - 45.0_f64.ln());
                12.0 + t * (0.5 - 12.0)
            };
            20.0 * (pct / 100.0).log10()
        });
        let curve = Curve {
            freq,
            spl,
            thd_db: Some(thd_db),
            ..Default::default()
        };

        let user_max_boost_db = 6.0;
        let env = compute_thd_boost_envelope(&curve, user_max_boost_db);
        assert_eq!(env.len(), 120);
        assert!(env.windows(2).all(|w| w[0].0 < w[1].0));

        for &(f, boost_cap) in &env {
            if f < 45.0 {
                assert_eq!(
                    boost_cap, 0.0,
                    "expected 0.0 dB boost cap below 45 Hz (12% THD), got {boost_cap} at {f:.1} Hz"
                );
            } else if f > 100.0 {
                assert!(
                    (boost_cap - user_max_boost_db).abs() < 1e-9,
                    "expected full {user_max_boost_db} dB cap above 100 Hz (0.5% THD), got {boost_cap} at {f:.1} Hz"
                );
            }
        }
    }
}
