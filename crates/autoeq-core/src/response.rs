//! Frequency response calculation for filters

use crate::Curve;
use crate::error::{AutoeqError, Result};
use crate::iir::Biquad;
use ndarray::Array1;
use num_complex::Complex64;
use std::f64::consts::PI;

/// Lowest response magnitude exposed to optimization and reporting.
pub const MIN_FILTER_RESPONSE_DB: f64 = -40.0;
/// Finite floor used when reconstructing a physical serialized DSP graph.
/// This prevents `log10(0)` without clipping legitimate crossover stopbands.
pub const MIN_REALIZATION_RESPONSE_DB: f64 = -240.0;

fn validate_response_grid(freqs: &Array1<f64>, sample_rate: f64, context: &str) -> Result<()> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(AutoeqError::InvalidConfiguration {
            message: format!(
                "{context} sample rate must be finite and positive, got {sample_rate}"
            ),
        });
    }
    Curve::validate_frequency_grid(freqs, context)
}

/// Checked PEQ response entry point for untrusted public inputs.
pub fn try_compute_peq_complex_response(
    filters: &[Biquad],
    freqs: &Array1<f64>,
    sample_rate: f64,
) -> Result<Vec<Complex64>> {
    validate_response_grid(freqs, sample_rate, "PEQ response")?;
    Ok(compute_peq_complex_response(filters, freqs, sample_rate))
}

/// Compute complex frequency response of a list of Biquad filters
pub fn compute_peq_complex_response(
    filters: &[Biquad],
    freqs: &Array1<f64>,
    sample_rate: f64,
) -> Vec<Complex64> {
    // `Biquad` owns the canonical coefficient generation for every filter
    // type. Cache those normalized coefficients once instead of maintaining a
    // second set of formulas here (and recomputing them for every frequency).
    let coefficients: Vec<_> = filters.iter().map(Biquad::constants).collect();

    freqs
        .iter()
        .map(|&f| {
            let w = 2.0 * PI * f / sample_rate;
            let z_inv = Complex64::from_polar(1.0, -w);
            let z_inv_2 = z_inv * z_inv;

            let mut total_h = Complex64::new(1.0, 0.0);

            for &(a1, a2, b0, b1, b2) in &coefficients {
                let num = b0 + b1 * z_inv + b2 * z_inv_2;
                let den = 1.0 + a1 * z_inv + a2 * z_inv_2;

                // Complex division stays finite even for very small
                // denominators (numerator shrinks with them); skipping the
                // factor would silently substitute unity gain.
                total_h *= num / den;
            }
            total_h
        })
        .collect()
}

/// Compute the FIR response, treating empty coefficients as playback bypass.
pub fn compute_fir_complex_response(
    coeffs: &[f64],
    freqs: &Array1<f64>,
    sample_rate: f64,
) -> Vec<Complex64> {
    if coeffs.is_empty() {
        return vec![Complex64::new(1.0, 0.0); freqs.len()];
    }
    // Direct DFT evaluation using a complex phase-step recurrence, re-anchored
    // every 256 taps to eliminate trigonometric calls in the inner loop while
    // keeping cumulative phase drift below 1e-13.
    freqs
        .iter()
        .map(|&f| {
            let w = 2.0 * PI * f / sample_rate;
            let step = Complex64::from_polar(1.0, -w);
            let mut h = Complex64::new(0.0, 0.0);
            let mut z = Complex64::new(1.0, 0.0);

            for (n, &val) in coeffs.iter().enumerate() {
                if n != 0 {
                    if n & 255 == 0 {
                        z = Complex64::from_polar(1.0, -w * n as f64);
                    } else {
                        z *= step;
                    }
                }
                h += z * val;
            }
            h
        })
        .collect()
}

/// Checked FIR response entry point for untrusted public inputs.
pub fn try_compute_fir_complex_response(
    coeffs: &[f64],
    freqs: &Array1<f64>,
    sample_rate: f64,
) -> Result<Vec<Complex64>> {
    validate_response_grid(freqs, sample_rate, "FIR response")?;
    if coeffs.is_empty() || coeffs.iter().any(|value| !value.is_finite()) {
        return Err(AutoeqError::InvalidConfiguration {
            message: "FIR response coefficients must be non-empty and finite".to_string(),
        });
    }
    Ok(compute_fir_complex_response(coeffs, freqs, sample_rate))
}

/// Apply complex filter response (magnitude and phase) to a curve
pub fn apply_complex_response(curve: &Curve, response: &[Complex64]) -> Curve {
    apply_complex_response_with_min_db(curve, response, MIN_FILTER_RESPONSE_DB)
}

/// Apply a complex response with an explicit finite magnitude floor.
pub fn apply_complex_response_with_min_db(
    curve: &Curve,
    response: &[Complex64],
    min_response_db: f64,
) -> Curve {
    if response.len() != curve.freq.len() {
        // A half-applied response silently corrupts every downstream stage;
        // fail fast instead of truncating. Checked callers should use
        // `try_apply_complex_response`, which reports this as an error.
        panic!(
            "complex response length {} does not match curve length {}",
            response.len(),
            curve.freq.len()
        );
    }

    let mut new_spl = curve.spl.clone();
    let old_phase = curve.phase.as_ref();
    let mut new_phase = old_phase
        .cloned()
        .unwrap_or_else(|| Array1::zeros(curve.freq.len()));

    for (i, &h) in response.iter().enumerate() {
        let h_mag_db = (20.0 * h.norm().log10()).max(min_response_db);
        let h_phase_deg = h.arg().to_degrees();

        new_spl[i] = curve.spl[i] + h_mag_db;
        let p_in = old_phase.map(|p| p[i]).unwrap_or(0.0);
        new_phase[i] = p_in + h_phase_deg;
    }

    Curve {
        freq: curve.freq.clone(),
        spl: new_spl,
        phase: Some(new_phase),
        // The decomposition cache belongs to the pre-filter response. A
        // complex filter changes both magnitude and phase, so retaining it
        // would expose stale minimum/excess phase data downstream.
        min_phase: None,
        excess_phase: None,
        excess_delay_ms: None,
        // Filtering changes magnitude/phase, not measurement provenance or
        // confidence. Preserve coherence, noise floor, quality metadata and
        // any other side-channel data needed by later phase-aware stages.
        ..curve.clone()
    }
}

/// Checked complex-response application for public or deserialized data.
pub fn try_apply_complex_response(curve: &Curve, response: &[Complex64]) -> Result<Curve> {
    curve.validate("complex-response curve")?;
    if response.len() != curve.freq.len() {
        return Err(AutoeqError::InvalidMeasurement {
            message: format!(
                "complex response length {} does not match curve length {}",
                response.len(),
                curve.freq.len()
            ),
        });
    }
    if response
        .iter()
        .any(|value| !value.re.is_finite() || !value.im.is_finite())
    {
        return Err(AutoeqError::InvalidMeasurement {
            message: "complex response must contain only finite values".to_string(),
        });
    }
    Ok(apply_complex_response(curve, response))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iir::BiquadFilterType;
    use ndarray::Array1;
    use num_complex::Complex64;
    use std::f64::consts::PI;

    #[test]
    fn test_fir_response_impulse() {
        // Impulse response [1.0] should have flat magnitude (0 dB) and 0 phase
        let coeffs = vec![1.0];
        let freqs = Array1::from(vec![100.0, 1000.0, 10000.0]);
        let sample_rate = 48000.0;

        let response = compute_fir_complex_response(&coeffs, &freqs, sample_rate);

        for h in response {
            assert!((h.norm() - 1.0).abs() < 1e-10);
            assert!(h.arg().abs() < 1e-10);
        }
    }

    #[test]
    fn test_fir_response_delay() {
        // Delayed impulse [0.0, 1.0] should have flat magnitude and linear phase
        let coeffs = vec![0.0, 1.0];
        let freqs = Array1::from(vec![100.0, 1000.0, 10000.0]);
        let sample_rate = 48000.0;

        let response = compute_fir_complex_response(&coeffs, &freqs, sample_rate);

        for (i, h) in response.iter().enumerate() {
            assert!((h.norm() - 1.0).abs() < 1e-10);

            // Phase should be -w * delay
            // delay = 1 sample
            let w = 2.0 * PI * freqs[i] / sample_rate;
            let expected_phase = -w;

            // Normalize phase to [-pi, pi]
            let phase = h.arg();
            let mut diff = (phase - expected_phase).abs();
            while diff > PI {
                diff -= 2.0 * PI;
            }
            assert!(diff.abs() < 1e-10);
        }
    }

    #[test]
    fn test_peq_empty_filters_identity() {
        let filters: Vec<crate::iir::Biquad> = vec![];
        let freqs = Array1::from(vec![100.0, 1000.0, 10000.0]);
        let sr = 48000.0;
        let resp = compute_peq_complex_response(&filters, &freqs, sr);
        assert_eq!(resp.len(), freqs.len());
        for h in &resp {
            assert!((h.norm() - 1.0).abs() < 1e-12);
            assert!(h.arg().abs() < 1e-12);
        }
    }

    fn response_from_stored_coefficients(
        biquad: &Biquad,
        frequency: f64,
        sample_rate: f64,
    ) -> Complex64 {
        let (a1, a2, b0, b1, b2) = biquad.constants();
        let z_inv = Complex64::from_polar(1.0, -2.0 * PI * frequency / sample_rate);
        let z_inv_2 = z_inv * z_inv;
        (b0 + b1 * z_inv + b2 * z_inv_2) / (1.0 + a1 * z_inv + a2 * z_inv_2)
    }

    #[test]
    fn test_peq_response_uses_coefficients_for_every_biquad_type() {
        let sample_rate = 48_000.0;
        let frequencies = Array1::from(vec![500.0, 1_000.0, 2_000.0]);
        let filter_types = [
            BiquadFilterType::Bandpass,
            BiquadFilterType::Notch,
            BiquadFilterType::AllPass,
            BiquadFilterType::LowshelfOrf,
            BiquadFilterType::HighshelfOrf,
            BiquadFilterType::PeakMatched,
            BiquadFilterType::HighpassVariableQ,
        ];

        for filter_type in filter_types {
            let biquad = Biquad::new(filter_type, 1_000.0, sample_rate, 1.1, 6.0);
            let actual = compute_peq_complex_response(
                std::slice::from_ref(&biquad),
                &frequencies,
                sample_rate,
            );

            for (&frequency, actual) in frequencies.iter().zip(actual) {
                let expected = response_from_stored_coefficients(&biquad, frequency, sample_rate);
                assert!(
                    (actual - expected).norm() < 1e-12,
                    "{filter_type:?} response mismatch at {frequency} Hz: actual={actual:?}, expected={expected:?}"
                );
            }
        }
    }

    #[test]
    fn test_apply_complex_response_identity() {
        let curve = Curve {
            freq: Array1::from(vec![100.0, 1000.0]),
            spl: Array1::from(vec![0.0, 10.0]),
            phase: None,
            coherence: Some(Array1::from(vec![0.8, 0.9])),
            ..Default::default()
        };
        let identity = vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)];
        let out = apply_complex_response(&curve, &identity);
        assert!((out.spl[0] - 0.0).abs() < 1e-12);
        assert!((out.spl[1] - 10.0).abs() < 1e-12);
        assert!(out.phase.is_some());
        assert!(out.phase.unwrap()[0].abs() < 1e-12);
        assert_eq!(out.coherence.unwrap().to_vec(), vec![0.8, 0.9]);
    }

    #[test]
    fn test_apply_complex_response_boost() {
        let curve = Curve {
            freq: Array1::from(vec![1000.0]),
            spl: Array1::from(vec![0.0]),
            phase: None,
            ..Default::default()
        };
        let boost = vec![Complex64::new(2.0, 0.0)];
        let out = apply_complex_response(&curve, &boost);
        let expected_db = 20.0 * 2.0f64.log10();
        assert!(
            (out.spl[0] - expected_db).abs() < 1e-9,
            "got {}",
            out.spl[0]
        );
    }

    #[test]
    fn audit_zero_complex_response_is_limited_to_minus_40_db() {
        let curve = Curve {
            freq: Array1::from(vec![1000.0]),
            spl: Array1::from(vec![0.0]),
            phase: None,
            ..Default::default()
        };
        let out = apply_complex_response(&curve, &[Complex64::new(0.0, 0.0)]);

        assert!(out.spl[0].is_finite());
        assert_eq!(out.spl[0], -40.0);
    }

    #[test]
    fn mismatched_complex_response_length_fails_fast() {
        // A half-filtered curve silently corrupts every downstream stage, so
        // length mismatches must be loud instead of truncating the response.
        let curve = Curve {
            freq: Array1::from(vec![100.0, 1000.0]),
            spl: Array1::from(vec![1.0, 2.0]),
            phase: None,
            ..Default::default()
        };
        let outcome = std::panic::catch_unwind(|| {
            apply_complex_response(&curve, &[Complex64::new(1.0, 0.0)])
        });

        assert!(outcome.is_err(), "mismatched response must fail fast");
    }

    #[test]
    fn tiny_denominator_filters_contribute_not_skipped() {
        // High-Q peaking filter: |den|² drops under 1e-12 near its center
        // frequency while num/den stays finite (= the +12 dB boost). The
        // filter must contribute its actual ratio instead of being silently
        // replaced by unity gain.
        let sample_rate = 48_000.0;
        let biquad = Biquad::new(BiquadFilterType::Peak, 20.0, sample_rate, 500.0, 12.0);
        let (a1, a2, _, _, _) = biquad.constants();
        let w = 2.0 * PI * 20.0 / sample_rate;
        let z_inv = Complex64::from_polar(1.0, -w);
        let z_inv_2 = z_inv * z_inv;
        let den = 1.0 + a1 * z_inv + a2 * z_inv_2;
        assert!(
            den.norm_sqr() <= 1e-12,
            "test precondition: denominator should fall under the old skip threshold, got {}",
            den.norm_sqr()
        );

        let frequencies = Array1::from(vec![20.0]);
        let response = compute_peq_complex_response(&[biquad], &frequencies, sample_rate);
        let gain_db = 20.0 * response[0].norm().log10();
        assert!(
            (gain_db - 12.0).abs() < 0.5,
            "expected ≈ +12 dB at the boost center, got {gain_db:.3} dB"
        );
    }

    #[test]
    fn checked_response_apis_reject_invalid_grids_and_sample_rates() {
        let valid = Array1::from_vec(vec![100.0, 1_000.0]);
        for sample_rate in [0.0, -48_000.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                try_compute_peq_complex_response(&[], &valid, sample_rate),
                Err(AutoeqError::InvalidConfiguration { .. })
            ));
            assert!(matches!(
                try_compute_fir_complex_response(&[1.0], &valid, sample_rate),
                Err(AutoeqError::InvalidConfiguration { .. })
            ));
        }

        for invalid in [
            Array1::from_vec(vec![]),
            Array1::from_vec(vec![100.0]),
            Array1::from_vec(vec![100.0, f64::NAN]),
            Array1::from_vec(vec![100.0, f64::INFINITY]),
        ] {
            assert!(matches!(
                try_compute_peq_complex_response(&[], &invalid, 48_000.0),
                Err(AutoeqError::InvalidMeasurement { .. })
            ));
            assert!(matches!(
                try_compute_fir_complex_response(&[1.0], &invalid, 48_000.0),
                Err(AutoeqError::InvalidMeasurement { .. })
            ));
        }
    }

    #[test]
    fn checked_fir_response_rejects_empty_or_non_finite_coefficients() {
        let frequencies = Array1::from_vec(vec![100.0, 1_000.0]);
        for coefficients in [vec![], vec![1.0, f64::NAN], vec![f64::INFINITY]] {
            assert!(matches!(
                try_compute_fir_complex_response(&coefficients, &frequencies, 48_000.0),
                Err(AutoeqError::InvalidConfiguration { .. })
            ));
        }
    }

    #[test]
    fn applying_complex_response_invalidates_phase_decomposition_cache() {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 1_000.0]),
            spl: Array1::from_vec(vec![80.0, 81.0]),
            phase: Some(Array1::from_vec(vec![0.0, 10.0])),
            min_phase: Some(Array1::from_vec(vec![0.0, 1.0])),
            excess_phase: Some(Array1::from_vec(vec![0.0, 9.0])),
            excess_delay_ms: Some(0.25),
            ..Curve::default()
        };
        let filtered = apply_complex_response(
            &curve,
            &[
                Complex64::from_polar(1.0, 0.1),
                Complex64::from_polar(1.0, 0.2),
            ],
        );

        assert!(filtered.min_phase.is_none());
        assert!(filtered.excess_phase.is_none());
        assert!(filtered.excess_delay_ms.is_none());
    }

    #[test]
    fn checked_complex_response_rejects_invalid_curve_or_length() {
        let valid = Curve {
            freq: Array1::from_vec(vec![100.0, 1_000.0]),
            spl: Array1::from_vec(vec![80.0, 81.0]),
            ..Default::default()
        };
        let identity = [Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)];
        assert!(try_apply_complex_response(&valid, &identity).is_ok());
        assert!(matches!(
            try_apply_complex_response(&valid, &identity[..1]),
            Err(AutoeqError::InvalidMeasurement { .. })
        ));

        let mut invalid_spl = valid.clone();
        invalid_spl.spl[0] = f64::NAN;
        assert!(matches!(
            try_apply_complex_response(&invalid_spl, &identity),
            Err(AutoeqError::InvalidMeasurement { .. })
        ));
        assert!(matches!(
            try_apply_complex_response(&valid, &[Complex64::new(f64::INFINITY, 0.0), identity[1]],),
            Err(AutoeqError::InvalidMeasurement { .. })
        ));
    }
}
