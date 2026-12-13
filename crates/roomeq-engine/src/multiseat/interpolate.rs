use super::helpers::find_bracket_indices;
use super::multi_seat_measurements::MultiSeatMeasurements;
use crate::Curve;
use crate::error::{AutoeqError, Result};
use ndarray::Array1;
use num_complex::Complex64;
use crate::analysis::listening_area::InterpolatedResponse;

/// Convert evidence-interpolated curves to complex pressure on `freqs`.
///
/// Bins with low phasor resultant (directional phase disagreement between
/// calibration positions) are downweighted by that resultant instead of
/// contributing a full-level phasor at the circular-mean angle (F06). A
/// midpoint between opposed 0°/180° measurements therefore contributes ~zero
/// pressure rather than a precise-looking full-level 90° transfer the
/// optimizer could exploit.
///
/// Returns the per-sub complex responses plus the fraction of reference-grid
/// bins flagged phase-ambiguous across subs, for coverage disclosure.
pub(super) fn evidence_response_to_complex(
    response: &InterpolatedResponse,
    freqs: &Array1<f64>,
) -> Result<(Vec<Vec<Complex64>>, f64)> {
    let mut out = Vec::with_capacity(response.curves.len());
    let mut flagged = 0usize;
    let mut total = 0usize;
    for (sub_idx, curve) in response.curves.iter().enumerate() {
        let mut complex = interpolate_curve_to_grid(curve, freqs)?;
        let confidence =
            response
                .confidence
                .get(sub_idx)
                .ok_or_else(|| AutoeqError::InvalidMeasurement {
                    message:
                        "continuous_area interpolation evidence is missing confidence for a sub"
                            .to_string(),
                })?;
        for (freq_idx, &frequency) in freqs.iter().enumerate() {
            let resultant = interpolate_resultant(&curve.freq, confidence, frequency);
            complex[freq_idx] *= resultant.clamp(0.0, 1.0);
        }
        if let Some(flags) = response.phase_ambiguous.get(sub_idx) {
            flagged += flags.iter().filter(|flag| **flag).count();
            total += flags.len();
        }
        out.push(complex);
    }
    let ambiguous_fraction = if total > 0 {
        flagged as f64 / total as f64
    } else {
        0.0
    };
    Ok((out, ambiguous_fraction))
}

/// Log-frequency interpolation of a phasor resultant onto one eval frequency.
fn interpolate_resultant(reference: &Array1<f64>, confidence: &Array1<f64>, frequency: f64) -> f64 {
    if reference.len() != confidence.len() || reference.is_empty() {
        return 0.0;
    }
    let (lower_idx, upper_idx) = find_bracket_indices(reference, frequency);
    let f_low = reference[lower_idx];
    let f_high = reference[upper_idx];
    let t = if f_high > f_low && f_low > 0.0 && frequency > 0.0 {
        ((frequency.ln() - f_low.ln()) / (f_high.ln() - f_low.ln())).clamp(0.0, 1.0)
    } else if f_high > f_low {
        ((frequency - f_low) / (f_high - f_low)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    confidence[lower_idx] + t * (confidence[upper_idx] - confidence[lower_idx])
}

/// Interpolate all measurements to a common frequency grid
pub(super) fn interpolate_all_measurements(
    measurements: &MultiSeatMeasurements,
    freqs: &Array1<f64>,
) -> Result<Vec<Vec<Vec<Complex64>>>> {
    let mut result = Vec::new();

    for sub_measurements in &measurements.measurements {
        let mut sub_interp = Vec::new();
        for curve in sub_measurements {
            let interp = interpolate_curve_to_grid_delay_removed(curve, freqs, None)?.complex;
            sub_interp.push(interp);
        }
        result.push(sub_interp);
    }

    Ok(result)
}

/// Interpolate a single curve to the common frequency grid
pub(super) fn interpolate_curve_to_grid(
    curve: &Curve,
    freqs: &Array1<f64>,
) -> Result<Vec<Complex64>> {
    let phase = curve
        .phase
        .as_ref()
        .ok_or_else(|| AutoeqError::InvalidMeasurement {
            message: "Multi-seat subwoofer optimization requires phase data for every sub/seat measurement; refusing to assume 0° phase for complex summation".to_string(),
        })?;

    let mut result = Vec::with_capacity(freqs.len());

    for &f in freqs.iter() {
        // Find bracketing indices
        let (lower_idx, upper_idx) = find_bracket_indices(&curve.freq, f);

        // Log-frequency interpolation for SPL and phase. Measurement grids are
        // commonly log-spaced, and this keeps low-frequency midpoints centered
        // perceptually and numerically.
        let f_low = curve.freq[lower_idx];
        let f_high = curve.freq[upper_idx];
        let t = if f_high > f_low && f_low > 0.0 && f > 0.0 {
            (f.ln() - f_low.ln()) / (f_high.ln() - f_low.ln())
        } else if f_high > f_low {
            (f - f_low) / (f_high - f_low)
        } else {
            0.0
        };

        let spl_interp = curve.spl[lower_idx] + t * (curve.spl[upper_idx] - curve.spl[lower_idx]);

        // Interpolate phase with wrap handling (shortest arc through ±180°)
        let mut diff = phase[upper_idx] - phase[lower_idx];
        diff -= 360.0 * (diff / 360.0).round();
        let phase_rad = (phase[lower_idx] + t * diff).to_radians();

        let magnitude = 10.0_f64.powf(spl_interp / 20.0);
        result.push(Complex64::from_polar(magnitude, phase_rad));
    }

    Ok(result)
}

/// Outcome of delay-removed phase interpolation for one curve.
#[derive(Debug, Clone, PartialEq)]
pub struct DelayRemovedInterpolation {
    pub complex: Vec<Complex64>,
    /// Common delay removed before interpolating the residual phase.
    pub delay_s: f64,
    /// Largest residual phase step between adjacent source bins, in
    /// degrees. Above 180° the bracket admits several delay
    /// interpretations and the estimate is ambiguous.
    pub max_residual_step_deg: f64,
    /// RMS residual of the linear delay fit when the delay was estimated
    /// (0.0 when the delay was supplied by a timed capture).
    pub fit_residual_rms_deg: f64,
    pub ambiguous: bool,
}

fn unwrap_phase_deg(phase: &ndarray::Array1<f64>) -> Vec<f64> {
    let mut unwrapped = Vec::with_capacity(phase.len());
    let mut offset = 0.0;
    let mut previous = f64::NAN;
    for &value in phase.iter() {
        if previous.is_finite() {
            let diff = value + offset - previous;
            offset -= 360.0 * (diff / 360.0).round();
        }
        let current = value + offset;
        unwrapped.push(current);
        previous = current;
    }
    unwrapped
}

/// Least-squares common delay from unwrapped phase versus angular
/// frequency. A pure delay has phase `-omega * delay`, so the delay is
/// the negated regression slope.
fn estimate_common_delay_s(freqs: &Array1<f64>, unwrapped_deg: &[f64]) -> f64 {
    let n = freqs.len() as f64;
    let omega: Vec<f64> = freqs.iter().map(|f| std::f64::consts::TAU * f).collect();
    let mean_w = omega.iter().sum::<f64>() / n;
    let radians: Vec<f64> = unwrapped_deg.iter().map(|d| d.to_radians()).collect();
    let mean_p = radians.iter().sum::<f64>() / n;
    let denominator: f64 = omega.iter().map(|w| (w - mean_w).powi(2)).sum();
    if denominator <= 0.0 {
        return 0.0;
    }
    let slope = omega
        .iter()
        .zip(&radians)
        .map(|(w, p)| (w - mean_w) * (p - mean_p))
        .sum::<f64>()
        / denominator;
    -slope
}

/// Interpolate magnitude as [`interpolate_curve_to_grid`] does, but
/// remove a common delay from the unwrapped phase before interpolating
/// the slowly varying residual, then re-apply the linear phase on the
/// target grid. A pure delay is then reproduced exactly at any grid
/// density, where shortest-arc interpolation of the wrapped phase errs
/// by up to half a bracket step.
///
/// `known_delay_s` supplies the common delay from a timed capture when
/// available; without it the delay is estimated from the unwrapped
/// phase slope. Unreferenced (magnitude-only) takes are refused exactly
/// like the production interpolator. Production selection keeps the
/// shortest-arc default until dense references show better crossover
/// decisions from this variant.
pub fn interpolate_curve_to_grid_delay_removed(
    curve: &Curve,
    freqs: &Array1<f64>,
    known_delay_s: Option<f64>,
) -> Result<DelayRemovedInterpolation> {
    let phase = curve
        .phase
        .as_ref()
        .ok_or_else(|| AutoeqError::InvalidMeasurement {
            message: "Multi-seat subwoofer optimization requires phase data for every sub/seat measurement; refusing to assume 0° phase for complex summation".to_string(),
        })?;
    let unwrapped = autoeq_core::phase_utils::ensure_unwrapped_phase_degrees(phase);
    let unwrapped_slice = unwrapped.as_slice().expect("phase array is contiguous");
    let estimated = known_delay_s.is_none();
    let delay_s =
        known_delay_s.unwrap_or_else(|| estimate_common_delay_s(&curve.freq, unwrapped_slice));
    // Residual against the delay hypothesis, wrapped first so a correct
    // hypothesis yields a slowly varying residual on any grid density.
    let residual_wrapped: Vec<f64> = curve
        .freq
        .iter()
        .zip(phase.iter())
        .map(|(f, deg)| {
            let value = deg + 360.0 * f * delay_s;
            value - 360.0 * (value / 360.0).round()
        })
        .collect();
    let residual = unwrap_phase_deg(&ndarray::Array1::from_vec(residual_wrapped));
    let max_residual_step_deg = residual
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs())
        .fold(0.0, f64::max);
    // An estimated delay is only as good as its linear fit: a large fit
    // residual means several delay interpretations explain the samples.
    let fit_rms_deg = if estimated {
        let mean: f64 = residual.iter().sum::<f64>() / residual.len().max(1) as f64;
        (residual.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / residual.len().max(1) as f64)
            .sqrt()
    } else {
        0.0
    };
    let mut result = Vec::with_capacity(freqs.len());
    for &f in freqs.iter() {
        let (lower_idx, upper_idx) = find_bracket_indices(&curve.freq, f);
        let f_low = curve.freq[lower_idx];
        let f_high = curve.freq[upper_idx];
        let t = if f_high > f_low && f_low > 0.0 && f > 0.0 {
            (f.ln() - f_low.ln()) / (f_high.ln() - f_low.ln())
        } else if f_high > f_low {
            (f - f_low) / (f_high - f_low)
        } else {
            0.0
        };
        let spl_interp = curve.spl[lower_idx] + t * (curve.spl[upper_idx] - curve.spl[lower_idx]);
        let residual_deg = residual[lower_idx] + t * (residual[upper_idx] - residual[lower_idx]);
        let phase_rad = (residual_deg - 360.0 * f * delay_s).to_radians();
        let magnitude = 10.0_f64.powf(spl_interp / 20.0);
        result.push(Complex64::from_polar(magnitude, phase_rad));
    }
    Ok(DelayRemovedInterpolation {
        complex: result,
        delay_s,
        max_residual_step_deg,
        fit_residual_rms_deg: fit_rms_deg,
        ambiguous: max_residual_step_deg > 180.0 || fit_rms_deg > 30.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::listening_area::{ListeningArea, ListeningAreaInterpolatorConfig};

    fn opposed_area() -> ListeningArea<1> {
        let freq = Array1::from(vec![40.0, 80.0, 160.0]);
        let mk = |phase_deg: f64| Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(3, 80.0),
            phase: Some(Array1::from_elem(3, phase_deg)),
            ..Curve::default()
        };
        ListeningArea::new(
            vec![[0.0], [1.0]],
            vec![vec![mk(0.0), mk(180.0)]],
            ListeningAreaInterpolatorConfig::default(),
        )
        .expect("opposed calibration area")
    }

    #[test]
    fn opposed_phases_yield_near_zero_confident_pressure() {
        // F06: midpoint between 0°/180° positions must not present a
        // full-level phantom transfer to the optimizer.
        let area = opposed_area();
        let evidence = area
            .interpolate_with_evidence([0.5])
            .expect("midpoint is in support");
        assert!(
            evidence.confidence[0].iter().all(|&r| r < 1e-6),
            "opposed phases must report ~zero resultant, got {:?}",
            evidence.confidence[0]
        );
        assert!(evidence.phase_ambiguous[0].iter().all(|&b| b));

        let legacy = &area.interpolate_at([0.5])[0];
        let legacy_level = interpolate_curve_to_grid(legacy, &Array1::from(vec![80.0]))
            .expect("legacy grid")[0]
            .norm();
        assert!(
            (20.0 * legacy_level.log10() - 80.0).abs() < 1.0,
            "legacy path should return a full-level (~80 dB) phantom, got {} dB",
            20.0 * legacy_level.log10()
        );

        let (complex, fraction) =
            evidence_response_to_complex(&evidence, &Array1::from(vec![80.0]))
                .expect("evidence conversion");
        assert!(
            complex[0][0].norm() < 1e-6,
            "ambiguous midpoint must contribute ~zero pressure, got {}",
            complex[0][0].norm()
        );
        assert!(
            (fraction - 1.0).abs() < 1e-12,
            "all bins ambiguous, fraction={fraction}"
        );
    }

    fn delay_curve(freqs: &[f64], delay_s: f64, wobble_deg: f64) -> Curve {
        let phase: Vec<f64> = freqs
            .iter()
            .map(|f| {
                let deg = -360.0 * f * delay_s + wobble_deg * (f / 90.0).ln().sin();
                deg - 360.0 * (deg / 360.0).round()
            })
            .collect();
        Curve {
            freq: Array1::from_vec(freqs.to_vec()),
            spl: Array1::from_elem(freqs.len(), 80.0),
            phase: Some(Array1::from_vec(phase)),
            ..Curve::default()
        }
    }

    fn wrapped_deg(value: Complex64) -> f64 {
        value.arg().to_degrees()
    }

    #[test]
    fn pure_delay_midpoint_is_exact_only_after_delay_removal() {
        // Plan control: 10 ms delay sampled at 40/80 Hz; analytic phase at
        // 56.57 Hz is -203.65 degrees. Shortest-arc gives about -216.
        let curve = delay_curve(&[20.0, 40.0, 80.0, 160.0], 0.010, 0.0);
        let target = Array1::from(vec![56.57]);
        let analytic: f64 = -360.0 * 56.57 * 0.010;
        let expected = analytic - 360.0 * (analytic / 360.0).round();

        let shortest = interpolate_curve_to_grid(&curve, &target).unwrap();
        let shortest_err = (wrapped_deg(shortest[0]) - expected).abs();
        assert!(
            shortest_err > 10.0,
            "shortest-arc control must err, got {shortest_err:.2} deg"
        );

        // With the timed capture's known delay the midpoint is exact even
        // on the sparse octave grid.
        let removed =
            interpolate_curve_to_grid_delay_removed(&curve, &target, Some(0.010)).unwrap();
        assert!(!removed.ambiguous);
        let err = (wrapped_deg(removed.complex[0]) - expected).abs();
        assert!(err < 0.1, "known-delay midpoint err {err:.4} deg");
        // Estimating from the same octave grid is genuinely ambiguous: the
        // 80 -> 160 Hz step turns 288 degrees, so unwrapping can alias.
        let estimated_sparse =
            interpolate_curve_to_grid_delay_removed(&curve, &target, None).unwrap();
        assert!(estimated_sparse.ambiguous, "{estimated_sparse:?}");
        // On a grid whose steps turn well under half a cycle, estimation
        // recovers the delay and the same midpoint is again exact.
        let fine_freqs: Vec<f64> = (2..=16).map(|i| i as f64 * 10.0).collect();
        let fine = delay_curve(&fine_freqs, 0.010, 0.0);
        let estimated = interpolate_curve_to_grid_delay_removed(&fine, &target, None).unwrap();
        assert!(
            (estimated.delay_s - 0.010).abs() < 1e-6,
            "delay {:?}",
            estimated.delay_s
        );
        assert!(!estimated.ambiguous, "{estimated:?}");
        let err = (wrapped_deg(estimated.complex[0]) - expected).abs();
        assert!(err < 0.1, "estimated-delay midpoint err {err:.4} deg");
    }

    #[test]
    fn dense_reference_prefers_delay_removed_interpolation() {
        let dense: Vec<f64> = (0..512)
            .map(|i| 20.0 * (500.0f64 / 20.0).powf(i as f64 / 511.0))
            .collect();
        let truth = delay_curve(&dense, 0.0037, 18.0);
        let sparse_freqs: Vec<f64> = dense.iter().step_by(24).copied().collect();
        let sparse = delay_curve(&sparse_freqs, 0.0037, 18.0);
        let grid = Array1::from_vec(dense.clone());
        let truth_complex = interpolate_curve_to_grid(&truth, &grid).unwrap();
        let shortest = interpolate_curve_to_grid(&sparse, &grid).unwrap();
        let removed = interpolate_curve_to_grid_delay_removed(&sparse, &grid, None).unwrap();
        let rms = |candidate: &[Complex64]| {
            (candidate
                .iter()
                .zip(&truth_complex)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                / candidate.len() as f64)
                .sqrt()
        };
        let level = 10.0_f64.powf(80.0 / 20.0);
        assert!(
            rms(&removed.complex) < 0.35 * rms(&shortest),
            "delay-removed {} vs shortest-arc {} (relative to {level})",
            rms(&removed.complex) / level,
            rms(&shortest) / level
        );
        // Combined main/sub level near a crossover null follows the same
        // ordering: sum each interpolant with an equal in-phase main.
        let null_error = |candidate: &[Complex64]| {
            candidate
                .iter()
                .zip(&truth_complex)
                .map(|(sub, truth)| {
                    let main = Complex64::from_polar(level, 0.0);
                    ((main + sub).norm() - (main + truth).norm()).abs()
                })
                .fold(0.0, f64::max)
                / level
        };
        assert!(null_error(&removed.complex) < null_error(&shortest));
    }

    #[test]
    fn wide_gap_with_several_delay_interpretations_is_flagged_ambiguous() {
        // 25 ms delay: wrapped samples at 40/90/320 Hz admit several delay
        // interpretations, and no single linear fit explains them.
        let curve = delay_curve(&[40.0, 90.0, 320.0], 0.025, 0.0);
        let removed =
            interpolate_curve_to_grid_delay_removed(&curve, &Array1::from(vec![100.0]), None)
                .unwrap();
        assert!(
            removed.ambiguous,
            "step {} fit rms {}",
            removed.max_residual_step_deg, removed.fit_residual_rms_deg
        );
    }

    #[test]
    fn agreeing_phases_pass_through_unattenuated() {
        let freq = Array1::from(vec![40.0, 80.0, 160.0]);
        let mk = || Curve {
            freq: freq.clone(),
            spl: Array1::from_elem(3, 80.0),
            phase: Some(Array1::from_elem(3, 0.0)),
            ..Curve::default()
        };
        let area = ListeningArea::new(
            vec![[0.0], [1.0]],
            vec![vec![mk(), mk()]],
            ListeningAreaInterpolatorConfig::default(),
        )
        .expect("agreeing calibration area");
        let evidence = area
            .interpolate_with_evidence([0.5])
            .expect("midpoint is in support");
        let (complex, fraction) =
            evidence_response_to_complex(&evidence, &Array1::from(vec![80.0]))
                .expect("evidence conversion");
        let expected = 10.0_f64.powf(80.0 / 20.0);
        assert!(
            (complex[0][0].norm() - expected).abs() / expected < 1e-9,
            "agreeing midpoint must be unattenuated, got {}",
            complex[0][0].norm()
        );
        assert!(
            fraction.abs() < 1e-12,
            "no bins ambiguous, fraction={fraction}"
        );
    }

    #[test]
    fn interpolate_all_measurements_preserves_large_linear_delay_without_cancellation() {
        let make_delayed_flat = |freqs: &[f64], delay_s: f64| -> Curve {
            let phase: Vec<f64> = freqs
                .iter()
                .map(|&f| {
                    let deg = -360.0 * f * delay_s;
                    deg - 360.0 * (deg / 360.0).round()
                })
                .collect();
            Curve {
                freq: Array1::from_vec(freqs.to_vec()),
                spl: Array1::zeros(freqs.len()),
                phase: Some(Array1::from_vec(phase)),
                ..Curve::default()
            }
        };

        // 200 ms acoustic delay on a 1 Hz grid (72 deg/step) and 10 ms delay
        // on a 10 Hz grid (36 deg/step), interpolated onto shifted midpoints.
        let fine_1hz: Vec<f64> = (20..=160).map(|f| f as f64).collect();
        let grid_10hz: Vec<f64> = (2..=16).map(|i| i as f64 * 10.0).collect();
        let delay_200ms = make_delayed_flat(&fine_1hz, 0.200);
        let delay_10ms = make_delayed_flat(&grid_10hz, 0.010);

        let ms = MultiSeatMeasurements::new(vec![vec![delay_200ms, delay_10ms]])
            .expect("two-seat measurements");
        let eval_freqs = Array1::from_vec((2..16).map(|i| i as f64 * 10.0 + 5.0).collect());
        let interpolated = interpolate_all_measurements(&ms, &eval_freqs).unwrap();

        for (seat_idx, delay_s) in [(0usize, 0.200_f64), (1usize, 0.010_f64)] {
            for (&f, &c) in eval_freqs.iter().zip(&interpolated[0][seat_idx]) {
                assert!(
                    (c.norm() - 1.0).abs() < 1e-3,
                    "seat {seat_idx} at {f} Hz magnitude {} != 1.0",
                    c.norm()
                );
                let expected = Complex64::from_polar(1.0, (-360.0 * f * delay_s).to_radians());
                assert!(
                    (c - expected).norm() < 1e-3,
                    "seat {seat_idx} at {f} Hz complex {c} != {expected}"
                );
            }
        }
    }
}
