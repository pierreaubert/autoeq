//! Immutable known-answer references shared by both product workflows.
//!
//! Each fixture is analytic: the expected delay, phase sign, and
//! quantization behavior are known closed-form, independent of any
//! production code. A wrong implementation — flipped phase sign,
//! shifted time origin, or coarse re-quantization after serialization —
//! fails against these references in either product's test lane.

use autoeq_core::Curve;
use ndarray::Array1;

/// Sample rate the known-answer fixtures are stated at.
pub const KNOWN_ANSWER_SAMPLE_RATE_HZ: f64 = 48_000.0;

/// Reference delay planted in [`known_delay_curve`], in seconds.
pub const KNOWN_DELAY_S: f64 = 0.00125;

fn wrap_deg(deg: f64) -> f64 {
    deg - 360.0 * (deg / 360.0).round()
}

fn grid() -> Array1<f64> {
    // 20 Hz..2 kHz: at the reference delay the largest adjacent phase
    // step stays well under half a cycle, so unwrapping is unambiguous.
    Array1::from_vec(
        (0..64)
            .map(|i| 20.0 * (100.0f64).powf(i as f64 / 63.0))
            .collect(),
    )
}

/// Flat magnitude with exactly a pure `delay_s` phase (negative slope).
pub fn known_delay_curve(delay_s: f64) -> Curve {
    let freq = grid();
    let phase: Vec<f64> = freq
        .iter()
        .map(|f| wrap_deg(-360.0 * f * delay_s))
        .collect();
    Curve {
        spl: Array1::from_elem(freq.len(), 80.0),
        phase: Some(Array1::from_vec(phase)),
        freq,
        ..Default::default()
    }
}

/// Flat magnitude with a pure time *advance* (positive phase slope):
/// the sign-flip control for [`known_delay_curve`].
pub fn known_advance_curve(advance_s: f64) -> Curve {
    known_delay_curve(-advance_s)
}

/// SPL values exactly on a 0.1 dB quantization grid, with the largest
/// representable step error an honest serializer may introduce.
pub fn quantized_levels() -> (Vec<f64>, f64) {
    let levels: Vec<f64> = (0..=20).map(|i| 70.0 + 0.1 * f64::from(i)).collect();
    (levels, 0.05)
}

/// Estimate a curve's common delay from its unwrapped phase slope.
///
/// Adjacent samples must span less than half a cycle of the true phase.
/// Wrapped samples alone cannot distinguish longer delays from their aliases.
/// Returns `None` for missing phase, nonfinite data or a non-increasing grid.
pub fn estimate_delay_s(curve: &Curve) -> Option<f64> {
    let phase = curve.phase.as_ref()?;
    if curve.freq.len() < 2
        || phase.len() != curve.freq.len()
        || !curve.freq.windows(2).into_iter().all(|w| w[0] < w[1])
    {
        return None;
    }
    let mut unwrapped = Vec::with_capacity(phase.len());
    let mut offset = 0.0;
    let mut previous = f64::NAN;
    for &value in phase.iter() {
        if previous.is_finite() {
            let diff = value + offset - previous;
            offset -= 360.0 * (diff / 360.0).round();
        }
        let current = value + offset;
        unwrapped.push(current.to_radians());
        previous = current;
    }
    let n = curve.freq.len() as f64;
    let omega: Vec<f64> = curve
        .freq
        .iter()
        .map(|f| std::f64::consts::TAU * f)
        .collect();
    let mean_w = omega.iter().sum::<f64>() / n;
    let mean_p = unwrapped.iter().sum::<f64>() / n;
    let denominator: f64 = omega.iter().map(|w| (w - mean_w).powi(2)).sum();
    if !denominator.is_finite() || denominator <= 0.0 {
        return None;
    }
    let slope = omega
        .iter()
        .zip(&unwrapped)
        .map(|(w, p)| (w - mean_w) * (p - mean_p))
        .sum::<f64>()
        / denominator;
    slope.is_finite().then_some(-slope)
}

/// Check a curve against the planted known delay, sign included.
///
/// # Errors
/// Rejects invalid inputs, grids on which a delay in the expected interval
/// could span half a cycle between samples, and mismatched recovered delays.
pub fn check_known_delay(curve: &Curve, expected_s: f64, tolerance_s: f64) -> Result<(), String> {
    if !expected_s.is_finite() || !tolerance_s.is_finite() || tolerance_s < 0.0 {
        return Err(
            "known-answer delay requires a finite delay and nonnegative finite tolerance".into(),
        );
    }
    let max_delay_s = expected_s.abs() + tolerance_s;
    for adjacent in curve.freq.windows(2) {
        let spacing_hz = adjacent[1] - adjacent[0];
        if spacing_hz * max_delay_s >= 0.5 {
            return Err(format!(
                "known-answer delay is ambiguous: {max_delay_s} s spans at least half a cycle across {spacing_hz} Hz"
            ));
        }
    }
    let recovered = estimate_delay_s(curve)
        .ok_or_else(|| "known-answer delay cannot be recovered (missing phase?)".to_string())?;
    if (recovered - expected_s).abs() <= tolerance_s {
        Ok(())
    } else {
        Err(format!(
            "known-answer delay mismatch: expected {expected_s:.6} s, recovered {recovered:.6} s"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(curve: &Curve) -> Curve {
        serde_json::from_str(&serde_json::to_string(curve).unwrap()).unwrap()
    }

    #[test]
    fn known_delay_survives_serialization_and_mutations_fail() {
        let curve = known_delay_curve(KNOWN_DELAY_S);
        check_known_delay(&curve, KNOWN_DELAY_S, 1e-6).unwrap();
        check_known_delay(&roundtrip(&curve), KNOWN_DELAY_S, 1e-6).unwrap();

        // Injected delay-sign error: an advance must never read as delay.
        let flipped = known_advance_curve(KNOWN_DELAY_S);
        let error = check_known_delay(&flipped, KNOWN_DELAY_S, 1e-6).unwrap_err();
        assert!(error.contains("mismatch"), "{error}");
        check_known_delay(&flipped, -KNOWN_DELAY_S, 1e-6).unwrap();

        // Injected time-origin error: one extra millisecond of delay.
        let shifted = known_delay_curve(KNOWN_DELAY_S + 0.001);
        assert!(check_known_delay(&roundtrip(&shifted), KNOWN_DELAY_S, 1e-6).is_err());
        check_known_delay(&shifted, KNOWN_DELAY_S + 0.001, 1e-6).unwrap();
    }

    #[test]
    fn known_delay_requires_an_unambiguous_frequency_grid() {
        // Both signs of a 5 ms delay have the same phase at these frequencies.
        let mut curve = Curve {
            freq: Array1::from_vec(vec![0.0, 100.0]),
            phase: Some(Array1::from_vec(vec![0.0, 180.0])),
            ..Default::default()
        };
        for expected in [0.005, -0.005] {
            let error = check_known_delay(&curve, expected, 0.0).unwrap_err();
            assert!(error.contains("half a cycle"), "{error}");
        }
        curve.phase = Some(Array1::from_vec(vec![0.0, -144.0]));
        check_known_delay(&curve, 0.004, 0.00001).unwrap();
        assert!(check_known_delay(&curve, 0.004, 0.001).is_err());
        assert!(check_known_delay(&curve, 0.004, f64::INFINITY).is_err());
    }

    #[test]
    fn delay_fit_rejects_nonfinite_or_unordered_samples() {
        let mut curve = known_delay_curve(KNOWN_DELAY_S);
        curve.freq.swap(0, 1);
        assert_eq!(estimate_delay_s(&curve), None);
        curve.freq.swap(0, 1);
        curve.phase.as_mut().unwrap()[0] = f64::NAN;
        assert_eq!(estimate_delay_s(&curve), None);
    }

    #[test]
    fn quantization_grid_is_exact_and_rounding_is_detectable() {
        let (levels, max_step_error) = quantized_levels();
        for level in &levels {
            let rounded = (level * 10.0).round() / 10.0;
            assert!((rounded - level).abs() <= max_step_error);
            assert_eq!(rounded, *level, "grid levels must be exact at 0.1 dB");
        }
        // A value halfway between integers loses half a decibel when a
        // serializer re-quantizes to whole decibels.
        let halfway: f64 = 70.5;
        assert!((halfway.round() - halfway).abs() >= 0.49);
    }
}
