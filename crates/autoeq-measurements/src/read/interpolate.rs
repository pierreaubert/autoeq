use crate::{Curve, MeasurementRecord, ProvenanceError};
use ndarray::Array1;
use serde_json::json;
use std::collections::BTreeMap;

/// Helper to interpolate a single value array in log frequency space.
/// Retained for the unit tests that pin its extrapolation semantics; the
/// public transforms below delegate to `autoeq-core` so there is one
/// implementation of metadata and resolution handling.
#[cfg(test)]
fn interpolate_log_space_vals(
    log_freq_out: &[f64],
    log_freq_in: &[f64],
    vals_in: &Array1<f64>,
) -> Array1<f64> {
    let n_out = log_freq_out.len();
    let n_in = log_freq_in.len();
    let mut vals_out = Array1::zeros(n_out);
    if n_in == 0 {
        return vals_out;
    }

    for i in 0..n_out {
        let target_log_freq = log_freq_out[i];

        // Find surrounding points for interpolation
        if target_log_freq <= log_freq_in[0] {
            // Extrapolate from first two points
            if n_in >= 2 {
                let denom = log_freq_in[1] - log_freq_in[0];
                if denom.abs() < 1e-10 {
                    vals_out[i] = vals_in[0];
                } else {
                    let slope = (vals_in[1] - vals_in[0]) / denom;
                    vals_out[i] = vals_in[0] + slope * (target_log_freq - log_freq_in[0]);
                }
            } else {
                vals_out[i] = vals_in[0];
            }
        } else if target_log_freq >= log_freq_in[n_in - 1] {
            // Extrapolate from last two points
            if n_in >= 2 {
                let denom = log_freq_in[n_in - 1] - log_freq_in[n_in - 2];
                if denom.abs() < 1e-10 {
                    vals_out[i] = vals_in[n_in - 1];
                } else {
                    let slope = (vals_in[n_in - 1] - vals_in[n_in - 2]) / denom;
                    vals_out[i] =
                        vals_in[n_in - 1] + slope * (target_log_freq - log_freq_in[n_in - 1]);
                }
            } else {
                vals_out[i] = vals_in[n_in - 1];
            }
        } else {
            // Linear interpolation between surrounding points
            let upper = log_freq_in.partition_point(|&frequency| frequency < target_log_freq);
            let j = upper.saturating_sub(1).min(n_in - 2);

            // Interpolate between j and j+1
            let denom = log_freq_in[j + 1] - log_freq_in[j];
            if denom.abs() < 1e-10 {
                vals_out[i] = vals_in[j];
            } else {
                let t = (target_log_freq - log_freq_in[j]) / denom;
                vals_out[i] = vals_in[j] * (1.0 - t) + vals_in[j + 1] * t;
            }
        }
    }
    vals_out
}

/// Mean of a piecewise-linear response over a logarithmic-frequency interval.
///
/// The integral is evaluated in `ln(f)`, so adding samples on an existing
/// line segment does not change the result. `None` is returned when the
/// arrays do not describe a usable positive-frequency interval.
pub(crate) fn mean_over_log_frequency(
    freqs: &Array1<f64>,
    values: &Array1<f64>,
    f_min: f64,
    f_max: f64,
) -> Option<f64> {
    if freqs.len() != values.len() || freqs.len() < 2 || f_min > f_max {
        return None;
    }

    let lower = f_min.max(freqs[0]);
    let upper = f_max.min(freqs[freqs.len() - 1]);
    if !lower.is_finite() || !upper.is_finite() || lower <= 0.0 || upper <= lower {
        return None;
    }

    let log_lower = lower.ln();
    let log_upper = upper.ln();
    let mut integral = 0.0;
    let mut width = 0.0;

    for i in 0..freqs.len() - 1 {
        let f0 = freqs[i];
        let f1 = freqs[i + 1];
        let y0 = values[i];
        let y1 = values[i + 1];
        if !f0.is_finite()
            || !f1.is_finite()
            || !y0.is_finite()
            || !y1.is_finite()
            || f0 <= 0.0
            || f1 <= f0
        {
            continue;
        }

        let x0 = f0.ln();
        let x1 = f1.ln();
        let a = x0.max(log_lower);
        let b = x1.min(log_upper);
        if b <= a {
            continue;
        }

        let segment_width = x1 - x0;
        let value_at = |x: f64| y0 + (y1 - y0) * ((x - x0) / segment_width);
        integral += 0.5 * (value_at(a) + value_at(b)) * (b - a);
        width += b - a;
    }

    (width > 0.0).then_some(integral / width)
}

/// Interpolate a curve onto `freq_out` in log-frequency space.
///
/// Delegates to [`autoeq_core::curve_transforms::interpolate_log_space`] so
/// measured metadata (coherence, noise floor) and the retained source
/// resolution follow one implementation: a denser display grid can never
/// authorize a narrower filter than the original sampling support.
pub fn interpolate_log_space(freq_out: &Array1<f64>, curve: &Curve) -> Curve {
    autoeq_core::curve_transforms::interpolate_log_space(freq_out, curve)
}

/// Interpolate a tracked record and record the target grid in its provenance
/// ledger. Values outside the measured grid may be extrapolated, so this is
/// marked as a lossy operation.
pub fn interpolate_log_space_record(
    freq_out: &Array1<f64>,
    record: &MeasurementRecord,
) -> Result<MeasurementRecord, ProvenanceError> {
    let mut parameters = BTreeMap::new();
    parameters.insert("target_frequency_hz".into(), json!(freq_out.to_vec()));
    record.transformed(
        interpolate_log_space(freq_out, &record.curve),
        "interpolate_log_space",
        parameters,
        true,
    )
}

/// Create a standard logarithmic frequency grid
pub fn create_log_frequency_grid(n_points: usize, f_min: f64, f_max: f64) -> Array1<f64> {
    Array1::logspace(10.0, f_min.log10(), f_max.log10(), n_points)
}

/// Interpolate a curve onto `freqs` on a linear frequency axis.
///
/// Delegates to [`autoeq_core::curve_transforms::interpolate`]; see
/// [`interpolate_log_space`] for why this crate keeps no second
/// implementation.
pub fn interpolate(freqs: &Array1<f64>, curve: &Curve) -> Curve {
    autoeq_core::curve_transforms::interpolate(freqs, curve)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_interpolate_log_space_zero_freq() {
        let curve = Curve {
            freq: Array1::from_vec(vec![0.0, 100.0]),
            spl: Array1::from_vec(vec![0.0, 100.0]),
            phase: Some(Array1::from_vec(vec![0.0, 50.0])),
            ..Default::default()
        };
        let freq_out = Array1::from_vec(vec![0.0, 50.0, 100.0]);
        let result = interpolate_log_space(&freq_out, &curve);
        // DC cannot participate in logarithmic interpolation. The segment
        // from DC to the first positive bin must therefore be linear.
        assert_eq!(result.spl.to_vec(), vec![0.0, 50.0, 100.0]);
        assert_eq!(result.phase.unwrap().to_vec(), vec![0.0, 25.0, 50.0]);
    }

    #[test]
    fn interpolate_log_space_vals_exact_match() {
        let log_freq_in = vec![1.0_f64.ln(), 10.0_f64.ln(), 100.0_f64.ln()];
        let vals_in = Array1::from_vec(vec![0.0, 1.0, 2.0]);
        let log_freq_out = vec![1.0_f64.ln(), 10.0_f64.ln(), 100.0_f64.ln()];
        let result = interpolate_log_space_vals(&log_freq_out, &log_freq_in, &vals_in);
        assert_eq!(result.len(), 3);
        assert!((result[0] - 0.0).abs() < 1e-12);
        assert!((result[1] - 1.0).abs() < 1e-12);
        assert!((result[2] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn interpolate_log_space_vals_interior() {
        let log_freq_in = vec![1.0_f64.ln(), 100.0_f64.ln()];
        let vals_in = Array1::from_vec(vec![0.0, 2.0]);
        let log_freq_out = vec![10.0_f64.ln()];
        let result = interpolate_log_space_vals(&log_freq_out, &log_freq_in, &vals_in);
        assert_eq!(result.len(), 1);
        // log10(10)=1 is midpoint between log10(1)=0 and log10(100)=2
        assert!((result[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn log_frequency_mean_is_invariant_to_samples_on_linear_segments() {
        let sparse_freq = Array1::from_vec(vec![100.0, 200.0, 400.0]);
        let sparse_values = Array1::from_vec(vec![0.0, 10.0, 0.0]);
        let dense_freq = Array1::from_vec(vec![100.0, 150.0, 200.0, 300.0, 400.0]);
        let dense_values = Array1::from_iter(dense_freq.iter().map(|&freq| {
            if freq <= 200.0 {
                10.0 * (freq / 100.0_f64).ln() / 2.0_f64.ln()
            } else {
                10.0 * (1.0 - (freq / 200.0_f64).ln() / 2.0_f64.ln())
            }
        }));

        let sparse = mean_over_log_frequency(&sparse_freq, &sparse_values, 100.0, 400.0).unwrap();
        let dense = mean_over_log_frequency(&dense_freq, &dense_values, 100.0, 400.0).unwrap();
        assert!((sparse - dense).abs() < 1e-12);
    }

    #[test]
    fn interpolate_log_space_vals_extrapolate_below() {
        let log_freq_in = vec![10.0_f64.ln(), 100.0_f64.ln()];
        let vals_in = Array1::from_vec(vec![1.0, 2.0]);
        let log_freq_out = vec![1.0_f64.ln()];
        let result = interpolate_log_space_vals(&log_freq_out, &log_freq_in, &vals_in);
        assert_eq!(result.len(), 1);
        // slope = 1/ln(10); result = 1 + slope*(ln(1)-ln(10)) = 0
        assert!((result[0] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn interpolate_log_space_vals_extrapolate_above() {
        let log_freq_in = vec![1.0_f64.ln(), 10.0_f64.ln()];
        let vals_in = Array1::from_vec(vec![0.0, 1.0]);
        let log_freq_out = vec![100.0_f64.ln()];
        let result = interpolate_log_space_vals(&log_freq_out, &log_freq_in, &vals_in);
        assert_eq!(result.len(), 1);
        // slope = 1/ln(10); result = 1 + slope*(ln(100)-ln(10)) = 2
        assert!((result[0] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn interpolate_log_space_vals_single_point() {
        let log_freq_in = vec![100.0_f64.ln()];
        let vals_in = Array1::from_vec(vec![5.0]);
        let log_freq_out = vec![1.0_f64.ln(), 100.0_f64.ln(), 1000.0_f64.ln()];
        let result = interpolate_log_space_vals(&log_freq_out, &log_freq_in, &vals_in);
        assert_eq!(result.len(), 3);
        for v in result.iter() {
            assert!((v - 5.0).abs() < 1e-12);
        }
    }

    #[test]
    fn interpolate_log_space_vals_zero_denom() {
        // Equal log frequencies should not panic
        let log_freq_in = vec![1.0, 1.0, 2.0];
        let vals_in = Array1::from_vec(vec![0.0, 1.0, 2.0]);
        let log_freq_out = vec![1.5];
        let result = interpolate_log_space_vals(&log_freq_out, &log_freq_in, &vals_in);
        assert!(result[0].is_finite());
    }

    #[test]
    fn interpolate_log_space_vals_empty_out() {
        let log_freq_in = vec![1.0_f64.ln(), 10.0_f64.ln()];
        let vals_in = Array1::from_vec(vec![0.0, 1.0]);
        let log_freq_out: Vec<f64> = vec![];
        let result = interpolate_log_space_vals(&log_freq_out, &log_freq_in, &vals_in);
        assert!(result.is_empty());
    }

    #[test]
    fn interpolate_log_space_vals_preserves_phase() {
        let freq_in = Array1::from_vec(vec![100.0, 1000.0, 10000.0]);
        let curve = Curve {
            freq: freq_in.clone(),
            spl: Array1::from_vec(vec![0.0, 1.0, 2.0]),
            phase: Some(Array1::from_vec(vec![10.0, 20.0, 30.0])),
            ..Default::default()
        };
        let freq_out = Array1::from_vec(vec![100.0, 1000.0, 10000.0]);
        let result = interpolate_log_space(&freq_out, &curve);
        assert!(result.phase.is_some());
        let phase = result.phase.unwrap();
        assert!((phase[0] - 10.0).abs() < 1e-9);
        assert!((phase[1] - 20.0).abs() < 1e-9);
        assert!((phase[2] - 30.0).abs() < 1e-9);
    }

    #[test]
    fn interpolate_log_space_unwraps_phase_across_branch_cut() {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 10_000.0]),
            spl: Array1::from_vec(vec![0.0, 0.0]),
            phase: Some(Array1::from_vec(vec![170.0, -170.0])),
            ..Default::default()
        };

        let result = interpolate_log_space(&Array1::from_vec(vec![1_000.0]), &curve);
        let phase = result.phase.expect("phase should be preserved");

        assert!((phase[0] - 180.0).abs() < 1e-9, "phase was {}", phase[0]);
    }

    #[test]
    fn create_log_frequency_grid_bounds_and_length() {
        let grid = create_log_frequency_grid(50, 20.0, 20000.0);
        assert_eq!(grid.len(), 50);
        assert!((grid[0] - 20.0).abs() < 1e-9, "first point should be f_min");
        assert!(
            (grid[49] - 20000.0).abs() < 1e-9,
            "last point should be f_max"
        );
        // Log-spaced means ratio between consecutive points is constant
        let ratio0 = grid[1] / grid[0];
        let ratio1 = grid[2] / grid[1];
        assert!((ratio0 - ratio1).abs() < 1e-6, "grid should be log-spaced");
    }

    #[test]
    fn interpolate_linear_exact_match() {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 1000.0, 10000.0]),
            spl: Array1::from_vec(vec![0.0, 10.0, 5.0]),
            phase: None,
            ..Default::default()
        };
        let freq_out = Array1::from_vec(vec![100.0, 1000.0, 10000.0]);
        let result = interpolate(&freq_out, &curve);
        assert!((result.spl[0] - 0.0).abs() < 1e-12);
        assert!((result.spl[1] - 10.0).abs() < 1e-12);
        assert!((result.spl[2] - 5.0).abs() < 1e-12);
    }

    #[test]
    fn interpolate_linear_unwraps_phase_across_branch_cut() {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 300.0]),
            spl: Array1::from_vec(vec![0.0, 0.0]),
            phase: Some(Array1::from_vec(vec![170.0, -170.0])),
            ..Default::default()
        };

        let result = interpolate(&Array1::from_vec(vec![200.0]), &curve);
        let phase = result.phase.expect("phase should be preserved");

        assert!((phase[0] - 180.0).abs() < 1e-9, "phase was {}", phase[0]);
    }

    #[test]
    fn interpolate_linear_interior() {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 200.0]),
            spl: Array1::from_vec(vec![0.0, 10.0]),
            phase: None,
            ..Default::default()
        };
        let freq_out = Array1::from_vec(vec![150.0]);
        let result = interpolate(&freq_out, &curve);
        assert!((result.spl[0] - 5.0).abs() < 1e-12);
    }

    #[test]
    fn interpolate_linear_extrapolates_below() {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 200.0]),
            spl: Array1::from_vec(vec![0.0, 10.0]),
            phase: None,
            ..Default::default()
        };
        let freq_out = Array1::from_vec(vec![50.0]);
        let result = interpolate(&freq_out, &curve);
        // Below range uses first point
        assert!((result.spl[0] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn interpolate_linear_extrapolates_above() {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 200.0]),
            spl: Array1::from_vec(vec![0.0, 10.0]),
            phase: None,
            ..Default::default()
        };
        let freq_out = Array1::from_vec(vec![300.0]);
        let result = interpolate(&freq_out, &curve);
        // Above range uses last point
        assert!((result.spl[0] - 10.0).abs() < 1e-12);
    }

    #[test]
    fn denser_grid_never_narrows_retained_resolution() {
        // Audit regression: densifying 100/200/400 Hz to a 1 Hz grid must
        // keep the source sampling support (2 octaves at 200 Hz), not treat
        // interpolated samples as original evidence.
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 200.0, 400.0]),
            spl: Array1::from_vec(vec![0.0, 1.0, 0.0]),
            coherence: Some(Array1::from_vec(vec![0.1, 0.2, 0.3])),
            noise_floor_db: Some(Array1::from_vec(vec![20.0, 20.0, 20.0])),
            ..Default::default()
        };
        let source_width = curve.retained_resolution().width_octaves(200.0);
        let dense_grid = Array1::from_iter((100..=400).map(f64::from));
        for dense in [
            interpolate(&dense_grid, &curve),
            interpolate_log_space(&dense_grid, &curve),
        ] {
            assert_eq!(
                dense.retained_resolution().width_octaves(200.0),
                source_width
            );
            assert!(
                source_width.expect("supported width") > 1.9,
                "source width must stay near 2 octaves, got {source_width:?}"
            );
            assert!(
                dense.coherence.is_some(),
                "coherence must survive resampling"
            );
            assert!(
                dense.noise_floor_db.is_some(),
                "noise floor must survive resampling"
            );
        }
    }

    #[test]
    fn interpolate_linear_preserves_phase() {
        let curve = Curve {
            freq: Array1::from_vec(vec![100.0, 200.0]),
            spl: Array1::from_vec(vec![0.0, 10.0]),
            phase: Some(Array1::from_vec(vec![0.0, 90.0])),
            ..Default::default()
        };
        let freq_out = Array1::from_vec(vec![150.0]);
        let result = interpolate(&freq_out, &curve);
        assert!(result.phase.is_some());
        let phase = result.phase.unwrap();
        assert!((phase[0] - 45.0).abs() < 1e-12);
    }
}
