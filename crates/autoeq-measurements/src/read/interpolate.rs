use crate::{Curve, MeasurementRecord, ProvenanceError};
use ndarray::Array1;
use serde_json::json;
use std::collections::BTreeMap;

pub use autoeq_core::create_log_frequency_grid;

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
}
