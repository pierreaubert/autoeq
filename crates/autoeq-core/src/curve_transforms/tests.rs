
use super::interpolate::interpolate;
use super::interpolate::interpolate_log_space;
use super::helpers::mean_over_log_frequency;
use super::psychoacoustic_smoothing_config::PsychoacousticSmoothingConfig;
use super::smooth::smooth_one_over_n_octave;
use super::smooth::smooth_psychoacoustic;
use crate::Curve;
use ndarray::Array1;

fn curve(frequencies: Vec<f64>, spl: Vec<f64>) -> Curve {
    Curve {
        freq: Array1::from_vec(frequencies),
        spl: Array1::from_vec(spl),
        ..Default::default()
    }
}

#[test]
fn log_interpolation_handles_dc_and_unwraps_phase() {
    let mut input = curve(vec![0.0, 100.0], vec![0.0, 100.0]);
    input.phase = Some(Array1::from_vec(vec![170.0, -170.0]));
    let output = interpolate_log_space(&Array1::from_vec(vec![0.0, 50.0, 100.0]), &input);
    assert_eq!(output.spl.to_vec(), vec![0.0, 50.0, 100.0]);
    assert_eq!(output.phase.unwrap().to_vec(), vec![170.0, 180.0, 190.0]);
}

#[test]
fn normalization_is_invariant_to_samples_on_log_linear_segments() {
    let sparse = curve(vec![100.0, 200.0, 400.0], vec![0.0, 10.0, 0.0]);
    let dense_frequencies = vec![100.0, 150.0, 200.0, 300.0, 400.0];
    let dense_values = dense_frequencies
        .iter()
        .map(|&frequency| {
            if frequency <= 200.0 {
                10.0 * (frequency / 100.0_f64).ln() / 2.0_f64.ln()
            } else {
                10.0 * (1.0 - (frequency / 200.0_f64).ln() / 2.0_f64.ln())
            }
        })
        .collect();
    let dense = curve(dense_frequencies, dense_values);
    let sparse_mean = mean_over_log_frequency(&sparse.freq, &sparse.spl, 100.0, 400.0).unwrap();
    let dense_mean = mean_over_log_frequency(&dense.freq, &dense.spl, 100.0, 400.0).unwrap();
    assert!((sparse_mean - dense_mean).abs() < 1e-12);
}

#[test]
fn linear_interpolation_preserves_coherence_and_noise_floor() {
    let mut input = curve(vec![100.0, 200.0, 400.0], vec![0.0, 10.0, 0.0]);
    input.phase = Some(Array1::from_vec(vec![10.0, 20.0, 30.0]));
    input.coherence = Some(Array1::from_vec(vec![0.1, 0.2, 0.3]));
    input.noise_floor_db = Some(Array1::from_vec(vec![20.0, 20.0, 20.0]));
    input.min_phase = Some(Array1::from_vec(vec![1.0, 2.0, 3.0]));

    // Identity grid: a same-grid resample must be a metadata round trip.
    let identity = interpolate(&input.freq.clone(), &input);
    assert_eq!(identity.coherence, input.coherence);
    assert_eq!(identity.noise_floor_db, input.noise_floor_db);
    assert!(
        identity.min_phase.is_none(),
        "derived caches are invalidated"
    );

    // Nonuniform grid with a low-coherence bin: evidence rides along,
    // and bins outside the measured support are not upgraded.
    let output = interpolate(&Array1::from_vec(vec![50.0, 150.0, 300.0, 800.0]), &input);
    let coherence = output.coherence.expect("coherence preserved");
    assert_eq!(coherence[0], 0.0, "below support: no evidence");
    assert!((coherence[1] - 0.15).abs() < 1e-12);
    assert!((coherence[2] - 0.25).abs() < 1e-12);
    assert_eq!(coherence[3], 0.0, "above support: no evidence");
    assert_eq!(
        output
            .noise_floor_db
            .expect("noise floor preserved")
            .to_vec(),
        vec![20.0, 20.0, 20.0, 20.0]
    );
}

#[test]
fn log_interpolation_does_not_extrapolate_coherence_evidence() {
    let mut input = curve(vec![100.0, 200.0, 400.0], vec![0.0, 10.0, 0.0]);
    input.coherence = Some(Array1::from_vec(vec![0.1, 0.2, 0.3]));
    input.noise_floor_db = Some(Array1::from_vec(vec![20.0, 20.0, 20.0]));
    let identity = interpolate_log_space(&input.freq.clone(), &input);
    assert_eq!(identity.coherence, input.coherence);
    assert_eq!(identity.noise_floor_db, input.noise_floor_db);
    let wide = interpolate_log_space(&Array1::from_vec(vec![50.0, 200.0, 800.0]), &input);
    let coherence = wide.coherence.expect("coherence preserved");
    assert_eq!(coherence[0], 0.0);
    assert!((coherence[1] - 0.2).abs() < 1e-12);
    assert_eq!(coherence[2], 0.0);
}

#[test]
fn magnitude_smoothing_preserves_measured_metadata() {
    let mut input = curve(vec![100.0, 200.0, 400.0], vec![0.0, 10.0, 0.0]);
    input.phase = Some(Array1::from_vec(vec![10.0, 20.0, 30.0]));
    input.coherence = Some(Array1::from_vec(vec![0.8, 0.9, 0.95]));
    input.min_phase = Some(Array1::from_vec(vec![1.0, 2.0, 3.0]));
    for output in [
        smooth_one_over_n_octave(&input, 1),
        smooth_psychoacoustic(&input, &PsychoacousticSmoothingConfig::default()),
    ] {
        assert_eq!(output.phase, input.phase);
        assert_eq!(output.coherence, input.coherence);
        assert!(output.min_phase.is_none());
    }
}
