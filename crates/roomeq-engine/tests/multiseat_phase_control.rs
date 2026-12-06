//! Analytic control of the public coherent multi-seat response path.

use ndarray::Array1;
use roomeq_engine::multiseat::{
    MultiSeatMeasurements, MultiSeatOptimizationResult, compute_multiseat_combined_curves,
};
use roomeq_model::{Curve, MultiSeatStrategy};

fn curve(freq: &[f64], delay_ms: f64, wrapped: bool) -> Curve {
    let phase: Vec<f64> = freq
        .iter()
        .map(|f| {
            let value = -360.0 * f * delay_ms / 1000.0;
            if wrapped {
                (value + 180.0).rem_euclid(360.0) - 180.0
            } else {
                value
            }
        })
        .collect();
    Curve {
        freq: Array1::from_vec(freq.to_vec()),
        spl: Array1::zeros(freq.len()),
        phase: Some(Array1::from_vec(phase)),
        ..Default::default()
    }
}

fn result(delay: f64) -> MultiSeatOptimizationResult {
    MultiSeatOptimizationResult {
        gains: vec![0.0, 0.0],
        delays: vec![0.0, delay],
        polarities: vec![false, false],
        allpass_filters: vec![vec![], vec![]],
        strategy: MultiSeatStrategy::Average,
        objective_name: "control".into(),
        objective_before: 0.0,
        objective_after: 0.0,
        objective_improvement_db: 0.0,
        variance_before: 0.0,
        variance_after: 0.0,
        variance_improvement_db: 0.0,
        improvement_db: 0.0,
    }
}

fn run(delayed: Curve, output_delay: f64) -> Curve {
    let midpoint = (40.0_f64 * 80.0).sqrt();
    let main = curve(&[40.0, midpoint, 80.0], 0.0, false);
    let measurements = MultiSeatMeasurements::new(vec![
        vec![main.clone(), main],
        vec![delayed.clone(), delayed],
    ])
    .unwrap();
    compute_multiseat_combined_curves(&measurements, &result(output_delay), (40.0, 80.0), 48_000.0)
        .unwrap()
        .remove(0)
}

#[test]
fn sparse_wrapped_phase_and_shared_delay_control_against_dense_reference() {
    let midpoint = (40.0_f64 * 80.0).sqrt();
    let sparse = run(curve(&[40.0, 80.0], 10.0, true), 0.0);
    let residual = run(curve(&[40.0, 80.0], 0.0, true), 10.0);
    let dense_freq: Vec<f64> = (0..=400).map(|i| 40.0 + i as f64 * 0.1).collect();
    let dense = run(curve(&dense_freq, 10.0, true), 0.0);
    let sample = |response: &Curve| {
        let i = response
            .freq
            .iter()
            .position(|f| (f - midpoint).abs() < 1e-7)
            .unwrap();
        response.spl[i]
    };
    let index = sparse
        .freq
        .iter()
        .position(|f| (f - midpoint).abs() < 1e-7)
        .unwrap();
    let sum = num_complex::Complex64::from_polar(
        10.0_f64.powf(sparse.spl[index] / 20.0),
        sparse.phase.as_ref().unwrap()[index].to_radians(),
    );
    let delayed_phase = (sum - num_complex::Complex64::new(1.0, 0.0))
        .arg()
        .to_degrees();
    assert!((delayed_phase - (-360.0 * midpoint * 0.010).rem_euclid(360.0)).abs() < 1e-6);
    assert!((-360.0 * midpoint * 0.010 + 203.646_752_98).abs() < 1e-6);
    let analytic = 20.0
        * (2.0 * (std::f64::consts::PI * midpoint * 0.010).cos())
            .abs()
            .log10();
    assert!((sample(&residual) - analytic).abs() < 1e-9);
    assert!((sample(&dense) - analytic).abs() < 1e-3);
    assert!((sample(&sparse) - analytic).abs() < 1e-3);
    let null = |response: &Curve| {
        response.freq[response
            .spl
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0]
    };
    assert!((null(&dense) - 50.0).abs() < 0.11);
    assert!((null(&residual) - 50.0).abs() < 0.5);
    assert!((null(&sparse) - 50.0).abs() < 0.5);
}

#[test]
fn sparse_wrapped_takes_cannot_resolve_multiple_delay_interpretations() {
    let a = curve(&[40.0, 80.0], 10.0, true);
    let b = curve(&[40.0, 80.0], 35.0, true);
    for (x, y) in a
        .phase
        .as_ref()
        .unwrap()
        .iter()
        .zip(b.phase.as_ref().unwrap())
    {
        assert!((x - y).abs() < 1e-9);
    }
    let predicted_a = run(a, 0.0);
    let predicted_b = run(b, 0.0);
    assert!(
        predicted_a
            .spl
            .iter()
            .zip(predicted_b.spl.iter())
            .all(|(x, y)| (x - y).abs() < 1e-9)
    );
    let f = (40.0_f64 * 80.0).sqrt();
    let actual = |delay: f64| {
        20.0 * (2.0 * (std::f64::consts::PI * f * delay / 1000.0).cos())
            .abs()
            .log10()
    };
    assert!((actual(10.0) - actual(35.0)).abs() > 1.0);
}
