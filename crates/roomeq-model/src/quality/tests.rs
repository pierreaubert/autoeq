// End-to-end acoustic-quality regression tests.
use super::*;
use num_complex::Complex64;

#[test]
fn noisy_measurement_uses_configured_magnitude_rms_without_changing_phase() {
    let clean = vec![Complex64::from_polar(1.0, 0.7); 20_000];
    let noisy = perturb_transfer(&clean, MeasurementNoise::Noisy { rms_db: 3.0 }, 42);
    let errors_db: Vec<_> = noisy
        .iter()
        .map(|value| 20.0 * value.norm().log10())
        .collect();
    let rms =
        (errors_db.iter().map(|error| error * error).sum::<f64>() / errors_db.len() as f64).sqrt();
    assert!((rms - 3.0).abs() < 0.05, "observed RMS {rms}");
    assert!(noisy.iter().all(|value| (value.arg() - 0.7).abs() < 1e-12));
}

#[test]
fn percentile_uses_conventional_even_sample_median() {
    assert_eq!(metrics::percentile(vec![1.0, 9.0], 0.5), 5.0);
}

#[test]
fn acoustic_qa_pr_analytic_oracles_are_valid_and_self_consistent() {
    let thresholds = AcceptanceThresholds::default();
    let suite = analytic_oracle_suite();
    assert!(suite.len() >= 10);

    for oracle in suite {
        oracle.validate().unwrap();
        let response = oracle.expected_transfer.to_vec();
        let report = evaluate_oracle(
            &oracle,
            CandidateTransfer {
                transfer: &response,
                impulse: None,
            },
            &thresholds,
        )
        .unwrap();
        assert!(
            report.accepted,
            "oracle '{}' rejected its own ground truth: {:?}",
            oracle.name, report.violations
        );
    }
}

#[test]
fn acoustic_qa_pr_invalid_oracle_contracts_are_rejected() {
    let mut oracle = identity_oracle(log_frequency_grid(17, 20.0, 20_000.0));
    oracle.expected_transfer = ndarray::Array1::from(vec![Complex64::new(1.0, 0.0)]);
    assert!(oracle.validate().is_err());
}

#[test]
fn acoustic_qa_pr_non_finite_oracle_components_are_rejected() {
    let mut oracle = identity_oracle(log_frequency_grid(17, 20.0, 20_000.0));
    oracle.components = vec![ndarray::Array1::from_elem(
        oracle.frequencies_hz.len(),
        Complex64::new(f64::NAN, 0.0),
    )];

    assert!(oracle.validate().is_err());
}

