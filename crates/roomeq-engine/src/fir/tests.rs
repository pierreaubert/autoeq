#![allow(clippy::field_reassign_with_default)]

use crate::Curve;
use crate::eq::{EqResources, PreparedEqTarget};
use crate::gd_opt::GdAlignmentTarget;
use ndarray::Array1;
use roomeq_model::{FirConfig, OptimizerConfig};

#[path = "tests/create.rs"]
mod create;
#[path = "tests/generate.rs"]
mod generate;
#[path = "tests/helpers.rs"]
mod helpers;

use create::create_test_curve;
use generate::generate_fir_correction_prepared;
use generate::generate_fir_correction_with_gd_target_prepared;
use helpers::flat_target_like;
use helpers::prepared_fir_target_curve;

#[test]
fn kirkeby_excess_phase_is_not_extrapolated_beyond_measured_band() {
    let freq = Array1::logspace(10.0, 100.0_f64.log10(), 10_000.0_f64.log10(), 300);
    let measurement = Curve {
        spl: Array1::from_elem(freq.len(), 80.0),
        phase: Some(Array1::from_elem(freq.len(), 80.0)),
        freq,
        ..Default::default()
    };
    let target = measurement.clone();
    let config = OptimizerConfig {
        min_freq: 20.0,
        max_freq: 20_000.0,
        fir: Some(FirConfig {
            taps: 8192,
            phase: "kirkeby".into(),
            correct_excess_phase: true,
            phase_smoothing: 0.0,
            ..Default::default()
        }),
        ..Default::default()
    };
    let settings = super::FirDesignSettings::from_optimizer_config(&config).unwrap();
    let design = math_audio_iir_fir::FirDesignConfig {
        n_taps: 8192,
        sample_rate: 48_000.0,
        phase: crate::fir_design::FirPhase::Kirkeby,
        min_freq: 20.0,
        max_freq: 20_000.0,
        correct_excess_phase: true,
        phase_smoothing_octaves: 0.0,
        ..Default::default()
    };
    let taps =
        super::generate::generate_resolved_kirkeby(&measurement, &target, &settings, &design)
            .unwrap();
    for frequency in [30.0, 15_000.0] {
        let omega = std::f64::consts::TAU * frequency / 48_000.0;
        let (re, im) = taps
            .iter()
            .enumerate()
            .fold((0.0, 0.0), |(re, im), (i, tap)| {
                let angle = omega * (i as f64 - 4096.0);
                (re + tap * angle.cos(), im - tap * angle.sin())
            });
        assert!(
            im.atan2(re).abs() < 0.15,
            "{frequency} Hz unsupported phase: {} rad",
            im.atan2(re)
        );
    }
}

#[test]
fn excess_phase_fir_preserves_realized_magnitude_quality() {
    // A long acoustic arrival cannot be inverted inside a short FIR simply by
    // truncating its complex inverse. Magnitude correction must survive.
    let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 800);
    let measurement = Curve {
        spl: freq.mapv(|f| 80.0 + 10.0 * (-((f / 65.0).ln() / 0.35).powi(2)).exp()),
        phase: Some(freq.mapv(|f| -360.0 * f * 0.1)),
        freq,
        ..Default::default()
    };
    let target = flat_target_like(&measurement);
    let mut config = OptimizerConfig {
        min_freq: 20.0,
        max_freq: 200.0,
        fir: Some(FirConfig {
            taps: 4096,
            phase: "kirkeby".into(),
            correct_excess_phase: false,
            ..Default::default()
        }),
        ..Default::default()
    };
    let score = |coefficients: &[f64]| {
        let response =
            crate::response::compute_fir_complex_response(coefficients, &measurement.freq, 48000.0);
        let realized = crate::response::apply_complex_response(&measurement, &response);
        crate::group::target_error_score(&realized, &target, 20.0, 200.0)
    };
    let magnitude =
        generate_fir_correction_prepared(&measurement, &config, &target, 48000.0).unwrap();
    config.fir.as_mut().unwrap().correct_excess_phase = true;
    let phase = generate_fir_correction_prepared(&measurement, &config, &target, 48000.0).unwrap();
    assert!(
        score(&phase) <= score(&magnitude) + 0.05,
        "phase FIR RMS {} exceeds magnitude-only RMS {}",
        score(&phase),
        score(&magnitude)
    );
}

#[test]
fn feasible_excess_phase_fir_is_not_replaced_by_magnitude_only() {
    let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 800);
    let measurement = Curve {
        spl: Array1::from_elem(freq.len(), 80.0),
        phase: Some(freq.mapv(|f| -360.0 * f * 0.001)),
        freq,
        ..Default::default()
    };
    let target = flat_target_like(&measurement);
    let mut config = OptimizerConfig {
        min_freq: 20.0,
        max_freq: 20000.0,
        fir: Some(FirConfig {
            taps: 4096,
            phase: "kirkeby".into(),
            correct_excess_phase: true,
            phase_smoothing: 0.0,
            ..Default::default()
        }),
        ..Default::default()
    };
    let phase = generate_fir_correction_prepared(&measurement, &config, &target, 48000.0).unwrap();
    config.fir.as_mut().unwrap().correct_excess_phase = false;
    let magnitude =
        generate_fir_correction_prepared(&measurement, &config, &target, 48000.0).unwrap();
    let peak = |h: &[f64]| {
        h.iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0
    };
    assert_eq!(
        peak(&magnitude) - peak(&phase),
        48,
        "a feasible 1 ms phase advance must be retained"
    );
}

#[test]
fn phase_linear_gd_target_applies_polarity_without_delay() {
    let measurement = create_test_curve(
        &[20.0, 100.0, 1_000.0, 10_000.0, 20_000.0],
        &[80.0, 80.0, 80.0, 80.0, 80.0],
    );
    let target = flat_target_like(&measurement);
    let config = OptimizerConfig {
        min_freq: 20.0,
        max_freq: 20_000.0,
        fir: Some(FirConfig {
            taps: 255,
            ..FirConfig::default()
        }),
        ..OptimizerConfig::default()
    };
    let ordinary = generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0)
        .expect("ordinary FIR design should succeed");
    let gd_target = GdAlignmentTarget {
        per_channel_delay_ms: vec![0.0],
        per_channel_polarity_inverted: vec![true],
        sum_gd_reference_ms: vec![0.0; measurement.freq.len()],
        freq: measurement.freq.clone(),
    };
    let inverted = generate_fir_correction_with_gd_target_prepared(
        &measurement,
        &config,
        &target,
        48_000.0,
        Some(&gd_target),
        0,
    )
    .expect("GD-targeted FIR design should succeed");
    assert_eq!(ordinary.len(), inverted.len());
    for (expected, actual) in ordinary.iter().zip(inverted.iter()) {
        assert!((actual + expected).abs() < 1e-10);
    }
}

#[test]
fn predefined_fir_target_uses_measurement_absolute_level() {
    let measurement = create_test_curve(
        &[20.0, 100.0, 1_000.0, 10_000.0, 20_000.0],
        &[76.0, 80.0, 84.0, 82.0, 78.0],
    );
    let config = OptimizerConfig {
        min_freq: 20.0,
        max_freq: 20_000.0,
        ..OptimizerConfig::default()
    };
    let resources = EqResources {
        target: Some(PreparedEqTarget::Predefined("flat".to_string())),
        impulse_response: None,
        ..Default::default()
    };

    let target = prepared_fir_target_curve(&measurement, &config, &resources);
    let measurement_mean = crate::analysis::response_metrics::mean_response_in_range(
        &measurement,
        config.min_freq,
        config.max_freq,
    );
    let target_mean = crate::analysis::response_metrics::mean_response_in_range(
        &target,
        config.min_freq,
        config.max_freq,
    );
    assert!((measurement_mean - target_mean).abs() < 1e-12);
    assert!(target.spl.iter().all(|level| *level > 70.0));
}

