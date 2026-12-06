#![allow(clippy::field_reassign_with_default)]


use crate::Curve;
use crate::eq::{EqResources, PreparedEqTarget};
use crate::gd_opt::GdAlignmentTarget;
#[cfg(test)]
pub use math_audio_iir_fir::{WindowType, generate_window};
use ndarray::Array1;
use roomeq_model::{FirConfig, OptimizerConfig, PreRingingSerdeConfig};

#[path = "tests/create.rs"]
mod create;
#[path = "tests/generate.rs"]
mod generate;
#[path = "tests/helpers.rs"]
mod helpers;

use create::create_test_curve;
use generate::generate_fir_correction_prepared;
use generate::generate_fir_correction_with_gd_target_prepared;
use helpers::design_settings;
use helpers::fir_response_db;
use helpers::flat_target_like;
use helpers::kirkeby_config;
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

#[test]
fn prepared_fir_rejects_unaligned_target_before_boost_capping() {
    let measurement = create_test_curve(&[20.0, 100.0, 1000.0], &[80.0, 70.0, 80.0]);
    for phase in ["linear", "minimum", "kirkeby"] {
        for cap in [None, Some(3.0)] {
            let mut config = kirkeby_config(cap);
            config.fir.as_mut().unwrap().phase = phase.into();
            for target in [
                create_test_curve(&[20.0, 200.0, 1000.0], &[80.0, 80.0, 80.0]),
                create_test_curve(&[20.0, 1000.0], &[80.0, 80.0]),
                create_test_curve(&[20.0, 100.0, 1000.0], &[80.0, 80.0]),
            ] {
                let error =
                    generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0)
                        .expect_err(
                            "prepared target grid must be aligned before coefficient design",
                        );
                assert!(
                    error.to_string().contains("measurement frequency grid"),
                    "{error}"
                );
            }
        }
    }
}

#[test]
fn fir_max_boost_db_clamps_correction_boost() {
    // A broad level mismatch has no local null; it isolates the global cap.
    let freqs: Vec<f64> = (0..200)
        .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 199.0))
        .collect();
    let spl = vec![55.0; freqs.len()];
    let measurement = create_test_curve(&freqs, &spl);
    let target = create_test_curve(&freqs, &vec![80.0; freqs.len()]);

    let uncapped =
        generate_fir_correction_prepared(&measurement, &kirkeby_config(None), &target, 48_000.0)
            .expect("uncapped FIR design should succeed");
    let uncapped_boost = fir_response_db(&uncapped, 100.0, 48_000.0);
    assert!(
        uncapped_boost > 12.0,
        "uncapped broad-level design should exceed 12 dB, got {uncapped_boost:.2} dB"
    );

    let capped = generate_fir_correction_prepared(
        &measurement,
        &kirkeby_config(Some(12.0)),
        &target,
        48_000.0,
    )
    .expect("capped FIR design should succeed");
    let capped_boost = fir_response_db(&capped, 100.0, 48_000.0);
    assert!(
        capped_boost <= 14.0,
        "capped design should not exceed the 12 dB boost limit (with FIR smoothing margin), got {capped_boost:.2} dB"
    );
    assert!(
        capped_boost < uncapped_boost,
        "capped boost ({capped_boost:.2} dB) should be below uncapped ({uncapped_boost:.2} dB)"
    );
}

#[test]
fn test_hann_window_endpoints() {
    let window = generate_window(128, WindowType::Hann, 0.0);
    // Hann should be 0 at endpoints
    assert!(window[0] < 0.01);
    assert!(window[127] < 0.01);
    // Maximum should be at center
    assert!(window[64] > 0.99);
}

#[test]
fn test_hamming_window_endpoints() {
    let window = generate_window(128, WindowType::Hamming, 0.0);
    // Hamming has non-zero endpoints (~0.08)
    assert!(window[0] > 0.07 && window[0] < 0.09);
    // Maximum at center
    assert!(window[64] > 0.99);
}

#[test]
fn test_blackman_window_endpoints() {
    let window = generate_window(128, WindowType::Blackman, 0.0);
    // Blackman should be very close to 0 at endpoints
    assert!(window[0] < 0.01);
    // Maximum at center
    assert!(window[64] > 0.99);
}

#[test]
fn test_rectangular_window() {
    let window = generate_window(10, WindowType::Rectangular, 0.0);
    assert_eq!(window.len(), 10);
    for w in window {
        assert_eq!(w, 1.0);
    }
}

#[test]
fn test_generate_fir_correction_basic() {
    let measurement = create_test_curve(
        &[20.0, 100.0, 500.0, 1000.0, 5000.0, 20000.0],
        &[78.0, 82.0, 80.0, 79.0, 75.0, 70.0],
    );

    let mut config = OptimizerConfig::default();
    config.fir = Some(FirConfig {
        placement: Default::default(),
        taps: 1024,
        phase: "linear".to_string(),
        correct_excess_phase: false,
        phase_smoothing: 0.167,
        pre_ringing: None,
        max_boost_db: None,
    });
    config.min_freq = 50.0;
    config.max_freq = 2000.0;

    let result = generate_fir_correction_prepared(
        &measurement,
        &config,
        &flat_target_like(&measurement),
        48000.0,
    );

    assert!(
        result.is_ok(),
        "FIR correction should succeed: {:?}",
        result.err()
    );
    let coeffs = result.unwrap();
    assert_eq!(coeffs.len(), 1024);
}

#[test]
fn explicit_correction_band_keeps_fir_outside_band_unshaped() {
    let measurement = create_test_curve(
        &[20.0, 40.0, 100.0, 1_000.0, 16_000.0, 20_000.0],
        &[70.0, 80.0, 80.0, 80.0, 80.0, 70.0],
    );
    let mut config = OptimizerConfig::default();
    config.min_freq = 20.0;
    config.max_freq = 20_000.0;
    config.correction_band = Some(roomeq_model::CorrectionBandPolicy {
        min_hz: 40.0,
        max_hz: 16_000.0,
        allow_natural_rolloff: true,
    });
    config.fir = Some(FirConfig {
        taps: 1024,
        phase: "linear".to_string(),
        ..FirConfig::default()
    });

    let coeffs = generate_fir_correction_prepared(
        &measurement,
        &config,
        &flat_target_like(&measurement),
        48_000.0,
    )
    .expect("bounded FIR design should succeed");
    let low_response = fir_response_db(&coeffs, 20.0, 48_000.0);
    let high_response = fir_response_db(&coeffs, 20_000.0, 48_000.0);
    assert!(
        low_response.abs() < 1.5,
        "natural low-frequency response must not be inverted: {low_response:.2} dB"
    );
    assert!(
        high_response.abs() < 1.5,
        "natural high-frequency response must not be inverted: {high_response:.2} dB"
    );
}

#[test]
fn kirkeby_path_forwards_the_configured_pre_ringing_policy() {
    // Dense ORIGINAL support isolates pre-ringing forwarding; six sparse
    // points do not warrant a full correction feature inside this bass band.
    let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 256);
    let measurement = Curve {
        spl: Array1::from_iter(
            freq.iter()
                .map(|frequency| 75.0 + 7.0 * (-((frequency / 100.0).log2() / 0.7).powi(2)).exp()),
        ),
        freq: freq.clone(),
        ..Curve::default()
    };
    let target = Curve {
        spl: Array1::from_elem(freq.len(), 80.0),
        freq,
        ..Curve::default()
    };
    let policy = PreRingingSerdeConfig {
        threshold_db: -40.0,
        max_time_s: 0.0,
    };
    let config = OptimizerConfig {
        min_freq: 20.0,
        max_freq: 1_000.0,
        fir: Some(FirConfig {
            taps: 2_048,
            phase: "kirkeby".to_string(),
            correct_excess_phase: false,
            phase_smoothing: 0.0,
            pre_ringing: Some(policy.clone()),
            ..FirConfig::default()
        }),
        ..OptimizerConfig::default()
    };

    let actual = generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0)
        .expect("Kirkeby correction");
    // Isolate policy forwarding on the actual bandwidth-constrained proposal.
    let correction = autoeq_core::curve_transforms::smooth_correction_to_resolution(
        &measurement,
        &(&target.spl - &measurement.spl),
        1.0 / config.smooth_n as f64,
        [config.min_freq, config.max_freq],
    )
    .unwrap();
    let target = Curve {
        spl: &measurement.spl + &correction,
        ..target
    };
    let design = math_audio_iir_fir::FirDesignConfig {
        n_taps: 2_048,
        sample_rate: 48_000.0,
        phase: math_audio_iir_fir::FirPhase::Kirkeby,
        min_freq: 20.0,
        max_freq: 1_000.0,
        correct_excess_phase: false,
        phase_smoothing_octaves: 0.0,
        pre_ringing: Some(math_audio_iir_fir::PreRingingConfig {
            threshold_db: policy.threshold_db,
            max_time_s: policy.max_time_s,
        }),
        ..Default::default()
    };
    let expected = super::generate::generate_resolved_kirkeby(
        &measurement,
        &target,
        &design_settings(&config),
        &design,
    )
    .unwrap();
    let without_policy = super::generate::generate_resolved_kirkeby(
        &measurement,
        &target,
        &design_settings(&config),
        &math_audio_iir_fir::FirDesignConfig {
            pre_ringing: None,
            ..design
        },
    )
    .unwrap();

    assert_eq!(actual, expected);
    let policy_effect = actual
        .iter()
        .zip(without_policy.iter())
        .map(|(left, right)| (left - right).abs())
        .sum::<f64>();
    let main_tap = without_policy
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
        .map(|(index, _)| index)
        .unwrap();
    assert!(
        policy_effect > 1e-6,
        "pre-ringing policy must affect the delivered FIR (main tap {main_tap}, pre-energy {}, post-energy {}, main {})",
        without_policy[..main_tap]
            .iter()
            .map(|sample| sample * sample)
            .sum::<f64>(),
        without_policy[main_tap + 1..]
            .iter()
            .map(|sample| sample * sample)
            .sum::<f64>(),
        without_policy[main_tap]
    );
}

#[test]
fn test_generate_fir_correction_kirkeby_mode() {
    let measurement = create_test_curve(
        &[20.0, 100.0, 500.0, 1000.0, 5000.0, 20000.0],
        &[78.0, 82.0, 80.0, 79.0, 75.0, 70.0],
    );

    let mut config = OptimizerConfig::default();
    config.fir = Some(FirConfig {
        placement: Default::default(),
        taps: 2048,
        phase: "kirkeby".to_string(),
        correct_excess_phase: false,
        phase_smoothing: 0.167,
        pre_ringing: None,
        max_boost_db: None,
    });
    config.min_freq = 20.0;
    config.max_freq = 500.0;

    let result = generate_fir_correction_prepared(
        &measurement,
        &config,
        &flat_target_like(&measurement),
        48000.0,
    );

    assert!(result.is_ok(), "Kirkeby FIR correction should succeed");
    let coeffs = result.unwrap();
    assert_eq!(coeffs.len(), 2048);
}

#[test]
fn prepared_fir_rejects_invalid_inputs_before_numerical_design() {
    let measurement = create_test_curve(&[20.0, 1000.0, 20000.0], &[80.0; 3]);
    for phase in ["linear", "minimum", "kirkeby"] {
        for mutation in 0..11 {
            let mut measurement = measurement.clone();
            let mut target = flat_target_like(&measurement);
            let mut config = OptimizerConfig {
                min_freq: 20.0,
                max_freq: 20_000.0,
                fir: Some(FirConfig {
                    taps: 64,
                    phase: phase.into(),
                    ..FirConfig::default()
                }),
                ..OptimizerConfig::default()
            };
            let mut sample_rate = 48_000.0;
            match mutation {
                0 => sample_rate = f64::NAN,
                1 => config.fir.as_mut().unwrap().taps = 0,
                2 => config.fir.as_mut().unwrap().taps = crate::fir_design::MAX_CHECKED_TAPS + 1,
                3 => {
                    measurement.freq[1] = 20.0;
                    target.freq = measurement.freq.clone();
                }
                4 => measurement.spl[1] = f64::INFINITY,
                5 => target.spl[1] = f64::NAN,
                6 => config.max_freq = 30_000.0,
                7 => config.fir.as_mut().unwrap().max_boost_db = Some(f64::NAN),
                8 => config.fir.as_mut().unwrap().phase_smoothing = -1.0,
                9 => {
                    config.fir.as_mut().unwrap().pre_ringing = Some(PreRingingSerdeConfig {
                        threshold_db: -30.0,
                        max_time_s: f64::NAN,
                    })
                }
                _ => target.phase = Some(ndarray::array![0.0]),
            }
            assert!(
                generate_fir_correction_prepared(&measurement, &config, &target, sample_rate)
                    .is_err(),
                "{phase} accepted invalid input case {mutation}"
            );
        }
    }
}

#[test]
fn prepared_magnitude_fir_refuses_nonfinite_realized_coefficients() {
    let measurement = create_test_curve(&[20.0, 1000.0, 20000.0], &[80.0; 3]);
    let mut target = flat_target_like(&measurement);
    target.spl.fill(1_000_000.0);
    let config = OptimizerConfig {
        fir: Some(FirConfig {
            taps: 64,
            phase: "linear".into(),
            ..FirConfig::default()
        }),
        ..OptimizerConfig::default()
    };
    let error =
        generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0).unwrap_err();
    assert!(
        error.to_string().contains("nonfinite coefficients"),
        "{error}"
    );
}

#[test]
fn prepared_kirkeby_excess_phase_without_data_falls_back_to_magnitude_only() {
    let measurement = create_test_curve(&[20.0, 1000.0, 20000.0], &[80.0; 3]);
    let target = flat_target_like(&measurement);
    let run = |correct_excess_phase: bool| {
        let config = OptimizerConfig {
            fir: Some(FirConfig {
                taps: 64,
                phase: "kirkeby".into(),
                correct_excess_phase,
                ..FirConfig::default()
            }),
            ..OptimizerConfig::default()
        };
        generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0)
            .expect("missing phase must fall back to magnitude-only")
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn test_fir_config_missing_returns_error() {
    let measurement = create_test_curve(&[20.0, 1000.0, 20000.0], &[80.0, 80.0, 80.0]);

    let config = OptimizerConfig::default(); // fir is None by default

    let result = generate_fir_correction_prepared(
        &measurement,
        &config,
        &flat_target_like(&measurement),
        48000.0,
    );

    assert!(result.is_err(), "Should error when FIR config is missing");
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("FIR configuration missing"),
        "Error should mention missing FIR config"
    );
}

#[test]
fn test_invalid_phase_type_returns_error() {
    let measurement = create_test_curve(&[20.0, 1000.0, 20000.0], &[80.0, 80.0, 80.0]);

    let mut config = OptimizerConfig::default();
    config.fir = Some(FirConfig {
        placement: Default::default(),
        taps: 1024,
        phase: "invalid_phase_type".to_string(),
        correct_excess_phase: false,
        phase_smoothing: 0.167,
        pre_ringing: None,
        max_boost_db: None,
    });

    let result = generate_fir_correction_prepared(
        &measurement,
        &config,
        &flat_target_like(&measurement),
        48000.0,
    );

    assert!(result.is_err(), "Should error on invalid phase type");
    let err = result.unwrap_err();
    assert!(
        err.to_string().contains("Unknown FIR phase type"),
        "Error should mention unknown phase type"
    );
}

#[test]
fn minimum_phase_flat_correction_keeps_leading_impulse() {
    // A causal minimum-phase impulse begins at tap zero. A symmetric window
    // (e.g. default Blackman) is zero at tap zero and would erase the leading
    // energy, so minimum-phase designs must not be windowed.
    let freqs: Vec<f64> = (0..100)
        .map(|i| 20.0 * (1000.0_f64).powf(i as f64 / 99.0))
        .collect();
    let measurement = create_test_curve(&freqs, &vec![80.0; 100]);
    let target = flat_target_like(&measurement);

    let mut config = OptimizerConfig::default();
    config.fir = Some(FirConfig {
        placement: Default::default(),
        taps: 256,
        phase: "minimum".to_string(),
        correct_excess_phase: false,
        phase_smoothing: 0.167,
        pre_ringing: None,
        max_boost_db: None,
    });
    config.min_freq = 20.0;
    config.max_freq = 20_000.0;

    let coeffs = generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0)
        .expect("minimum-phase FIR design should succeed");

    assert_eq!(coeffs.len(), 256);
    assert!(
        (coeffs[0] - 1.0).abs() < 1e-6,
        "minimum-phase flat correction should start with a unit impulse, got {}",
        coeffs[0]
    );
    let tail_energy: f64 = coeffs[1..].iter().map(|value| value * value).sum();
    assert!(
        tail_energy < 1e-12,
        "unexpected tail energy after tap zero: {tail_energy}"
    );
}

#[test]
fn gd_delay_preserves_leading_impulse_magnitude() {
    // F02: a 0.5-sample delay of a leading identity tap must preserve gain.
    let sample_rate = 48_000.0;
    let mut identity = vec![0.0; 64];
    identity[0] = 1.0;
    let shifted =
        crate::fir::apply::apply_gd_delay_to_fir_coefficients(&identity, 0.5 / 48.0, sample_rate);
    for frequency in [100.0, 1_000.0, 10_000.0, 15_000.0, 20_000.0] {
        let freqs = Array1::from(vec![frequency]);
        let response = crate::response::compute_fir_complex_response(&shifted, &freqs, sample_rate);
        let magnitude_db = 20.0 * response[0].norm().log10();
        assert!(
            magnitude_db.abs() < super::GD_DELAY_MAGNITUDE_TOLERANCE_DB,
            "0.5-sample delay changed gain by {magnitude_db:.3} dB at {frequency} Hz"
        );
    }
}

#[test]
fn gd_delay_extends_support_instead_of_silence() {
    // F02: a 2 ms shift of a 64-tap filter must extend support, not erase it.
    let sample_rate = 48_000.0;
    let mut identity = vec![0.0; 64];
    identity[0] = 1.0;
    let shifted =
        crate::fir::apply::apply_gd_delay_to_fir_coefficients(&identity, 2.0, sample_rate);
    assert!(
        shifted.len() > 64,
        "large delay should extend support, kept len {}",
        shifted.len()
    );
    let freqs = Array1::from(vec![100.0, 1_000.0]);
    let response = crate::response::compute_fir_complex_response(&shifted, &freqs, sample_rate);
    for (index, value) in response.iter().enumerate() {
        let magnitude_db = 20.0 * value.norm().log10();
        assert!(
            magnitude_db.abs() < 1.0,
            "extended delay changed gain by {magnitude_db:.3} dB at bin {index}"
        );
    }
}

#[test]
fn causal_gd_delay_matches_dense_complex_transfer_at_supported_rates() {
    use super::{gd_delay_padding_samples, realize_gd_fir_delay};
    use num_complex::Complex64;
    for sample_rate in [44_100.0, 48_000.0, 88_200.0, 96_000.0] {
        let shifts = [-3.75, -0.5, 0.0, 0.1, 0.25, 0.5, 0.9, 4.125, 96.0];
        let delays: Vec<_> = shifts.iter().map(|s| s * 1000.0 / sample_rate).collect();
        let padding = gd_delay_padding_samples(&delays, sample_rate);
        let frequencies = Array1::linspace(
            0.0,
            sample_rate * super::GD_DELAY_MAX_NORMALIZED_FREQUENCY,
            1025,
        );
        for (shift, delay) in shifts.iter().zip(delays) {
            for position in [0, 31, 63] {
                let mut input = vec![0.0; 64];
                input[position] = 1.0;
                let realized = realize_gd_fir_delay(&input, delay, sample_rate, padding).unwrap();
                assert_eq!(realized.common_padding_samples, padding);
                assert!(
                    (realized.effective_delay_ms - (shift + padding as f64) * 1000.0 / sample_rate)
                        .abs()
                        < 1e-10
                );
                let response = crate::response::compute_fir_complex_response(
                    &realized.coefficients,
                    &frequencies,
                    sample_rate,
                );
                for (f, actual) in frequencies.iter().zip(response) {
                    let phase = -2.0 * std::f64::consts::PI * f / sample_rate
                        * (position as f64 + shift + padding as f64);
                    let expected = Complex64::from_polar(1.0, phase);
                    let error = actual / expected;
                    assert!(
                        (20.0 * error.norm().log10()).abs()
                            < super::GD_DELAY_MAGNITUDE_TOLERANCE_DB,
                        "{sample_rate} Hz, shift {shift}, position {position}, f={f}: {error}"
                    );
                    assert!(
                        error.arg().abs() < 0.001,
                        "delay phase error: {error} at {f}"
                    );
                }
            }
        }
    }
}

#[test]
fn gd_advance_requires_causal_support_instead_of_cropping_leading_energy() {
    let input = [1.0, -0.25, 0.5];
    assert!(super::realize_gd_fir_delay(&input, -0.5 / 48.0, 48_000.0, 0).is_err());
    let padding = super::gd_delay_padding_samples(&[-0.5 / 48.0], 48_000.0);
    let shifted = super::realize_gd_fir_delay(&input, -0.5 / 48.0, 48_000.0, padding).unwrap();
    assert!((shifted.coefficients.iter().sum::<f64>() - input.iter().sum::<f64>()).abs() < 1e-12);
}

#[test]
fn excess_phase_collapse_falls_back_to_magnitude_correction() {
    let frequencies = Array1::logspace(10.0, f64::log10(20.0), f64::log10(20_000.0), 256);
    let spl = frequencies
        .iter()
        .map(|frequency| 80.0 + 4.0 * (frequency / 1_000.0).log10().sin())
        .collect::<Array1<_>>();
    let phase = frequencies
        .iter()
        .map(|frequency| {
            let unwrapped = -360.0 * frequency * 0.100;
            (unwrapped + 180.0).rem_euclid(360.0) - 180.0
        })
        .collect::<Array1<_>>();
    let measurement = Curve {
        freq: frequencies.clone(),
        spl,
        phase: Some(phase),
        ..Curve::default()
    };
    let target = Curve {
        freq: frequencies,
        spl: Array1::from_elem(256, 80.0),
        phase: None,
        ..Curve::default()
    };
    let mut config = kirkeby_config(None);
    config.fir.as_mut().unwrap().taps = 4_096;
    config.fir.as_mut().unwrap().correct_excess_phase = true;

    // Inject the failed-design result explicitly: upstream no longer collapses
    // for this fixture, but the recovery boundary must remain covered.
    let mut collapsed = vec![0.0; 4_096];
    collapsed[2_048] = 1.0;
    let mut retried = false;
    let coefficients = super::generate::recover_excess_phase_identity(collapsed, true, 1.0, || {
        retried = true;
        crate::fir_design::generate_kirkeby_correction_with_smoothing_and_pre_ringing(
            &measurement,
            &target,
            48_000.0,
            4_096,
            config.min_freq,
            config.max_freq,
            false,
            0.167,
            None,
        )
    });
    assert!(
        retried,
        "identity collapse must invoke magnitude-only recovery"
    );
    let published = generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0)
        .expect("published excess-phase design must retain magnitude correction");
    assert!(published.iter().all(|coefficient| coefficient.is_finite()));
    assert!(fir_response_db(&published, 100.0, 48_000.0).abs() > 0.1);
    let peak_index = coefficients
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
        .map(|(index, _)| index)
        .unwrap();
    let off_peak = coefficients
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != peak_index)
        .map(|(_, coefficient)| coefficient.abs())
        .reduce(f64::max)
        .unwrap_or(0.0);

    assert!(off_peak > 1.0e-4, "fallback FIR remained identity-like");
    assert!(fir_response_db(&coefficients, 100.0, 48_000.0).abs() > 0.1);
}

#[test]
fn excess_phase_recovery_preserves_valid_or_unrequested_designs() {
    for (coefficients, enabled, rms) in [
        (vec![0.0, 1.0, 0.0], false, 1.0),
        (vec![0.0, 1.0, 0.0], true, 0.1),
        (vec![0.5, 0.25, -0.1], true, 1.0),
    ] {
        let expected = coefficients.clone();
        let actual =
            super::generate::recover_excess_phase_identity(coefficients, enabled, rms, || {
                panic!("valid or unrequested correction must not invoke fallback")
            });
        assert_eq!(actual, expected);
    }
}

#[test]
fn kirkeby_magnitude_projection_preserves_phase_and_refuses_callback_errors() {
    let frequencies = [20.0, 100.0, 1_000.0, 20_000.0];
    let measured = [0.0; 4];
    let phase = [-10.0, -50.0, -500.0, -10_000.0];
    let design = math_audio_iir_fir::FirDesignConfig {
        n_taps: 2_048,
        sample_rate: 48_000.0,
        min_freq: 20.0,
        max_freq: 1_000.0,
        correct_excess_phase: true,
        phase_smoothing_octaves: 0.0,
        pre_ringing: None,
        ..Default::default()
    };
    let mut context = math_audio_iir_fir::FirDesignContext::new();
    let original = context.generate_kirkeby_correction(
        &frequencies,
        &measured,
        Some(&phase),
        &measured,
        &design,
    );
    let mut context = math_audio_iir_fir::FirDesignContext::new();
    let unchanged = context
        .generate_kirkeby_correction_with_magnitude_projection(
            &frequencies,
            &measured,
            Some(&phase),
            &measured,
            &design,
            |freq, db| -> Result<(), &'static str> {
                assert_eq!(freq.len(), db.len());
                let index = freq.iter().position(|f| *f >= 100.0).unwrap();
                let beta = 1.0 / (2.0 * 10.0_f64.powf(15.0 / 20.0));
                let regularized = 20.0 * (1.0 / (1.0 + beta * beta)).log10();
                assert!((db[index] - regularized).abs() < 1e-12);
                Ok(())
            },
        )
        .unwrap();
    // Generic callback monomorphization can change floating-point scheduling;
    // retain a roundoff bound, far below any physical response tolerance.
    for (before, after) in original.iter().zip(&unchanged) {
        assert!((before - after).abs() <= 4.0 * f64::EPSILON);
    }
    let mut context = math_audio_iir_fir::FirDesignContext::new();
    let doubled = context
        .generate_kirkeby_correction_with_magnitude_projection(
            &frequencies,
            &measured,
            Some(&phase),
            &measured,
            &design,
            |_, db| -> Result<(), &'static str> {
                for value in db {
                    *value += 20.0 * 2.0_f64.log10();
                }
                Ok(())
            },
        )
        .unwrap();
    // Scaling the whole complex spectrum changes amplitude alone; every
    // time-domain sample retains the phase-dependent impulse shape.
    for (before, after) in original.iter().zip(&doubled) {
        assert!((2.0 * before - after).abs() < 1e-12);
    }
    let rejected = context.generate_kirkeby_correction_with_magnitude_projection(
        &frequencies,
        &measured,
        Some(&phase),
        &measured,
        &design,
        |_, _| -> Result<(), &'static str> { Err("unsupported acquisition") },
    );
    assert_eq!(rejected.unwrap_err(), "unsupported acquisition");
    assert_eq!(
        original,
        math_audio_iir_fir::FirDesignContext::new().generate_kirkeby_correction(
            &frequencies,
            &measured,
            Some(&phase),
            &measured,
            &design,
        )
    );
}

#[test]
fn single_fir_null_protection_survives_resolution_projection_and_realization() {
    let freqs: Vec<_> = (0..400)
        .map(|i| 20.0 * 1000.0_f64.powf(i as f64 / 399.0))
        .collect();
    let spl: Vec<_> = freqs
        .iter()
        .map(|f| {
            if (f / 200.0).log2().abs() < 0.08 {
                60.0
            } else {
                80.0
            }
        })
        .collect();
    let measurement = create_test_curve(&freqs, &spl);
    let target = create_test_curve(&freqs, &spl.iter().map(|v| v + 6.0).collect::<Vec<_>>());
    assert!(
        super::fir_null_mask(&measurement)
            .iter()
            .any(|protected| *protected)
    );
    for phase in ["linear", "minimum", "kirkeby"] {
        let mut config = kirkeby_config(Some(9.0));
        config.min_freq = 80.0;
        config.max_freq = 4000.0;
        config.smooth_n = 2;
        let fir = config.fir.as_mut().unwrap();
        fir.phase = phase.into();
        fir.taps = 16_384;
        let coefficients =
            generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0).unwrap();
        let null_gain = fir_response_db(&coefficients, 200.0, 48_000.0);
        assert!(
            null_gain <= 0.3,
            "{phase}: protected-null realized gain {null_gain}"
        );
        let broad_gain = fir_response_db(&coefficients, 1000.0, 48_000.0);
        assert!(
            broad_gain > 3.0,
            "{phase}: lost supported broad correction {broad_gain}"
        );
    }
}

#[test]
fn retained_support_limits_fir_basis_without_rejecting_extrapolated_display_bins() {
    let source = Curve {
        freq: Array1::logspace(10.0, 25.0_f64.log10(), 190.0_f64.log10(), 256),
        spl: Array1::from_elem(256, 86.0),
        phase: Some(Array1::zeros(256)),
        ..Default::default()
    };
    let measurement =
        autoeq_core::interpolate_response(&Array1::linspace(20.0, 200.0, 512), &source);
    let target = flat_target_like(&measurement);
    let config = OptimizerConfig {
        min_freq: 20.0,
        max_freq: 200.0,
        fir: Some(FirConfig {
            taps: 16384,
            phase: "linear".into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let coefficients =
        generate_fir_correction_prepared(&measurement, &config, &target, 48_000.0).unwrap();
    assert_eq!(coefficients.len(), 16384);
    assert!(coefficients.iter().all(|tap| tap.is_finite()));
    let grid = Array1::from_vec(vec![1.0, 80.0, 1000.0]);
    let response = crate::response::compute_fir_complex_response(&coefficients, &grid, 48_000.0);
    assert!(
        20.0 * response[1].norm().log10() < -3.0,
        "supported correction must survive"
    );
    assert!((20.0 * response[2].norm().log10()).abs() < 0.1);
    assert_eq!(measurement.freq[0], 20.0);
    assert_eq!(measurement.freq[511], 200.0);
}
