
use crate::Curve;
use ndarray::Array1;
use roomeq_model::{OptimizerConfig, ProcessingMode};

use super::error::PerDriverPhaseError;
use super::error::assess_per_driver_phase_target;
use super::magnitude_basis::generate_per_driver_firs;
use super::magnitude_basis::magnitude_basis;
use super::helpers::fir_null_mask;
use super::helpers::sum;

fn flat(level: f64) -> Curve {
    let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 160);
    Curve {
        spl: Array1::from_elem(freq.len(), level),
        phase: Some(Array1::zeros(freq.len())),
        freq,
        ..Curve::default()
    }
}
fn config() -> OptimizerConfig {
    OptimizerConfig {
        min_freq: 20.0,
        max_freq: 200.0,
        max_db: 4.0,
        processing_mode: ProcessingMode::PhaseLinear,
        fir: Some(roomeq_model::FirConfig {
            taps: 4096,
            phase: "linear".into(),
            placement: roomeq_model::FirPlacement::PerDriver,
            ..Default::default()
        }),
        ..Default::default()
    }
}
#[test]
fn per_driver_fir_joint_residual_reduces_peak_and_preserves_upper_band() {
    let target = flat(80.0);
    let mut branch = flat(80.0 - 20.0 * 2.0_f64.log10());
    for (i, &f) in branch.freq.iter().enumerate() {
        branch.spl[i] += 6.0 * (-((f / 90.0).log2() / 0.6).powi(2)).exp();
    }
    let branches = vec![branch.clone(), branch];
    let result =
        generate_per_driver_firs(&branches, &branches, &target, &config(), 48000.0).unwrap();
    assert!(
        result.after_rms_db < result.before_rms_db - 0.5,
        "{} -> {}",
        result.before_rms_db,
        result.after_rms_db
    );
    assert_eq!(result.coefficients.len(), 2);
    assert_eq!(result.latency_samples, 2048);
    for taps in &result.coefficients {
        assert_eq!(taps.len(), 4096);
        let h = crate::response::compute_fir_complex_response(
            taps,
            &Array1::from_vec(vec![500.0, 1000.0, 10000.0]),
            48000.0,
        );
        assert!(h.iter().all(|v| (20.0 * v.norm().log10()).abs() < 0.1));
    }
}
#[test]
fn per_driver_fir_room_nulls_are_not_boosted() {
    let target = flat(80.0);
    let mut branch = flat(80.0 - 20.0 * 2.0_f64.log10());
    for (i, &f) in branch.freq.iter().enumerate() {
        branch.spl[i] -= 25.0 * (-((f / 80.0).log2() / 0.08).powi(2)).exp();
    }
    let mask = fir_null_mask(&branch);
    assert!(mask.iter().any(|&v| v));
    let branches = vec![branch.clone(), branch];
    let result =
        generate_per_driver_firs(&branches, &branches, &target, &config(), 48000.0).unwrap();
    assert!(result.protected_bins > 0);
    for taps in &result.coefficients {
        let h = crate::response::compute_fir_complex_response(taps, &target.freq, 48000.0);
        for (i, &protected) in mask.iter().enumerate() {
            if protected {
                assert!(20.0 * h[i].norm().log10() <= 0.100001);
            }
        }
    }
}
#[test]
fn per_driver_basis_retains_original_resolution_on_dense_display_grid() {
    let mut branch = flat(80.0);
    branch.freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 2048);
    branch.spl = Array1::from_elem(2048, 80.0);
    branch.phase = Some(Array1::zeros(2048));
    let raw = [
        20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 5120.0, 10240.0, 20480.0,
    ];
    branch.resolution = Some(std::sync::Arc::new(
        autoeq_core::resolution::MeasurementResolution::from_grid(&raw).unwrap(),
    ));
    let mut target = branch.clone();
    let spike = target
        .freq
        .iter()
        .position(|frequency| *frequency >= 90.0)
        .unwrap();
    target.spl[spike] += 10.0;
    let mut config = config();
    config.max_freq = 2_000.0;
    let basis = magnitude_basis(
        &branch,
        &branch,
        &branch,
        &target,
        &vec![false; 2048],
        &config,
        4.0,
    )
    .unwrap();
    assert!(basis.width_octaves >= 2.0);
    let peak = target
        .freq
        .iter()
        .map(|frequency| basis.at(*frequency))
        .fold(0.0, f64::max);
    assert!(
        peak < 0.1,
        "a densified one-bin spike must not acquire correction authority: {peak}"
    );
    assert!(basis.coefficients.iter().all(|(center, _)| {
        2.0_f64.powf(center - basis.width_octaves) >= config.min_freq
            && 2.0_f64.powf(center + basis.width_octaves) <= config.max_freq
    }));
    config.max_freq = 100.0;
    let narrow = magnitude_basis(
        &branch,
        &branch,
        &branch,
        &target,
        &vec![false; 2048],
        &config,
        4.0,
    )
    .unwrap();
    assert!(
        narrow.coefficients.is_empty(),
        "never shrink a kernel to fit an unsupported band"
    );
    let combined = sum(&[branch.clone(), branch], &[vec![1.0], vec![1.0]], 48_000.0);
    assert!(combined.retained_resolution().width_octaves(90.0).unwrap() >= 2.0);
}

#[test]
fn per_driver_basis_caps_whole_support_without_binwise_null_clipping() {
    let branch = flat(80.0);
    let mut measurement = branch.clone();
    measurement.spl -= 2.0;
    let mut target = branch.clone();
    target.spl += 6.0;
    let mut config = config();
    config.max_freq = 2_000.0;
    let protected_index = branch
        .freq
        .iter()
        .position(|frequency| *frequency >= 100.0)
        .unwrap();
    let mut protected = vec![false; branch.freq.len()];
    protected[protected_index] = true;
    let basis = magnitude_basis(
        &branch,
        &measurement,
        &branch,
        &target,
        &protected,
        &config,
        4.0,
    )
    .unwrap();
    assert_eq!(basis.at(branch.freq[protected_index]), 0.0);
    assert!(
        basis.at(500.0) > 1.0,
        "a protected null must not disable all warranted boosts"
    );
    for frequency in Array1::logspace(10.0, 20.0_f64.log10(), 2_000.0_f64.log10(), 4096) {
        assert!(
            basis.at(frequency) <= 2.0 + 1e-12,
            "retained boost consumes the same whole-support cap"
        );
    }
    for (center, gain) in &basis.coefficients {
        if (branch.freq[protected_index].log2() - center).abs() < basis.width_octaves {
            assert!(
                *gain <= 0.0,
                "null protection bounds the full kernel coefficient"
            );
        }
    }
    let mut stopband_branch = branch.clone();
    stopband_branch.spl[protected_index] -= 31.0;
    let stopband = magnitude_basis(
        &stopband_branch,
        &measurement,
        &branch,
        &target,
        &vec![false; branch.freq.len()],
        &config,
        4.0,
    )
    .unwrap();
    assert_eq!(stopband.at(branch.freq[protected_index]), 0.0);
    assert!(
        stopband.coefficients.iter().all(|(center, _)| {
            (branch.freq[protected_index].log2() - center).abs() >= stopband.width_octaves
        }),
        "omit whole kernels overlapping physical crossover stopbands"
    );
}

#[test]
fn per_driver_minimum_phase_basis_reduces_peak_with_causal_taps() {
    let target = flat(80.0);
    let mut branch = target.clone();
    for (i, &frequency) in branch.freq.iter().enumerate() {
        branch.spl[i] += 6.0 * (-((frequency / 90.0).log2() / 0.6).powi(2)).exp();
    }
    let mut config = config();
    config.fir.as_mut().unwrap().phase = "minimum".into();
    let result = generate_per_driver_firs(
        std::slice::from_ref(&branch),
        std::slice::from_ref(&branch),
        &target,
        &config,
        48_000.0,
    )
    .unwrap();
    assert_eq!(result.latency_samples, 0);
    assert!(result.after_rms_db < result.before_rms_db - 0.5);
    assert!(
        result.coefficients[0][0].abs() > 0.1,
        "do not erase the causal impulse's leading energy"
    );
}

#[test]
fn per_driver_fir_rejects_mismatched_grid_and_invalid_taps() {
    let c = flat(80.0);
    let mut other = c.clone();
    other.freq[0] = 19.0;
    assert!(
        generate_per_driver_firs(&[other], std::slice::from_ref(&c), &c, &config(), 48000.0)
            .is_err()
    );
    let mut config = config();
    config.fir.as_mut().unwrap().taps = 0;
    assert!(
        generate_per_driver_firs(
            std::slice::from_ref(&c),
            std::slice::from_ref(&c),
            &c,
            &config,
            48000.0
        )
        .is_err()
    );
}
#[test]
fn per_driver_fir_mixed_phase_is_not_magnitude_equalization() {
    let mut c = flat(80.0);
    // Explicit synthetic 40 dB SNR for this numerical phase fixture.
    c.noise_floor_db = Some(&c.spl - 40.0);
    let target = flat(86.0);
    let mut config = config();
    config.processing_mode = ProcessingMode::MixedPhase;
    let result = generate_per_driver_firs(&[c.clone()], &[c], &target, &config, 48000.0).unwrap();
    assert_eq!(result.coefficients[0].len(), 481);
    let h = crate::response::compute_fir_complex_response(
        &result.coefficients[0],
        &target.freq,
        48000.0,
    );
    assert!(h.iter().all(|v| (20.0 * v.norm().log10()).abs() < 0.00001));
}
#[test]
fn per_driver_fir_low_coherence_and_noise_are_protected() {
    let mut c = flat(80.0);
    c.coherence = Some(Array1::from_elem(c.freq.len(), 0.2));
    assert!(fir_null_mask(&c).iter().all(|&v| v));
    c.coherence = None;
    c.noise_floor_db = Some(Array1::from_elem(c.freq.len(), 75.0));
    assert!(fir_null_mask(&c).iter().all(|&v| v));
}

#[test]
fn per_driver_fir_honors_assessment_policy_and_rejects_invalid_policy() {
    let mut c = flat(80.0);
    c.noise_floor_db = Some(&c.spl - 40.0);
    let mut config = config();
    config.processing_mode = ProcessingMode::MixedPhase;
    config.mixed_phase = Some(
        serde_json::from_value(serde_json::json!({
            "assessment": { "snr_floor_db": 41.0 }
        }))
        .unwrap(),
    );
    let result = generate_per_driver_firs(&[c.clone()], &[c.clone()], &c, &config, 48000.0);
    assert!(result.err().unwrap().contains("snr coverage"));
    for invalid in [f64::NAN, -1.0, 1.1] {
        config
            .mixed_phase
            .as_mut()
            .unwrap()
            .assessment
            .min_valid_fraction = invalid;
        let result = generate_per_driver_firs(&[c.clone()], &[c.clone()], &c, &config, 48000.0);
        assert!(result.err().unwrap().contains("invalid assessment policy"));
    }
}

#[test]
fn per_driver_phase_assessment_preserves_pure_propagation_delay() {
    let mut c = flat(80.0);
    c.noise_floor_db = Some(&c.spl - 40.0);
    c.phase = Some(c.freq.mapv(|f| -360.0 * f * 0.003));
    let phase =
        assess_per_driver_phase_target(&c, &Default::default(), [20.0, 200.0], 48000.0).unwrap();
    assert!(phase.iter().all(|phase| phase.abs() < 1e-8));
}

#[test]
fn per_driver_phase_admission_distinguishes_missing_evidence_from_invalid_inputs() {
    let mut capture = flat(80.0);
    let policy = roomeq_model::PhaseAssessmentConfig::default();
    assert!(matches!(
        assess_per_driver_phase_target(&capture, &policy, [20.0, 200.0], 48000.0),
        Err(PerDriverPhaseError::Unsupported(_))
    ));
    capture.noise_floor_db = Some(&capture.spl - 40.0);
    assert!(assess_per_driver_phase_target(&capture, &policy, [20.0, 200.0], 48000.0).is_ok());
    for (band, rate) in [
        ([20.0, 200.0], f64::NAN),
        ([20.0, 200.0], 0.0),
        ([200.0, 20.0], 48000.0),
        ([20.0, 24000.0], 48000.0),
    ] {
        assert!(matches!(
            assess_per_driver_phase_target(&capture, &policy, band, rate),
            Err(PerDriverPhaseError::InvalidInput(_))
        ));
    }
    let mut invalid_policy = policy.clone();
    invalid_policy.min_valid_fraction = f64::NAN;
    assert!(matches!(
        assess_per_driver_phase_target(&capture, &invalid_policy, [20.0, 200.0], 48000.0),
        Err(PerDriverPhaseError::InvalidInput(_))
    ));
    let mut malformed = capture.clone();
    malformed.noise_floor_db = Some(Array1::zeros(1));
    assert!(matches!(
        assess_per_driver_phase_target(&malformed, &policy, [20.0, 200.0], 48000.0),
        Err(PerDriverPhaseError::InvalidInput(_))
    ));
    capture.phase = None;
    assert!(matches!(
        assess_per_driver_phase_target(&capture, &policy, [20.0, 200.0], 48000.0),
        Err(PerDriverPhaseError::Unsupported(_))
    ));
}

#[test]
fn per_driver_fir_repairs_relative_phase_without_electrical_boost() {
    let target = flat(80.0);
    let mut first = flat(80.0 - 20.0 * 2.0_f64.log10());
    // Explicit synthetic 40 dB SNR, not inferred production evidence.
    first.noise_floor_db = Some(&first.spl - 40.0);
    let mut second = first.clone();
    for (i, &f) in second.freq.iter().enumerate() {
        second.phase.as_mut().unwrap()[i] = 80.0 * (-((f / 85.0).log2() / 0.8).powi(2)).exp();
    }
    let branches = vec![first, second];
    let mut config = config();
    config.max_db = 0.0;
    let fir = config.fir.as_mut().unwrap();
    fir.phase = "kirkeby".into();
    fir.correct_excess_phase = true;
    fir.max_boost_db = Some(0.0);
    let result = generate_per_driver_firs(&branches, &branches, &target, &config, 48000.0).unwrap();
    assert!(
        result.after_rms_db < result.before_rms_db - 0.01,
        "{} -> {}",
        result.before_rms_db,
        result.after_rms_db
    );
    assert_ne!(result.coefficients[0], result.coefficients[1]);
    for taps in &result.coefficients {
        let h = crate::response::compute_fir_complex_response(taps, &target.freq, 48000.0);
        assert!(h.iter().all(|v| 20.0 * v.norm().log10() <= 0.100001));
    }
}
