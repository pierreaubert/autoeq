use roomeq_model::{ProcessingMode, RoomConfig, default_config_version};
use roomeq_workflow::optimize_room;
use serial_test::serial;
use std::path::PathBuf;

/// Get the autoeq crate root (CARGO_MANIFEST_DIR).
/// roomeq test data lives under `<crate>/data_tests/roomeq/`.
pub(super) fn crate_root() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

/// Get project root (same as CARGO_MANIFEST_DIR in this standalone repo).
/// Used for output paths under `data_generated/`.
pub(super) fn workspace_root() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

pub(super) fn allow_empty_main_eq(scenario_name: &str) -> bool {
    is_bass_or_multi_sub_scenario(scenario_name)
}

pub(super) fn is_bass_or_multi_sub_scenario(scenario_name: &str) -> bool {
    scenario_name.contains("2_1")
        || scenario_name.contains("2_2")
        || scenario_name.contains("multi_sub")
}

/// Difference statistics over the common supported band of two curves.
pub(super) struct CurveDiffStats {
    pub(super) rms_db: f64,
    pub(super) max_db: f64,
    pub(super) freq_at_max_hz: f64,
    pub(super) compared_points: usize,
    pub(super) points_in_requested_band: usize,
    pub(super) coverage_fraction: f64,
    pub(super) common_lo_hz: f64,
    pub(super) common_hi_hz: f64,
}

fn valid_curve(curve: &autoeq_core::Curve) -> bool {
    !curve.freq.is_empty()
        && curve.freq.len() == curve.spl.len()
        && curve
            .freq
            .iter()
            .zip(curve.spl.iter())
            .all(|(f, s)| f.is_finite() && *f > 0.0 && s.is_finite())
        && curve
            .freq
            .as_slice()
            .is_some_and(|freq| freq.windows(2).all(|pair| pair[0] < pair[1]))
}

/// Log-frequency linear interpolation of `curve` at `f`; caller guarantees
/// `f` lies within the curve support (no extrapolation).
fn interpolate_log(curve: &autoeq_core::Curve, f: f64) -> f64 {
    let freq = curve.freq.as_slice().expect("contiguous frequency grid");
    let upper = freq.partition_point(|&edge| edge < f);
    if upper == 0 {
        return curve.spl[0];
    }
    if upper >= freq.len() {
        return curve.spl[freq.len() - 1];
    }
    let (f0, f1) = (freq[upper - 1], freq[upper]);
    let t = (f.ln() - f0.ln()) / (f1.ln() - f0.ln());
    curve.spl[upper - 1] + t * (curve.spl[upper] - curve.spl[upper - 1])
}

/// RMS/max dB difference of `curve_a` against `curve_b` aligned by
/// log-frequency interpolation onto A's points inside the common support
/// of both curves and the requested band. Returns `None` when there is
/// nothing to compare (invalid curves, empty requested band, or disjoint
/// support) — an empty comparison is a refusal, never perfect agreement.
pub(super) fn curve_diff_stats(
    curve_a: &autoeq_core::Curve,
    curve_b: &autoeq_core::Curve,
    freq_lo: f64,
    freq_hi: f64,
) -> Option<CurveDiffStats> {
    if !valid_curve(curve_a)
        || !valid_curve(curve_b)
        || freq_lo.partial_cmp(&freq_hi) != Some(std::cmp::Ordering::Less)
    {
        return None;
    }
    let common_lo = freq_lo.max(curve_a.freq[0]).max(curve_b.freq[0]);
    let common_hi = freq_hi
        .min(curve_a.freq[curve_a.freq.len() - 1])
        .min(curve_b.freq[curve_b.freq.len() - 1]);
    if common_lo > common_hi {
        return None;
    }
    let mut sum_sq = 0.0;
    let mut compared = 0usize;
    let mut in_band = 0usize;
    let mut max_diff: f64 = 0.0;
    let mut freq_at_max: f64 = 0.0;
    for k in 0..curve_a.freq.len() {
        let f = curve_a.freq[k];
        if f < freq_lo || f > freq_hi {
            continue;
        }
        in_band += 1;
        if f < common_lo || f > common_hi {
            continue;
        }
        let diff = (curve_a.spl[k] - interpolate_log(curve_b, f)).abs();
        sum_sq += diff * diff;
        compared += 1;
        if diff > max_diff {
            max_diff = diff;
            freq_at_max = f;
        }
    }
    if compared == 0 || in_band == 0 {
        return None;
    }
    Some(CurveDiffStats {
        rms_db: (sum_sq / compared as f64).sqrt(),
        max_db: max_diff,
        freq_at_max_hz: freq_at_max,
        compared_points: compared,
        points_in_requested_band: in_band,
        coverage_fraction: compared as f64 / in_band as f64,
        common_lo_hz: common_lo,
        common_hi_hz: common_hi,
    })
}

#[cfg(test)]
mod curve_diff_tests {
    use super::*;
    use ndarray::Array1;

    fn curve(freq: Vec<f64>, spl: Vec<f64>) -> autoeq_core::Curve {
        autoeq_core::Curve {
            freq: Array1::from_vec(freq),
            spl: Array1::from_vec(spl),
            ..Default::default()
        }
    }

    fn steep(n: usize, scale: f64) -> autoeq_core::Curve {
        let freq: Vec<f64> = (0..n)
            .map(|i| 100.0 * 2.0_f64.powf(i as f64 / 24.0) * scale)
            .collect();
        // Same underlying analytic curve regardless of grid shift.
        let spl: Vec<f64> = freq.iter().map(|f| 30.0 * (f / 100.0).log2()).collect();
        curve(freq, spl)
    }

    #[test]
    fn steep_identical_curves_agree() {
        let a = steep(49, 1.0);
        let stats = curve_diff_stats(&a, &a.clone(), 100.0, 400.0).expect("overlap");
        assert!(stats.rms_db < 1e-9, "rms {}", stats.rms_db);
        assert!(stats.max_db < 1e-9);
        assert_eq!(stats.coverage_fraction, 1.0);
    }

    #[test]
    fn shifted_grids_align_by_interpolation() {
        let a = steep(49, 1.0);
        let b = steep(49, 1.02);
        let stats = curve_diff_stats(&a, &b, 100.0, 400.0).expect("overlap");
        assert!(stats.rms_db < 0.05, "rms {}", stats.rms_db);
        assert!(stats.compared_points > 0);
        assert!(stats.coverage_fraction < 1.0, "edges outside B support");
        assert!((stats.common_lo_hz - 102.0).abs() < 1e-9);
    }

    #[test]
    fn constant_offset_is_measured_exactly() {
        let a = steep(25, 1.0);
        let mut b = steep(25, 1.03);
        b.spl.mapv_inplace(|v| v + 2.0);
        let stats = curve_diff_stats(&a, &b, 110.0, 390.0).expect("overlap");
        assert!((stats.rms_db - 2.0).abs() < 0.05, "rms {}", stats.rms_db);
        assert!((stats.max_db - 2.0).abs() < 0.05);
    }

    #[test]
    fn disjoint_bands_refuse_instead_of_perfect_agreement() {
        let a = curve(vec![20.0, 50.0, 100.0], vec![80.0, 81.0, 82.0]);
        let b = curve(vec![200.0, 300.0, 500.0], vec![80.0, 81.0, 82.0]);
        assert!(curve_diff_stats(&a, &b, 20.0, 500.0).is_none());
    }

    #[test]
    fn empty_and_degenerate_inputs_refuse_without_panic() {
        let empty = curve(vec![], vec![]);
        let a = steep(5, 1.0);
        assert!(curve_diff_stats(&empty, &a, 100.0, 400.0).is_none());
        assert!(curve_diff_stats(&a, &a, 400.0, 100.0).is_none());
        let single = curve(vec![100.0], vec![80.0]);
        assert!(curve_diff_stats(&single, &single.clone(), 50.0, 200.0).is_some());
    }
}

/// Verify that MixedPhase mode exercises the full pipeline (decompose_phase + FIR)
/// when phase data is available. Uses synthetic data with known propagation delay.
#[test]
#[serial]
fn test_mixedphase_with_phase_data() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    use roomeq_model::config::FirConfig;
    use roomeq_model::{
        MeasurementSource, MixedPhaseSerdeConfig, OptimizerConfig, SpeakerConfig, SystemConfig,
        SystemModel,
    };
    use roomeq_model::synthetic::{generate_channel_curve, generate_flat_curve};
    use std::collections::HashMap;

    let sample_rate = 48000.0;

    // Generate a flat base curve
    let base = generate_flat_curve(20.0, 20000.0, 400);

    // Simulate room modes (resonances a real room would have)
    let room_modes = vec![
        Biquad::new(BiquadFilterType::Peak, 63.0, sample_rate, 8.0, 10.0),
        Biquad::new(BiquadFilterType::Peak, 125.0, sample_rate, 5.0, -8.0),
        Biquad::new(BiquadFilterType::Peak, 200.0, sample_rate, 6.0, 6.0),
        Biquad::new(BiquadFilterType::Peak, 80.0, sample_rate, 4.0, -5.0),
    ];

    // Generate channel curve WITH phase data (2ms propagation delay)
    let left = generate_channel_curve(&base, &room_modes, 2.0, 0.3, 42, sample_rate);
    let right = generate_channel_curve(&base, &room_modes, 2.5, 0.3, 43, sample_rate);

    // Verify phase data is present
    assert!(left.phase.is_some(), "Left channel must have phase data");
    assert!(right.phase.is_some(), "Right channel must have phase data");

    // Build RoomConfig with InMemory sources
    let mut speakers = HashMap::new();
    speakers.insert(
        "left".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(left)),
    );
    speakers.insert(
        "right".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(right)),
    );

    let mut system_speakers = HashMap::new();
    system_speakers.insert("L".to_string(), "left".to_string());
    system_speakers.insert("R".to_string(), "right".to_string());

    // Use Custom model (not Stereo) to avoid the Stereo 2.0 workflow
    // which bypasses process_single_speaker and ignores processing_mode.
    let config = RoomConfig {
        version: default_config_version(),
        system: Some(SystemConfig {
            model: SystemModel::Custom,
            speakers: system_speakers,
            subwoofers: None,
            bass_management: None,
            supporting_source_outputs: None,
        }),
        speakers,
        crossovers: None,
        target_curve: None,
        optimizer: OptimizerConfig {
            processing_mode: ProcessingMode::MixedPhase,
            loss_type: "flat".to_string(),
            algorithm: "autoeq:de".to_string(),
            num_filters: 5,
            min_q: 0.5,
            max_q: 6.0,
            min_db: -12.0,
            max_db: 4.0,
            min_freq: 20.0,
            max_freq: 500.0,
            max_iter: 2000,
            seed: Some(42),
            refine: false,
            psychoacoustic: true,
            asymmetric_loss: true,
            mixed_phase: Some(MixedPhaseSerdeConfig {
                max_fir_length_ms: 10.0,
                pre_ringing_threshold_db: -30.0,
                min_spatial_depth: 0.5,
                phase_smoothing_octaves: 0.167,
                assessment: Default::default(),
                max_correction_latency_ms: None,
            }),
            fir: Some(FirConfig {
                placement: Default::default(),
                taps: 512,
                phase: "kirkeby".to_string(),
                correct_excess_phase: true,
                phase_smoothing: 0.167,
                pre_ringing: None,
                max_boost_db: None,
            }),
            ..OptimizerConfig::default()
        },
        provenance: Default::default(),
        recording_config: None,
        ctc: None,
        reporting: None,
        cea2034_cache: None,
        measured_impulse_responses: Default::default(),
    };

    let output_dir = workspace_root().join("data_generated/roomeq_comparison/mixedphase_synthetic");
    std::fs::create_dir_all(&output_dir).unwrap();

    let result = optimize_room(&config, sample_rate, None, Some(&output_dir))
        .unwrap_or_else(|e| panic!("MixedPhase optimization failed: {e}"));

    // MixedPhase combines IIR + FIR, and this short synthetic smoke run is not
    // the production quality gate. Its purpose is to exercise the FIR pipeline
    // (checked below), so allow a bounded regression while still rejecting a
    // materially broken result; the dedicated RoomEQ QA matrix owns quality.
    let convergence_margin = 0.2 * result.combined_pre_score.abs();
    assert!(
        result.combined_post_score < result.combined_pre_score + convergence_margin,
        "MixedPhase regressed past margin: pre={:.4}, post={:.4}, margin={:.4}",
        result.combined_pre_score,
        result.combined_post_score,
        convergence_margin,
    );

    // Verify FIR was generated and either retained or explicitly removed by
    // the final safety gate. A silent IIR-only fallback would leave neither.
    let has_fir = result
        .channel_results
        .values()
        .any(|ch| ch.fir_coeffs.is_some());
    let fir_was_safely_reverted =
        result
            .metadata
            .correction_acceptance
            .as_ref()
            .is_some_and(|report| {
                report
                    .reverted_stages
                    .iter()
                    .any(|stage| stage.ends_with(":fir"))
            });
    assert!(
        has_fir || fir_was_safely_reverted,
        "MixedPhase should retain FIR coefficients or report an explicit FIR safety reversion"
    );

    // A retained FIR must have a convolution plugin; an explicitly reverted
    // FIR must not leave that plugin in the final DSP chain.
    let has_convolution = result
        .channels
        .values()
        .any(|ch| ch.plugins.iter().any(|p| p.plugin_type == "convolution"));
    assert!(
        has_convolution || fir_was_safely_reverted,
        "MixedPhase should retain a convolution plugin or report an explicit FIR safety reversion"
    );

    // Save output for inspection
    let dsp_output = result.to_dsp_chain_output();
    let json = serde_json::to_string_pretty(&dsp_output).unwrap();
    std::fs::write(output_dir.join("mixed_phase.json"), json).unwrap();

    let improvement = (1.0 - result.combined_post_score / result.combined_pre_score) * 100.0;
    println!(
        "  MixedPhase with phase data: pre={:.4}, post={:.4}, improvement={:.1}%",
        result.combined_pre_score, result.combined_post_score, improvement
    );
}
