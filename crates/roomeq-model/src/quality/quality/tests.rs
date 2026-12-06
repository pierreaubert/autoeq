
use super::evaluate::evaluate_acoustic_quality;
use super::evaluate::evaluate_acoustic_quality_with_permitted_gain;
use super::evaluate::evaluate_partition_with_permitted_gain;
use super::evaluate::evaluate_quality_gate;
use super::helpers::center;
use super::helpers::modal_roughness;
use super::helpers::sample_log;
use super::quality_evaluation_config::QualityEvaluationConfig;
use super::quality_evaluation_config::induced_group_delay_rms_ms;
use super::quality_evaluation_config::normalized_seat_spread;
use super::quality_gate_policy::QualityGatePolicy;
use super::quality_regression_policy::QualityRegressionPolicy;
use super::types::QualityBaselineMetrics;
use super::types::QualityBaselinePartition;
use super::types::TemporalChannelEvidence;
use super::types::compare_quality_to_baseline;
use super::types::derive_temporal_quality_evidence;
use super::types::describe_assessed_support;

#[cfg(test)]
pub(super) fn evaluate_partition(
    pre: &[Curve],
    post: &[Curve],
    target: Option<&Curve>,
    config: QualityEvaluationConfig,
) -> Result<QualityPartitionMetrics, String> {
    evaluate_partition_with_permitted_gain(pre, post, target, config, 0.0)
}

use super::*;
use ndarray::Array1;

fn curve(freq: &[f64], spl: &[f64]) -> Curve {
    Curve {
        freq: Array1::from(freq.to_vec()),
        spl: Array1::from(spl.to_vec()),
        ..Default::default()
    }
}

fn config() -> QualityEvaluationConfig {
    QualityEvaluationConfig {
        min_freq_hz: 20.0,
        max_freq_hz: 20_000.0,
        schroeder_hz: Some(200.0),
        normalize_level: true,
    }
}

#[test]
fn output_loss_distinguishes_peak_cuts_extension_loss_and_peak_demand() {
    // WP4: narrow peak attenuation must not read as lost extension, and
    // broadband level loss must move peak demand, not just the mean.
    let grid = [
        20.0, 25.0, 32.0, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0,
        500.0,
    ];
    let flat = vec![80.0; grid.len()];
    let pre = curve(&grid, &flat);
    let score = |post_levels: &[f64]| {
        evaluate_acoustic_quality(
            std::slice::from_ref(&pre),
            &[curve(&grid, post_levels)],
            &[],
            &[],
            None,
            QualityEvaluationConfig {
                max_freq_hz: 500.0,
                ..config()
            },
            Default::default(),
        )
        .unwrap()
    };
    // Narrow 20 dB cut at 80 Hz only: peak evidence, no extension loss,
    // no peak-demand shift (the flat top still reaches 80 dB).
    let mut peak_cut = flat.clone();
    peak_cut[6] = 60.0;
    let loss = &score(&peak_cut).useful_output[0];
    assert_eq!(loss.worst_unexplained_loss_db, Some(20.0));
    assert_eq!(loss.extension_band_hz, Some([20.0, 40.0]));
    assert_eq!(loss.extension_loss_db, Some(0.0));
    assert_eq!(loss.peak_demand_change_db, Some(0.0));
    // Lowest octave down 6 dB: extension loss without peak-demand shift.
    let mut rolled_off = flat.clone();
    for level in rolled_off.iter_mut().take(4) {
        *level = 74.0;
    }
    let loss = &score(&rolled_off).useful_output[0];
    assert!((loss.extension_loss_db.unwrap() - 6.0).abs() < 1e-9);
    assert_eq!(loss.peak_demand_change_db, Some(0.0));
    // Broadband 6 dB down: extension, demand, and mean move together.
    let down = vec![74.0; grid.len()];
    let loss = &score(&down).useful_output[0];
    assert!((loss.extension_loss_db.unwrap() - 6.0).abs() < 1e-9);
    assert_eq!(loss.peak_demand_change_db, Some(-6.0));
    assert!((loss.mean_level_change_db + 6.0).abs() < 1e-9);
}

#[test]
fn output_loss_keeps_candidate_native_nulls_and_sampled_band_diagnostics() {
    let pre = curve(&[20.0, 500.0], &[80.0, 80.0]);
    let frequencies = [20.0, 59.0, 60.0, 90.0, 120.0, 121.0, 200.0, 201.0, 500.0];
    let mut previous_loss = 0.0;
    for depth in [19.9, 20.1, 30.0, 60.0] {
        let post = curve(
            &frequencies,
            &[
                80.0,
                80.0,
                80.0 - depth,
                79.0 - depth,
                80.0 - depth,
                80.0,
                80.0,
                74.0,
                80.0,
            ],
        );
        let score = evaluate_acoustic_quality(
            std::slice::from_ref(&pre),
            &[post],
            &[],
            &[],
            Some(&pre),
            QualityEvaluationConfig {
                max_freq_hz: 500.0,
                ..config()
            },
            Default::default(),
        )
        .unwrap();
        let loss = &score.useful_output[0];
        assert!(loss.unexplained_loss_rms_db > previous_loss);
        previous_loss = loss.unexplained_loss_rms_db;
        assert_eq!(loss.worst_unexplained_loss_db, Some(depth + 1.0));
        assert_eq!(loss.worst_loss_frequency_hz, Some(90.0));
        assert_eq!(loss.loss_bands.len(), 2);
        assert_eq!(loss.loss_bands[0].sampled_band_hz, [60.0, 120.0]);
        assert_eq!(loss.loss_bands[0].sample_count, 3);
        assert_eq!(loss.loss_bands[1].sampled_band_hz, [201.0, 201.0]);
        assert_eq!(loss.loss_bands[1].sample_count, 1);
    }
}

#[test]
fn output_loss_diagnostics_respect_permitted_trim_and_fixed_role_band() {
    let pre = curve(&[20.0, 100.0, 200.0, 500.0], &[80.0; 4]);
    let post = curve(&[20.0, 100.0, 200.0, 500.0], &[40.0, 40.0, 40.0, -40.0]);
    let score = evaluate_acoustic_quality_with_permitted_gain(
        std::slice::from_ref(&pre),
        &[post],
        &[],
        &[],
        Some(&pre),
        QualityEvaluationConfig {
            max_freq_hz: 200.0,
            ..config()
        },
        Default::default(),
        -40.0,
    )
    .unwrap();
    let loss = &score.useful_output[0];
    assert_eq!(loss.worst_unexplained_loss_db, Some(0.0));
    assert_eq!(loss.worst_loss_frequency_hz, None);
    assert!(loss.loss_bands.is_empty());
    assert_eq!(loss.evaluated_band_hz, [20.0, 200.0]);
}

#[test]
fn useful_output_distinguishes_loss_authorized_trim_and_target_shortfall() {
    let frequencies: Vec<_> = (0..=300)
        .map(|i| 20.0 * 1000.0_f64.powf(i as f64 / 300.0))
        .collect();
    let pre = curve(
        &frequencies,
        &frequencies
            .iter()
            .map(|f| {
                if *f > 500.0 && *f < 2000.0 {
                    86.0
                } else {
                    80.0
                }
            })
            .collect::<Vec<_>>(),
    );
    let target = curve(&frequencies, &vec![80.0; frequencies.len()]);
    let evaluate = |post: &Curve, target: &Curve, gain| {
        evaluate_acoustic_quality_with_permitted_gain(
            std::slice::from_ref(&pre),
            std::slice::from_ref(post),
            std::slice::from_ref(&pre),
            std::slice::from_ref(post),
            Some(target),
            config(),
            TemporalQualityEvidence::default(),
            gain,
        )
        .unwrap()
    };
    let lost = curve(&frequencies, &vec![40.0; frequencies.len()]);
    let score = evaluate(&lost, &target, 0.0);
    assert!(
        score.training.post_weighted_rms_median_db >= 40.0,
        "a fitted post level must not erase forty decibels of output loss"
    );
    assert!((score.useful_output[0].unexplained_loss_rms_db - 40.0).abs() < 1e-9);
    assert!(!evaluate_quality_gate(&score, QualityGatePolicy::default(), true).passed);
    for gain in [-6.0, -12.0] {
        let trimmed = curve(&frequencies, &vec![80.0 + gain; frequencies.len()]);
        let authorized = evaluate(&trimmed, &target, gain);
        let gate = evaluate_quality_gate(&authorized, QualityGatePolicy::default(), true);
        assert!(gate.passed, "{gate:?}");
        assert!(
            gate.advisories
                .contains(&"best_effort_target_shortfall".into())
        );
        assert!(
            !evaluate_quality_gate(
                &evaluate(&trimmed, &target, 0.0),
                QualityGatePolicy::default(),
                true
            )
            .passed
        );
    }
    let missing_bass = curve(
        &frequencies,
        &frequencies
            .iter()
            .map(|f| if *f < 200.0 { 40.0 } else { 80.0 })
            .collect::<Vec<_>>(),
    );
    let bass_score = evaluate(&missing_bass, &target, 0.0);
    assert!(
        bass_score.useful_output[0]
            .bass_unexplained_loss_rms_db
            .unwrap()
            > 39.0
    );
    assert!(
        evaluate_quality_gate(&bass_score, QualityGatePolicy::default(), true)
            .violations
            .contains(&"unexplained_bass_output_loss".into())
    );
    assert!(
        !evaluate_quality_gate(
            &evaluate(&missing_bass, &target, 0.0),
            QualityGatePolicy::default(),
            true
        )
        .passed
    );
    let raised_target = curve(&frequencies, &vec![100.0; frequencies.len()]);
    let best_effort = evaluate(&target, &raised_target, 0.0);
    assert!(best_effort.useful_output[0].unexplained_loss_rms_db < 3.0);
    assert!(
        (best_effort.useful_output[0]
            .target_shortfall_rms_db
            .unwrap()
            - 20.0)
            .abs()
            < 1e-9
    );
    assert!(evaluate_quality_gate(&best_effort, QualityGatePolicy::default(), true).passed);
}

#[test]
fn useful_output_exempts_cuts_that_stop_short_of_target() {
    // A correction cut that moves the response toward the target but
    // stops short of it is still correction: only overshoot past the
    // baseline's own distance from target counts as lost useful output.
    // Regression case: a subwoofer resonance correction was rejected
    // because its skirts stopped short of the target.
    let frequencies = [40.0, 60.0, 100.0];
    let flat = |level: f64| curve(&frequencies, &[level; 3]);
    let pre = flat(88.0);
    let target = flat(83.0);
    let evaluate = |post: &Curve| {
        evaluate_acoustic_quality_with_permitted_gain(
            std::slice::from_ref(&pre),
            std::slice::from_ref(post),
            &[],
            &[],
            Some(&target),
            QualityEvaluationConfig {
                max_freq_hz: 200.0,
                ..config()
            },
            Default::default(),
            0.0,
        )
        .unwrap()
    };
    // Stops 1.5 dB short of the target but 3.5 dB closer than the
    // baseline: no lost output.
    let short = evaluate(&flat(81.5));
    assert_eq!(short.useful_output[0].unexplained_loss_rms_db, 0.0);
    // Overshoot past the mirror of the baseline distance still counts.
    let over = evaluate(&flat(76.0));
    assert!(
        (over.useful_output[0].unexplained_loss_rms_db - 7.0).abs() < 1e-9,
        "overshoot loss={}, want 7.0",
        over.useful_output[0].unexplained_loss_rms_db
    );
    // Deepening a dip below the target still counts.
    let dip = evaluate_acoustic_quality_with_permitted_gain(
        &[flat(70.0)],
        &[flat(65.0)],
        &[],
        &[],
        Some(&target),
        QualityEvaluationConfig {
            max_freq_hz: 200.0,
            ..config()
        },
        Default::default(),
        0.0,
    )
    .unwrap();
    assert!(
        (dip.useful_output[0].unexplained_loss_rms_db - 5.0).abs() < 1e-9,
        "dip loss={}, want 5.0",
        dip.useful_output[0].unexplained_loss_rms_db
    );
}

#[test]
fn candidate_support_cannot_refit_the_baseline_level() {
    // The log-linear triangle has a 5 dB mean on the full baseline
    // support. Its low-frequency fragment has a different mean.
    let pre = curve(&[20.0, 200.0, 20_000.0], &[80.0, 90.0, 80.0]);
    let post = curve(&[20.0, 60.0], &[85.0, 85.0]);
    let score = evaluate_partition(&[pre], &[post], None, config()).unwrap();
    assert!(score.post_weighted_rms_median_db < 1e-10, "{score:?}");
    assert!(score.pre_weighted_rms_median_db > 2.0, "{score:?}");
    let frozen = &score.frozen_grid_residual[0];
    assert_eq!(frozen.evaluated_band_hz, [20.0, 20_000.0]);
    assert!(!frozen.post_covers_baseline_grid);
    assert!(frozen.post_weighted_rms_db.is_none());
    assert!(frozen.improvement_db.is_none());
}

#[test]
fn relative_target_reference_is_invariant_to_constant_target_level() {
    let pre = curve(&[20.0, 200.0, 20_000.0], &[80.0, 90.0, 80.0]);
    let post = curve(&[20.0, 200.0, 20_000.0], &[81.0, 87.0, 80.0]);
    let target = curve(&[20.0, 200.0, 20_000.0], &[0.0, -1.1357, -4.9132]);
    let mut shifted = target.clone();
    shifted.spl += 86.0;
    let evaluate = |target, config| {
        evaluate_partition(
            std::slice::from_ref(&pre),
            std::slice::from_ref(&post),
            Some(target),
            config,
        )
        .unwrap()
    };
    let original = evaluate(&target, config());
    let changed = evaluate(&shifted, config());
    let a = &original.frozen_grid_residual[0];
    let b = &changed.frozen_grid_residual[0];
    assert_ne!(a.target_samples_sha256, b.target_samples_sha256);
    assert_ne!(a.level_offset_db, b.level_offset_db);
    let a_relative = a.relative_target_reference.as_ref().unwrap();
    let b_relative = b.relative_target_reference.as_ref().unwrap();
    assert_eq!(
        a_relative.target_shape_sha256,
        b_relative.target_shape_sha256
    );
    assert_eq!(a_relative.level_offset_db, b_relative.level_offset_db);
    assert!((original.improvement_median_db - changed.improvement_median_db).abs() < 1e-10);
    let mut shaped = shifted.clone();
    // Even a millionth-decibel shape change remains distinguishable.
    shaped.spl[1] += 1e-6;
    let reshaped = evaluate(&shaped, config());
    assert_ne!(
        a_relative.target_shape_sha256,
        reshaped.frozen_grid_residual[0]
            .relative_target_reference
            .as_ref()
            .unwrap()
            .target_shape_sha256
    );
    let absolute = QualityEvaluationConfig {
        normalize_level: false,
        ..config()
    };
    let first = evaluate(&target, absolute);
    let second = evaluate(&shaped, absolute);
    assert!(
        first.frozen_grid_residual[0]
            .relative_target_reference
            .is_none()
    );
    assert!(
        second.frozen_grid_residual[0]
            .relative_target_reference
            .is_none()
    );
    assert!((first.pre_weighted_rms_median_db - second.pre_weighted_rms_median_db).abs() > 50.0);
}

#[test]
fn frozen_grid_comparison_is_independent_of_candidate_density() {
    let pre = curve(&[20.0, 200.0, 20_000.0], &[80.0, 90.0, 80.0]);
    let sparse = curve(&[20.0, 200.0, 20_000.0], &[85.0; 3]);
    let dense = curve(
        &[20.0, 40.0, 60.0, 100.0, 200.0, 400.0, 1_000.0, 20_000.0],
        &[85.0; 8],
    );
    let evaluate =
        |post| evaluate_partition(std::slice::from_ref(&pre), &[post], None, config()).unwrap();
    let sparse = evaluate(sparse);
    let dense = evaluate(dense);
    assert_eq!(sparse.frozen_grid_residual, dense.frozen_grid_residual);
    let reference = &sparse.frozen_grid_residual[0];
    // Three triangle samples give squared residual 25 at every point.
    assert!((reference.pre_weighted_rms_db - 5.0).abs() < 1e-10);
    assert_eq!(reference.sample_count, 3);
    assert!((reference.level_offset_db - 85.0).abs() < 1e-10);
    assert!(reference.post_weighted_rms_db.unwrap() < 1e-10);
    assert!((sparse.pre_weighted_rms_median_db - dense.pre_weighted_rms_median_db).abs() > 0.5);
}

#[test]
fn fixed_grid_comparison_cannot_hide_a_native_cancellation_from_safety() {
    let pre = curve(&[20.0, 200.0, 20_000.0], &[80.0, 90.0, 80.0]);
    let post = curve(
        &[20.0, 200.0, 201.0, 202.0, 20_000.0],
        &[85.0, 85.0, 45.0, 85.0, 85.0],
    );
    let score = evaluate_acoustic_quality(
        &[pre],
        &[post],
        &[],
        &[],
        None,
        config(),
        Default::default(),
    )
    .unwrap();
    assert!(
        score.training.frozen_grid_residual[0]
            .post_weighted_rms_db
            .unwrap()
            < 1e-10
    );
    assert!((score.training.post_worst_abs_residual_db - 40.0).abs() < 1e-10);
    assert!(!evaluate_quality_gate(&score, QualityGatePolicy::default(), true).passed);
}

#[test]
fn frozen_reference_identifies_baseline_and_target_changes() {
    let pre = curve(&[20.0, 200.0, 20_000.0], &[80.0, 90.0, 80.0]);
    let post = curve(&[20.0, 200.0, 20_000.0], &[85.0; 3]);
    let original = evaluate_partition(
        std::slice::from_ref(&pre),
        std::slice::from_ref(&post),
        None,
        config(),
    )
    .unwrap();
    let mut shifted = pre.clone();
    shifted.spl += 1.0;
    let changed =
        evaluate_partition(&[shifted], std::slice::from_ref(&post), None, config()).unwrap();
    assert_ne!(
        original.frozen_grid_residual[0].baseline_samples_sha256,
        changed.frozen_grid_residual[0].baseline_samples_sha256
    );
    assert_eq!(
        original.frozen_grid_residual[0].frequency_grid_sha256,
        changed.frozen_grid_residual[0].frequency_grid_sha256
    );
    let target = post.clone();
    let targeted = evaluate_partition(&[pre], &[post], Some(&target), config()).unwrap();
    assert_ne!(
        original.frozen_grid_residual[0].target_samples_sha256,
        targeted.frozen_grid_residual[0].target_samples_sha256
    );
    let mut legacy = serde_json::to_value(original).unwrap();
    legacy
        .as_object_mut()
        .unwrap()
        .remove("frozen_grid_residual");
    assert!(
        serde_json::from_value::<QualityPartitionMetrics>(legacy)
            .unwrap()
            .frozen_grid_residual
            .is_empty()
    );
}

#[test]
fn redundant_bass_samples_do_not_change_normalized_quality() {
    let regular: Vec<f64> = (0..=1000)
        .map(|i| 20.0 * 1000.0_f64.powf(i as f64 / 1000.0))
        .collect();
    let mut clustered = regular.clone();
    clustered.extend((0..10_000).map(|i| 20.0 * 2.0_f64.powf((i as f64 + 0.5) / 10_000.0)));
    clustered.sort_by(f64::total_cmp);
    clustered.dedup();

    // All rows are samples of the same log-linear interpolant. The target
    // also has a slope; held-out seats differ in calibration and slope.
    let evaluate = |frequencies: &[f64]| {
        let response = |offset: f64, slope: f64| {
            curve(
                frequencies,
                &frequencies
                    .iter()
                    .map(|f| offset + slope * (f / 20.0).log10())
                    .collect::<Vec<_>>(),
            )
        };
        let target = response(80.0, -2.0);
        let pre = response(80.0, 4.0);
        let post = response(80.0, 1.0);
        let held_pre = response(83.0, 5.0);
        let held_post = response(83.0, 1.5);
        evaluate_acoustic_quality(
            &[pre],
            &[post],
            &[held_pre],
            &[held_post],
            Some(&target),
            config(),
            TemporalQualityEvidence::default(),
        )
        .unwrap()
    };
    let regular_score = evaluate(&regular);
    let clustered_score = evaluate(&clustered);
    // A ramp from 0 to 18 dB has standard deviation 18/sqrt(12).
    let expected = 18.0 / 12.0_f64.sqrt();
    for score in [&regular_score, &clustered_score] {
        assert!((score.training.pre_weighted_rms_median_db - expected).abs() < 2e-5);
    }
    for (a, b) in [
        (&regular_score.training, &clustered_score.training),
        (
            regular_score.held_out.as_ref().unwrap(),
            clustered_score.held_out.as_ref().unwrap(),
        ),
    ] {
        assert!((a.pre_weighted_rms_median_db - b.pre_weighted_rms_median_db).abs() < 2e-5);
        assert!((a.post_weighted_rms_median_db - b.post_weighted_rms_median_db).abs() < 2e-5);
        assert!((a.worst_position_improvement_db - b.worst_position_improvement_db).abs() < 2e-5);
    }
    assert_eq!(
        evaluate_quality_gate(&regular_score, QualityGatePolicy::default(), true).passed,
        evaluate_quality_gate(&clustered_score, QualityGatePolicy::default(), true).passed,
    );

    let spread = |frequencies: &[f64]| {
        let flat = curve(frequencies, &vec![80.0; frequencies.len()]);
        let tilted = curve(
            frequencies,
            &frequencies
                .iter()
                .map(|f| 83.0 + 6.0 * (f / 20.0).log10())
                .collect::<Vec<_>>(),
        );
        normalized_seat_spread(&[flat, tilted], None, config()).unwrap()
    };
    let a = spread(&regular);
    let b = spread(&clustered);
    assert!((a.0 - b.0).abs() < 2e-5);
    assert!((a.1 - b.1).abs() < 2e-5);
}

#[test]
fn held_out_scorecard_detects_generalized_improvement() {
    let pre = curve(&[20.0, 100.0, 1000.0, 10_000.0], &[6.0, -4.0, 2.0, -2.0]);
    let post = curve(&[20.0, 100.0, 1000.0, 10_000.0], &[2.0, -1.0, 0.5, -0.5]);
    let held_pre = curve(&[20.0, 80.0, 800.0, 10_000.0], &[5.0, -3.0, 2.0, -1.0]);
    let held_post = curve(&[20.0, 80.0, 800.0, 10_000.0], &[2.0, -1.0, 0.5, -0.2]);
    let scorecard = evaluate_acoustic_quality(
        &[pre],
        &[post],
        &[held_pre],
        &[held_post],
        None,
        config(),
        TemporalQualityEvidence::default(),
    )
    .expect("scorecard");
    assert!(scorecard.training.improvement_median_db > 0.1);
    assert!(scorecard.held_out.unwrap().improvement_median_db > 0.1);
}

#[test]
fn modal_roughness_distinguishes_ripple_from_log_frequency_tilt() {
    let frequencies = [20.0, 28.284, 40.0, 56.569, 80.0, 113.137, 160.0, 200.0];
    let tilt: Vec<f64> = frequencies
        .iter()
        .map(|frequency| 2.0 * (*frequency / 20.0_f64).log2())
        .collect();
    let ripple = [0.0, 4.0, -4.0, 4.0, -4.0, 4.0, -4.0, 0.0];

    let smooth = modal_roughness(&frequencies, &tilt, 20.0, 200.0).expect("smooth metric");
    let rough = modal_roughness(&frequencies, &ripple, 20.0, 200.0).expect("rough metric");
    assert!(
        smooth < 1e-6,
        "linear log-frequency tilt should have zero curvature"
    );
    assert!(rough > 10.0, "modal ripple should have material curvature");
}

#[test]
fn temporal_evidence_uses_worst_pre_ringing_and_fir_latency() {
    let pre = curve(&[20.0, 100.0, 1_000.0], &[0.0, 0.0, 0.0]);
    let post = curve(&[20.0, 100.0, 1_000.0], &[1.0, 2.0, 3.0]);
    let evidence = derive_temporal_quality_evidence(
        &[
            TemporalChannelEvidence {
                pre_ringing_audible_db: Some(-42.0),
                main_time_ms: Some(2.0),
                fir_taps: Some(481),
            },
            TemporalChannelEvidence {
                pre_ringing_audible_db: Some(-30.0),
                main_time_ms: Some(1.0),
                fir_taps: None,
            },
        ],
        &[pre],
        &[post],
        48_000.0,
    );
    assert_eq!(evidence.pre_ringing_audible_db, Some(-30.0));
    assert_eq!(evidence.latency_ms, Some(5.0));
    assert_eq!(evidence.available_headroom_db, Some(-3.0));
}

#[test]
fn temporal_evidence_accepts_measured_fir_alongside_iir() {
    let curve = curve(&[20.0, 100.0, 1_000.0], &[0.0; 3]);
    let measured = TemporalChannelEvidence {
        pre_ringing_audible_db: Some(-42.0),
        main_time_ms: Some(2.0),
        fir_taps: Some(481),
    };
    for channels in [
        [measured, TemporalChannelEvidence::default()],
        [TemporalChannelEvidence::default(), measured],
    ] {
        let evidence = derive_temporal_quality_evidence(
            &channels,
            std::slice::from_ref(&curve),
            std::slice::from_ref(&curve),
            48_000.0,
        );
        assert!(evidence.temporal_evidence_available);
        assert_eq!(evidence.pre_ringing_audible_db, Some(-42.0));
        assert_eq!(evidence.latency_ms, Some(5.0));
    }
}

#[test]
fn temporal_evidence_rejects_incomplete_fir_beside_measured_fir() {
    let curve = curve(&[20.0, 100.0, 1_000.0], &[0.0; 3]);
    let measured = TemporalChannelEvidence {
        pre_ringing_audible_db: Some(-42.0),
        main_time_ms: Some(2.0),
        fir_taps: Some(481),
    };
    for incomplete in [
        TemporalChannelEvidence {
            fir_taps: Some(481),
            ..Default::default()
        },
        TemporalChannelEvidence {
            pre_ringing_audible_db: Some(-42.0),
            ..Default::default()
        },
        TemporalChannelEvidence {
            main_time_ms: Some(2.0),
            ..Default::default()
        },
    ] {
        let evidence = derive_temporal_quality_evidence(
            &[measured, incomplete, TemporalChannelEvidence::default()],
            std::slice::from_ref(&curve),
            std::slice::from_ref(&curve),
            48_000.0,
        );
        assert!(!evidence.temporal_evidence_available);
    }
}

#[test]
fn temporal_evidence_does_not_invent_safe_pre_ringing_for_fir_without_measurement() {
    let curve = curve(&[20.0, 100.0, 1_000.0], &[0.0, 0.0, 0.0]);
    let evidence = derive_temporal_quality_evidence(
        &[TemporalChannelEvidence {
            pre_ringing_audible_db: None,
            main_time_ms: None,
            fir_taps: Some(481),
        }],
        std::slice::from_ref(&curve),
        std::slice::from_ref(&curve),
        48_000.0,
    );
    assert_eq!(evidence.pre_ringing_audible_db, None);
}

#[test]
fn scorecard_handles_mismatched_sparse_grids_over_overlap() {
    let pre = curve(&[20.0, 100.0, 1000.0, 20_000.0], &[3.0, -2.0, 1.0, 0.0]);
    let post = curve(&[30.0, 300.0, 3000.0, 10_000.0], &[1.0, -0.5, 0.2, 0.0]);
    let target = curve(&[25.0, 250.0, 2500.0, 15_000.0], &[0.0; 4]);
    let scorecard = evaluate_acoustic_quality(
        &[pre],
        &[post],
        &[],
        &[],
        Some(&target),
        config(),
        TemporalQualityEvidence::default(),
    )
    .expect("overlap is explicitly aligned");
    assert_eq!(scorecard.measurement_overlap_hz, Some([30.0, 10_000.0]));
    assert!(scorecard.finite);
}

#[test]
fn scorecard_is_invariant_to_global_gain_and_seat_order() {
    let left = curve(&[20.0, 50.0, 100.0, 200.0], &[4.0, -2.0, 3.0, -1.0]);
    let right = curve(&[20.0, 50.0, 100.0, 200.0], &[-3.0, 2.0, -1.0, 4.0]);
    let left_post = curve(&[20.0, 50.0, 100.0, 200.0], &[2.0, -1.0, 1.5, -0.5]);
    let right_post = curve(&[20.0, 50.0, 100.0, 200.0], &[-1.5, 1.0, -0.5, 2.0]);
    let baseline = evaluate_acoustic_quality(
        &[left.clone(), right.clone()],
        &[left_post.clone(), right_post.clone()],
        &[],
        &[],
        None,
        config(),
        TemporalQualityEvidence::default(),
    )
    .expect("baseline");
    let add_gain = |mut input: Curve| {
        input.spl += 12.0;
        input
    };
    let transformed = evaluate_acoustic_quality(
        &[add_gain(right), add_gain(left)],
        &[add_gain(right_post), add_gain(left_post)],
        &[],
        &[],
        None,
        config(),
        TemporalQualityEvidence::default(),
    )
    .expect("transformed");
    for (before, after) in baseline
        .training
        .frozen_grid_residual
        .iter()
        .zip(transformed.training.frozen_grid_residual.iter().rev())
    {
        assert_eq!(before.frequency_grid_sha256, after.frequency_grid_sha256);
        assert_ne!(
            before.baseline_samples_sha256,
            after.baseline_samples_sha256
        );
        assert!((after.level_offset_db - before.level_offset_db - 12.0).abs() < 1e-10);
        assert_eq!(before.pre_weighted_rms_db, after.pre_weighted_rms_db);
        assert_eq!(before.post_weighted_rms_db, after.post_weighted_rms_db);
    }
    // Per-curve receipts retain changed calibration and caller order;
    // aggregate shape statistics remain invariant to both operations.
    let mut baseline_metrics = baseline.training;
    let mut transformed_metrics = transformed.training;
    baseline_metrics.frozen_grid_residual.clear();
    transformed_metrics.frozen_grid_residual.clear();
    assert_eq!(baseline_metrics, transformed_metrics);
}

#[test]
fn duplicated_measurements_do_not_change_partition_metrics() {
    let pre = curve(&[20.0, 50.0, 100.0, 200.0], &[4.0, -2.0, 3.0, -1.0]);
    let post = curve(&[20.0, 50.0, 100.0, 200.0], &[2.0, -1.0, 1.5, -0.5]);
    let single = evaluate_partition(
        std::slice::from_ref(&pre),
        std::slice::from_ref(&post),
        None,
        config(),
    )
    .expect("single");
    let duplicated = evaluate_partition(&[pre.clone(), pre], &[post.clone(), post], None, config())
        .expect("duplicated");
    assert_eq!(
        single.post_weighted_rms_median_db,
        duplicated.post_weighted_rms_median_db
    );
    assert_eq!(
        single.post_p95_abs_residual_db,
        duplicated.post_p95_abs_residual_db
    );
    assert_eq!(
        single.bass_post_modal_roughness_db_per_octave2,
        duplicated.bass_post_modal_roughness_db_per_octave2
    );
}

#[test]
fn missing_phase_and_controlled_noise_are_handled_deterministically() {
    let mut pre = curve(
        &[20.0, 35.0, 50.0, 80.0, 120.0, 200.0],
        &[5.0, -3.0, 4.0, -2.0, 2.0, -1.0],
    );
    let mut post = curve(
        &[20.0, 35.0, 50.0, 80.0, 120.0, 200.0],
        &[2.0, -1.5, 2.0, -1.0, 1.0, -0.5],
    );
    pre.phase = Some(Array1::zeros(pre.freq.len()));
    post.phase = Some(Array1::zeros(post.freq.len()));
    let with_phase = evaluate_partition(
        std::slice::from_ref(&pre),
        std::slice::from_ref(&post),
        None,
        config(),
    )
    .expect("phase");
    pre.phase = None;
    post.phase = None;
    for (index, value) in post.spl.iter_mut().enumerate() {
        *value += (index as f64 * std::f64::consts::GOLDEN_RATIO).sin() * 0.1;
    }
    let noisy = evaluate_partition(&[pre], &[post], None, config()).expect("noisy");
    assert!(noisy.post_weighted_rms_median_db.is_finite());
    assert!(noisy.improvement_median_db > 0.5);
    assert!(
        (noisy.post_weighted_rms_median_db - with_phase.post_weighted_rms_median_db).abs() < 0.15
    );
}

#[test]
fn report_only_gate_records_but_does_not_fail_regression() {
    let curve = curve(&[20.0, 100.0, 1000.0], &[0.0, 1.0, 0.0]);
    let scorecard = evaluate_acoustic_quality(
        std::slice::from_ref(&curve),
        std::slice::from_ref(&curve),
        std::slice::from_ref(&curve),
        std::slice::from_ref(&curve),
        None,
        config(),
        TemporalQualityEvidence::default(),
    )
    .expect("scorecard");
    let report = evaluate_quality_gate(&scorecard, QualityGatePolicy::default(), false);
    assert!(report.passed);
    assert!(!report.violations.is_empty());
}

#[test]
fn schroeder_split_populates_upper_pre_residual() {
    let frequencies = [20.0, 100.0, 1000.0, 10_000.0];
    let pre = curve(&frequencies, &[6.0, -4.0, 1.0, -1.0]);
    let post = curve(&frequencies, &[2.0, -1.0, 0.5, -0.5]);
    let partition = evaluate_partition(&[pre], &[post], None, config()).expect("partition");
    let (Some(upper_pre), Some(upper_post)) = (
        partition.upper_pre_weighted_rms_db,
        partition.upper_post_weighted_rms_db,
    ) else {
        panic!("schroeder split must populate both upper-band residuals");
    };
    assert!(upper_pre > upper_post);
}

#[test]
fn timbre_gate_rejects_bass_win_paid_with_upper_band_harm() {
    let unfair = QualityEvaluationConfig {
        normalize_level: false,
        ..config()
    };
    let frequencies = [20.0, 100.0, 1000.0, 10_000.0];
    let pre = curve(&frequencies, &[6.0, 6.0, 0.0, 0.0]);
    let post = curve(&frequencies, &[0.0, 0.0, 3.0, 3.0]);
    let scorecard = evaluate_acoustic_quality(
        &[pre],
        &[post],
        &[],
        &[],
        None,
        unfair,
        TemporalQualityEvidence::default(),
    )
    .expect("scorecard");
    assert_eq!(
        scorecard.training.upper_pre_weighted_rms_db,
        Some(0.0),
        "flat upper band must score zero pre residual"
    );
    let enforced = evaluate_quality_gate(&scorecard, QualityGatePolicy::default(), true);
    assert!(!enforced.passed);
    assert!(
        enforced
            .violations
            .contains(&"upper_band_timbre_regressed".to_string())
    );
    let reported = evaluate_quality_gate(&scorecard, QualityGatePolicy::default(), false);
    assert!(reported.passed);
    assert!(
        reported
            .violations
            .contains(&"upper_band_timbre_regressed".to_string())
    );
}

#[test]
fn paired_baseline_comparison_detects_material_regression() {
    let pre = curve(&[20.0, 100.0, 1000.0], &[3.0, -2.0, 1.0]);
    let post = curve(&[20.0, 100.0, 1000.0], &[2.0, -1.5, 0.8]);
    let scorecard = evaluate_acoustic_quality(
        std::slice::from_ref(&pre),
        std::slice::from_ref(&post),
        std::slice::from_ref(&pre),
        std::slice::from_ref(&post),
        None,
        config(),
        TemporalQualityEvidence::default(),
    )
    .expect("scorecard");
    let current = scorecard.held_out.as_ref().expect("held-out metrics");
    let baseline = QualityBaselineMetrics {
        partition: QualityBaselinePartition::HeldOut,
        post_weighted_rms_median_db: current.post_weighted_rms_median_db - 0.2,
        post_p95_abs_residual_db: current.post_p95_abs_residual_db - 0.5,
        improvement_median_db: current.improvement_median_db + 0.2,
        max_boost_db: scorecard.max_boost_db,
        induced_group_delay_rms_ms: scorecard.induced_group_delay_rms_ms,
        bass_modal_roughness_db_per_octave2: current.bass_post_modal_roughness_db_per_octave2,
    };
    let comparison =
        compare_quality_to_baseline(&scorecard, &baseline, QualityRegressionPolicy::default())
            .expect("comparison");
    assert!(comparison.violations.len() >= 3);
    assert!((comparison.improvement_delta_db + 0.2).abs() < 1e-12);
}

#[test]
fn quality_config_rejects_each_non_finite_band_endpoint_independently() {
    let mut invalid_min = config();
    invalid_min.min_freq_hz = f64::NAN;
    assert!(invalid_min.validate().is_err());

    let mut invalid_max = config();
    invalid_max.max_freq_hz = f64::INFINITY;
    assert!(invalid_max.validate().is_err());
}

#[test]
fn modal_roughness_excludes_non_finite_residuals() {
    assert_eq!(
        modal_roughness(&[20.0, 40.0, 80.0], &[0.0, f64::NAN, 0.0], 20.0, 80.0),
        None
    );
}

#[test]
fn normalized_seat_spread_uses_the_full_shared_band() {
    let first = curve(&[20.0, 40.0, 80.0], &[0.0, 0.0, 0.0]);
    let second = curve(&[20.0, 40.0, 80.0], &[0.0, 2.0, 0.0]);
    let (mean, maximum) =
        normalized_seat_spread(&[first, second], None, config()).expect("shared band");

    // Trapezoid weights are 1/4, 1/2, 1/4. Centering [0,2,0]
    // gives [-1,1,-1], hence exactly 0.5 dB spread at every bin.
    assert!((mean - 0.5).abs() < 1e-12);
    assert!((maximum - 0.5).abs() < 1e-12);
}

#[test]
fn sample_log_interpolates_at_the_geometric_midpoint() {
    let curve = curve(&[100.0, 1_000.0], &[0.0, 0.0]);
    let values = Array1::from(vec![0.0, 10.0]);
    let midpoint = (100.0_f64 * 1_000.0).sqrt();
    assert!((sample_log(&curve, midpoint, &values) - 5.0).abs() < 1e-12);
}

#[test]
fn induced_group_delay_unwraps_positive_phase_wraps() {
    let mut pre = curve(&[100.0, 200.0, 300.0], &[0.0, 0.0, 0.0]);
    let mut post = pre.clone();
    pre.phase = Some(Array1::zeros(3));
    post.phase = Some(Array1::from(vec![-170.0, 170.0, 150.0]));
    let observed = induced_group_delay_rms_ms(&pre, &post, config(), 0.0)
        .expect("group delay calculation")
        .expect("phase evidence");
    assert!(observed.abs() < 1e-12);
}

#[test]
fn induced_group_delay_unwraps_negative_phase_wraps() {
    let mut pre = curve(&[100.0, 200.0, 300.0], &[0.0, 0.0, 0.0]);
    let mut post = pre.clone();
    pre.phase = Some(Array1::zeros(3));
    post.phase = Some(Array1::from(vec![170.0, -170.0, -150.0]));
    let observed = induced_group_delay_rms_ms(&pre, &post, config(), 0.0)
        .expect("group delay calculation")
        .expect("phase evidence");

    assert!(observed.abs() < 1e-12);
}

#[test]
fn induced_group_delay_measures_dispersion_after_removing_bulk_latency() {
    let mut pre = curve(&[100.0, 200.0, 300.0], &[0.0, 0.0, 0.0]);
    let mut post = pre.clone();
    pre.phase = Some(Array1::zeros(3));
    // Successive phase slopes represent 1 ms and 2 ms of group delay.
    // Removing their 1.5 ms bulk component leaves +/-0.5 ms ripple.
    post.phase = Some(Array1::from(vec![0.0, -36.0, -108.0]));

    let observed = induced_group_delay_rms_ms(&pre, &post, config(), 0.0)
        .expect("group delay calculation")
        .expect("phase evidence");

    assert!((observed - 0.5).abs() < 1e-12);
}

#[test]
fn induced_group_delay_does_not_penalize_corrected_dispersion() {
    let mut pre = curve(&[100.0, 200.0, 300.0], &[0.0, 0.0, 0.0]);
    let mut post = pre.clone();
    // The input has 1/2 ms adjacent-bin group delays (0.5 ms ripple),
    // while the corrected output has constant delay (zero ripple).
    pre.phase = Some(Array1::from(vec![0.0, -36.0, -108.0]));
    post.phase = Some(Array1::from(vec![0.0, -36.0, -72.0]));

    let observed = induced_group_delay_rms_ms(&pre, &post, config(), 0.0)
        .expect("group delay calculation")
        .expect("phase evidence");

    assert!(observed.abs() < 1e-12);
}

#[test]
fn induced_group_delay_does_not_differentiate_roundoff_separated_band_edges() {
    let frequencies = [
        20.0,
        f64::from_bits(20.0_f64.to_bits() + 1),
        40.0,
        80.0,
        160.0,
    ];
    let mut pre = curve(&frequencies, &[0.0; 5]);
    pre.phase = Some(Array1::zeros(5));
    let mut post = pre.clone();
    let latency_ms = 85.33333333333333;
    post.phase = Some(Array1::from_iter(frequencies.iter().map(|frequency| {
        (-360.0 * frequency * latency_ms / 1000.0 + 180.0).rem_euclid(360.0) - 180.0
    })));
    post.phase.as_mut().unwrap()[1] += 1e-10;
    let observed = induced_group_delay_rms_ms(&pre, &post, config(), latency_ms)
        .unwrap()
        .unwrap();
    assert!(
        observed < 1e-7,
        "pure bulk delay acquired {observed} ms dispersion"
    );
    assert_eq!(
        post.freq.len(),
        5,
        "spectral observation bins must remain intact"
    );
}

#[test]
fn unresolved_phase_intervals_are_unassessed_instead_of_zero_dispersion() {
    let frequencies = [
        20.0,
        f64::from_bits(20.0_f64.to_bits() + 1),
        f64::from_bits(20.0_f64.to_bits() + 2),
    ];
    let mut input = curve(&frequencies, &[0.0; 3]);
    input.phase = Some(Array1::zeros(3));
    assert_eq!(
        induced_group_delay_rms_ms(&input, &input, config(), 0.0).unwrap(),
        None
    );
}

#[test]
fn induced_group_delay_uses_bulk_latency_to_dealias_sparse_phase() {
    let frequencies = [100.0, 1_000.0, 10_000.0];
    let latency_ms = 42.0;
    let mut pre = curve(&frequencies, &[0.0, 0.0, 0.0]);
    let mut post = pre.clone();
    pre.phase = Some(Array1::zeros(3));
    post.phase = Some(Array1::from_iter(frequencies.iter().map(|frequency| {
        let phase_deg = -360.0 * frequency * latency_ms / 1000.0;
        (phase_deg + 180.0).rem_euclid(360.0) - 180.0
    })));

    let observed = induced_group_delay_rms_ms(&pre, &post, config(), latency_ms)
        .expect("group delay calculation")
        .expect("phase evidence");

    assert!(
        observed < 1e-9,
        "pure FIR latency must not appear as ripple"
    );
}

fn wide_grid() -> Vec<f64> {
    vec![
        20.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0, 1000.0, 2000.0, 5000.0, 10_000.0, 20_000.0,
    ]
}

fn flat_curve(frequencies: &[f64], level: f64) -> Curve {
    curve(frequencies, &vec![level; frequencies.len()])
}

fn temporal_for(pre: &[Curve], post: &[Curve]) -> crate::TemporalQualityEvidence {
    derive_temporal_quality_evidence(&[], pre, post, 48_000.0)
}

#[test]
fn quality_mean_improvement_cannot_hide_worst_seat() {
    // F08: one seat's bass hump is fixed while another seat gains one.
    // Shapes (not flat offsets) survive level normalization, so the
    // median improvement stays positive while one seat regresses; the
    // worst-seat statistic and per-seat acceptance must not hide it.
    let frequencies = wide_grid();
    let target = flat_curve(&frequencies, 80.0);
    let hump = |level: f64| -> Vec<f64> {
        let mut values: Vec<_> = frequencies
            .iter()
            .map(|frequency| if *frequency <= 200.0 { level } else { 80.0 })
            .collect();
        // Keep the fixture's broadband reference fixed so the test isolates
        // one improved shape and one damaged shape, without a level change.
        center(&frequencies, &mut values);
        values.iter_mut().for_each(|value| *value += 80.0);
        values
    };
    let seat_a_pre = curve(&frequencies, &hump(86.0));
    let seat_a_post = flat_curve(&frequencies, 80.0);
    let seat_b_pre = flat_curve(&frequencies, 80.0);
    let seat_b_post = curve(&frequencies, &hump(84.0));
    // Held-out seat (zero training weight) improves: it must be
    // retained alongside the damaged training seat, not averaged away.
    let held_pre = curve(&frequencies, &hump(86.0));
    let held_post = flat_curve(&frequencies, 80.0);
    let training_pre = vec![seat_a_pre, seat_b_pre];
    let training_post = vec![seat_a_post, seat_b_post];

    let scorecard = evaluate_acoustic_quality(
        &training_pre,
        &training_post,
        &[held_pre],
        &[held_post],
        Some(&target),
        config(),
        temporal_for(&training_pre, &training_post),
    )
    .unwrap();
    assert!(
        scorecard.training.improvement_median_db > 0.0,
        "median hides the damage: {}",
        scorecard.training.improvement_median_db
    );
    assert!(
        scorecard.training.worst_position_improvement_db < 0.0,
        "worst seat must stay visible: {}",
        scorecard.training.worst_position_improvement_db
    );
    assert!(scorecard.held_out.is_some(), "held-out seat retained");

    let acceptance = crate::quality::evaluate_multi_seat_acceptance(
        &training_pre,
        &training_post,
        &[curve(&frequencies, &hump(86.0))],
        &[flat_curve(&frequencies, 80.0)],
        &target,
    )
    .unwrap();
    assert!(!acceptance.training.accepted());
    assert!(!acceptance.accepted(), "damaged seat rejects the candidate");
    assert_eq!(acceptance.training.worst_seat_index, Some(1));
    assert!(
        acceptance
            .training
            .worst_position_improvement_db
            .is_some_and(|worst| worst < 0.0)
    );
}

#[test]
fn quality_normalization_cannot_hide_output_loss() {
    // F11: one frozen normalization must retain a 6 dB broadband loss
    // in both residual scoring and unnormalized useful-output evidence.
    let frequencies = wide_grid();
    let pre = flat_curve(&frequencies, 80.0);
    let post = flat_curve(&frequencies, 74.0);
    let scorecard = evaluate_acoustic_quality(
        std::slice::from_ref(&pre),
        std::slice::from_ref(&post),
        &[],
        &[],
        None,
        config(),
        temporal_for(std::slice::from_ref(&pre), std::slice::from_ref(&post)),
    )
    .unwrap();
    assert!((scorecard.training.improvement_median_db + 6.0).abs() < 1e-9);
    assert!((scorecard.training.post_weighted_rms_median_db - 6.0).abs() < 1e-9);
    let evidence = &scorecard.useful_output[0];
    assert!(
        (evidence.unexplained_loss_rms_db - 6.0).abs() < 1e-9,
        "loss {}",
        evidence.unexplained_loss_rms_db
    );
    let gate = evaluate_quality_gate(&scorecard, QualityGatePolicy::default(), true);
    assert!(!gate.passed);
    assert!(
        gate.violations
            .contains(&String::from("unexplained_useful_output_loss"))
    );

    // The same trim as an explicitly permitted gain budget passes:
    // budgets sit beside normalized metrics, never hidden by them.
    let budgeted = evaluate_acoustic_quality_with_permitted_gain(
        &[pre],
        &[post],
        &[],
        &[],
        None,
        config(),
        temporal_for(
            &[flat_curve(&frequencies, 80.0)],
            &[flat_curve(&frequencies, 74.0)],
        ),
        // Authorized trims are negative for cuts: -6 dB permits the drop.
        -6.0,
    )
    .unwrap();
    assert!(budgeted.training.improvement_median_db.abs() < 1e-9);
    assert!(
        budgeted.useful_output[0].unexplained_loss_rms_db.abs() < 1e-9,
        "loss {}",
        budgeted.useful_output[0].unexplained_loss_rms_db
    );
    let gate = evaluate_quality_gate(&budgeted, QualityGatePolicy::default(), true);
    assert!(gate.passed, "budgeted trim passes: {gate:?}");
}

#[test]
fn quality_bass_only_keeps_upper_evaluation_band() {
    // F14: bass is corrected while an unrelated +3 dB upper-band shelf
    // damages timbre. Evaluation keeps the full band (a bass-only
    // correction band never narrows it) and the timbre guard catches
    // the damage. Absolute levels pin the bands apart exactly.
    let frequencies = wide_grid();
    let target = flat_curve(&frequencies, 80.0);
    // Split between grid bins so no shared bin straddles the bands.
    let unnormalized = QualityEvaluationConfig {
        normalize_level: false,
        schroeder_hz: Some(250.0),
        ..config()
    };
    let pre_spl: Vec<f64> = frequencies
        .iter()
        .map(|frequency| if *frequency <= 200.0 { 86.0 } else { 80.0 })
        .collect();
    let post_spl: Vec<f64> = frequencies
        .iter()
        .map(|frequency| if *frequency <= 200.0 { 80.0 } else { 83.0 })
        .collect();
    let pre = curve(&frequencies, &pre_spl);
    let post = curve(&frequencies, &post_spl);

    let scorecard = evaluate_acoustic_quality(
        std::slice::from_ref(&pre),
        std::slice::from_ref(&post),
        &[],
        &[],
        Some(&target),
        unnormalized,
        temporal_for(std::slice::from_ref(&pre), std::slice::from_ref(&post)),
    )
    .unwrap();
    assert_eq!(scorecard.evaluated_band_hz, [20.0, 20_000.0]);
    assert!(
        scorecard
            .training
            .bass_post_weighted_rms_db
            .is_some_and(|bass| bass < 1e-9),
        "bass corrected"
    );
    let upper_pre = scorecard.training.upper_pre_weighted_rms_db.unwrap();
    let upper_post = scorecard.training.upper_post_weighted_rms_db.unwrap();
    assert!(upper_pre.abs() < 1e-9);
    assert!((upper_post - 3.0).abs() < 1e-9);
    let gate = evaluate_quality_gate(&scorecard, QualityGatePolicy::default(), true);
    assert!(!gate.passed);
    assert!(
        gate.violations
            .contains(&String::from("upper_band_timbre_regressed"))
    );

    // Correction and evaluation bands stay distinct inputs: a bass-only
    // correction band narrows neither the observation nor the verdict.
    let support =
        describe_assessed_support(&scorecard, Some([20.0, 20_000.0]), Some([20.0, 200.0]), &[]);
    assert_eq!(support.evaluated_band_hz, [20.0, 20_000.0]);
    assert_eq!(support.correction_band_hz, Some([20.0, 200.0]));
    assert!(support.unassessed_bands_hz.is_empty());
}

#[test]
fn quality_missing_band_is_unassessed() {
    // F05/F06: curves covering 20-200 Hz of a 20 Hz-20 kHz evaluation
    // leave the upper band unassessed (None, never zero), and disjoint
    // inputs error instead of scoring. Alignment stays on supported
    // overlap; nothing is interpolated across the coverage gap.
    let narrow = vec![20.0, 50.0, 100.0, 150.0, 200.0];
    let target = flat_curve(&narrow, 80.0);
    let pre = curve(&narrow, &[86.0, 85.0, 84.0, 83.0, 82.0]);
    let post = curve(&narrow, &[81.0, 80.5, 80.0, 80.0, 80.0]);
    let scorecard = evaluate_acoustic_quality(
        std::slice::from_ref(&pre),
        std::slice::from_ref(&post),
        &[],
        &[],
        Some(&target),
        config(),
        temporal_for(std::slice::from_ref(&pre), std::slice::from_ref(&post)),
    )
    .unwrap();
    assert_eq!(scorecard.evaluated_band_hz, [20.0, 20_000.0]);
    assert_eq!(scorecard.measurement_overlap_hz, Some([20.0, 200.0]));
    assert!(
        scorecard.training.upper_pre_weighted_rms_db.is_none()
            && scorecard.training.upper_post_weighted_rms_db.is_none(),
        "upper band without support is unassessed, not zero"
    );
    let support = describe_assessed_support(
        &scorecard,
        None,
        None,
        &[String::from("k2-eligibility-seat-0")],
    );
    assert_eq!(support.unassessed_bands_hz, vec![[200.0, 20_000.0]]);
    assert_eq!(
        support.evidence_refs,
        vec![String::from("k2-eligibility-seat-0")]
    );

    // Disjoint support never scores: no zip-by-index, no passing grade.
    let low = flat_curve(&[20.0, 50.0, 100.0], 80.0);
    let high = flat_curve(&[500.0, 750.0, 1000.0], 80.0);
    assert!(
        evaluate_acoustic_quality(
            &[low],
            &[high],
            &[],
            &[],
            None,
            config(),
            temporal_for(
                &[flat_curve(&[20.0, 50.0, 100.0], 80.0)],
                &[flat_curve(&[500.0, 750.0, 1000.0], 80.0)]
            ),
        )
        .is_err()
    );
}
