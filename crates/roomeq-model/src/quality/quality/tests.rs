use super::evaluate::evaluate_acoustic_quality;
use super::evaluate::evaluate_acoustic_quality_with_permitted_gain;
use super::evaluate::evaluate_partition_with_permitted_gain;
use super::evaluate::evaluate_quality_gate;
use super::quality_evaluation_config::QualityEvaluationConfig;
use super::quality_gate_policy::QualityGatePolicy;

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

