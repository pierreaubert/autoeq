
use super::super::metrics::{percentile, rms, weighted_mean, weighted_rms};
use super::frozen_output_loss::{bass_bins, loss_rms, output_losses, target_shortfall_rms};
use super::helpers::band_rms;
use super::helpers::center_pair;
use super::helpers::curve_max_freq;
use super::helpers::frozen_samples_sha256;
use super::helpers::modal_roughness;
use super::helpers::relative_target_hash_sample;
use super::helpers::sample_log;
use super::helpers::sampled_loss_bands;
use super::helpers::validate_pairs;
use super::quality_evaluation_config::QualityEvaluationConfig;
use super::quality_evaluation_config::aligned_samples;
use super::quality_evaluation_config::induced_group_delay_rms_ms;
use super::quality_evaluation_config::normalized_seat_spread;
use super::quality_gate_policy::QualityGatePolicy;
use super::types::QualityGateReport;
use autoeq_core::Curve;
#[doc(inline)]
pub use roomeq_model::{
    AcousticQualityScorecard, QualityPartitionMetrics, TemporalQualityEvidence,
};

/// Score per-seat pre/post residuals against an optional target.
///
/// Measure contract: partition `pre/post_p95_abs_residual_db` and
/// `post_worst_abs_residual_db` are pooled unweighted-bin statistics across
/// the partition's seats, while per-seat `weighted_rms`, the fitted reference
/// level, and mean seat spread use normalized log-frequency trapezoid weights.
/// Neither p95 is the same metric as the ERB-rate-weighted
/// correction-acceptance p95 or the log-frequency oracle p95: never compare
/// them across paths as if they were.
pub fn evaluate_acoustic_quality(
    training_pre: &[Curve],
    training_post: &[Curve],
    held_out_pre: &[Curve],
    held_out_post: &[Curve],
    target: Option<&Curve>,
    config: QualityEvaluationConfig,
    temporal: TemporalQualityEvidence,
) -> Result<AcousticQualityScorecard, String> {
    evaluate_acoustic_quality_with_permitted_gain(
        training_pre,
        training_post,
        held_out_pre,
        held_out_post,
        target,
        config,
        temporal,
        0.0,
    )
}

/// Score shape and useful output separately. `permitted_gain_db` is an explicit
/// authorized broadband trim, not a gain fitted to the candidate or target.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_acoustic_quality_with_permitted_gain(
    training_pre: &[Curve],
    training_post: &[Curve],
    held_out_pre: &[Curve],
    held_out_post: &[Curve],
    target: Option<&Curve>,
    config: QualityEvaluationConfig,
    temporal: TemporalQualityEvidence,
    permitted_gain_db: f64,
) -> Result<AcousticQualityScorecard, String> {
    if !permitted_gain_db.is_finite() {
        return Err("invalid permitted acoustic gain".into());
    }
    config.validate()?;
    validate_pairs("training", training_pre, training_post)?;
    if !held_out_pre.is_empty() || !held_out_post.is_empty() {
        validate_pairs("held-out", held_out_pre, held_out_post)?;
    }
    if let Some(target) = target {
        target
            .validate("quality target")
            .map_err(|error| error.to_string())?;
    }

    let training = evaluate_partition_with_permitted_gain(
        training_pre,
        training_post,
        target,
        config,
        permitted_gain_db,
    )?;
    let held_out = (!held_out_pre.is_empty())
        .then(|| {
            evaluate_partition_with_permitted_gain(
                held_out_pre,
                held_out_post,
                target,
                config,
                permitted_gain_db,
            )
        })
        .transpose()?;

    let mut corrections = Vec::new();
    let mut group_delays = Vec::new();
    let all_pairs = training_pre
        .iter()
        .zip(training_post)
        .chain(held_out_pre.iter().zip(held_out_post));
    let mut overlap_low = config.min_freq_hz;
    let mut overlap_high = config.max_freq_hz;
    for (pre, post) in all_pairs {
        let samples = aligned_samples(pre, post, target, config)?;
        corrections.extend(samples.iter().map(|sample| sample.post - sample.pre));
        if let Some(value) =
            induced_group_delay_rms_ms(pre, post, config, temporal.latency_ms.unwrap_or(0.0))?
        {
            group_delays.push(value);
        }
        overlap_low = overlap_low.max(pre.freq[0]).max(post.freq[0]);
        overlap_high = overlap_high
            .min(curve_max_freq(pre)?)
            .min(curve_max_freq(post)?);
    }
    let correction_rms_db = rms(&corrections);
    let max_boost_db = corrections
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let max_cut_db = corrections.iter().copied().fold(f64::INFINITY, f64::min);
    let induced_group_delay_rms_ms = (!group_delays.is_empty()).then(|| rms(&group_delays));
    let finite = [
        correction_rms_db,
        max_boost_db,
        max_cut_db,
        overlap_low,
        overlap_high,
    ]
    .into_iter()
    .all(f64::is_finite)
        && induced_group_delay_rms_ms.is_none_or(f64::is_finite);

    let mut useful_output = Vec::new();
    for (partition, pre, post) in [
        ("training", training_pre, training_post),
        ("held_out", held_out_pre, held_out_post),
    ] {
        for (seat_index, (pre, post)) in pre.iter().zip(post).enumerate() {
            let samples = aligned_samples(pre, post, target, config)?;
            let frequencies: Vec<_> = samples.iter().map(|s| s.frequency).collect();
            let changes: Vec<_> = samples.iter().map(|s| s.post - s.pre).collect();
            let losses = output_losses(&samples, target.is_some(), permitted_gain_db);
            let bass_count = bass_bins(&frequencies);
            let rms_loss = loss_rms(&frequencies, &losses, bass_count);
            let bass_band =
                (bass_count >= 2).then(|| [frequencies[0], frequencies[bass_count - 1]]);
            let worst = losses
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0;
            let extension_edge = frequencies[0] * 2.0;
            let extension_count = frequencies
                .iter()
                .take_while(|frequency| **frequency <= extension_edge)
                .count();
            let extension_band =
                (extension_count >= 2).then(|| [frequencies[0], frequencies[extension_count - 1]]);
            let extension_loss = (extension_count >= 2).then(|| {
                weighted_mean(&frequencies[..extension_count], &losses[..extension_count])
            });
            let peak_pre = samples
                .iter()
                .map(|sample| sample.pre)
                .fold(f64::NEG_INFINITY, f64::max);
            let peak_post = samples
                .iter()
                .map(|sample| sample.post)
                .fold(f64::NEG_INFINITY, f64::max);
            useful_output.push(roomeq_model::UsefulOutputEvidence {
                logical_input: None,
                partition: partition.into(),
                seat_index,
                permitted_gain_db,
                evaluated_band_hz: [frequencies[0], *frequencies.last().unwrap()],
                mean_level_change_db: weighted_mean(&frequencies, &changes),
                unexplained_loss_rms_db: rms_loss.full_band_db,
                worst_unexplained_loss_db: Some(losses[worst]),
                worst_loss_frequency_hz: (losses[worst] > 0.0).then_some(frequencies[worst]),
                loss_band_threshold_db: Some(3.0),
                loss_bands: sampled_loss_bands(&frequencies, &losses, 3.0),
                bass_evaluated_band_hz: bass_band,
                bass_unexplained_loss_rms_db: rms_loss.bass_db,
                target_shortfall_rms_db: target
                    .map(|_| target_shortfall_rms(&samples, &frequencies)),
                extension_band_hz: extension_band,
                extension_loss_db: extension_loss,
                peak_demand_change_db: (peak_pre.is_finite() && peak_post.is_finite())
                    .then_some(peak_post - peak_pre),
            });
        }
    }
    Ok(AcousticQualityScorecard {
        useful_output,
        final_seats: Vec::new(),
        training,
        held_out,
        correction_rms_db,
        max_boost_db,
        // Graph-side bound; replay computes it where channels exist.
        max_electrical_boost_db: None,
        max_cut_db,
        induced_group_delay_rms_ms,
        temporal,
        correction_band_hz: None,
        evaluated_band_hz: [config.min_freq_hz, config.max_freq_hz],
        measurement_overlap_hz: Some([overlap_low, overlap_high]),
        finite,
    })
}

pub fn evaluate_quality_gate(
    scorecard: &AcousticQualityScorecard,
    policy: QualityGatePolicy,
    enforce: bool,
) -> QualityGateReport {
    let mut violations = Vec::new();
    let mut advisories = Vec::new();
    if !policy.max_unexplained_output_loss_db.is_finite()
        || policy.max_unexplained_output_loss_db < 0.0
        || !policy.max_target_shortfall_db.is_finite()
        || policy.max_target_shortfall_db < 0.0
    {
        violations.push("invalid_useful_output_policy".into());
    }
    if !scorecard.finite {
        violations.push("non_finite_quality_metrics".to_string());
    }
    if scorecard.useful_output.is_empty() {
        violations.push("useful_output_evidence_unavailable".into());
    }
    for evidence in &scorecard.useful_output {
        if !evidence.unexplained_loss_rms_db.is_finite()
            || !evidence.mean_level_change_db.is_finite()
            || !evidence.permitted_gain_db.is_finite()
            || evidence
                .bass_unexplained_loss_rms_db
                .is_some_and(|v| !v.is_finite())
            || evidence
                .target_shortfall_rms_db
                .is_some_and(|v| !v.is_finite())
        {
            violations.push("non_finite_useful_output_metrics".into());
        } else if evidence.unexplained_loss_rms_db > policy.max_unexplained_output_loss_db {
            violations.push("unexplained_useful_output_loss".into());
        }
        if evidence
            .bass_unexplained_loss_rms_db
            .is_some_and(|v| v > policy.max_unexplained_output_loss_db)
        {
            violations.push("unexplained_bass_output_loss".into());
        }
        if evidence
            .target_shortfall_rms_db
            .is_some_and(|v| v > policy.max_target_shortfall_db)
        {
            advisories.push("best_effort_target_shortfall".into());
        }
    }
    violations.sort();
    violations.dedup();
    advisories.sort();
    advisories.dedup();
    if scorecard.max_boost_db > policy.max_boost_db {
        violations.push("maximum_boost_exceeded".to_string());
    }
    if let Some(held_out) = &scorecard.held_out {
        if held_out.improvement_median_db < policy.min_held_out_improvement_db {
            violations.push("held_out_improvement_below_threshold".to_string());
        }
        if held_out.post_p95_abs_residual_db
            > held_out.pre_p95_abs_residual_db + policy.max_p95_regression_db
        {
            violations.push("held_out_p95_residual_regressed".to_string());
        }
    } else {
        advisories.push("held_out_measurements_unavailable".to_string());
    }
    // Timbre guard: score held-out when it exists, otherwise training. Either
    // partition regressing above Schroeder while the modal band improves means
    // the correction traded bass flatness for audible harm elsewhere.
    let timbre = scorecard.held_out.as_ref().unwrap_or(&scorecard.training);
    if let (Some(pre), Some(post)) = (
        timbre.upper_pre_weighted_rms_db,
        timbre.upper_post_weighted_rms_db,
    ) && post > pre + policy.max_upper_band_regression_db
    {
        violations.push("upper_band_timbre_regressed".to_string());
    }
    QualityGateReport {
        passed: !enforce || violations.is_empty(),
        enforced: enforce,
        violations,
        advisories,
    }
}

pub(super) fn evaluate_partition_with_permitted_gain(
    pre: &[Curve],
    post: &[Curve],
    target: Option<&Curve>,
    config: QualityEvaluationConfig,
    permitted_gain_db: f64,
) -> Result<QualityPartitionMetrics, String> {
    let mut frozen_grid_residual = Vec::with_capacity(pre.len());
    let mut pre_rms_values = Vec::new();
    let mut post_rms_values = Vec::new();
    let mut pre_abs = Vec::new();
    let mut post_abs = Vec::new();
    let mut bass_post = Vec::new();
    let mut upper_pre = Vec::new();
    let mut upper_post = Vec::new();
    let mut bass_pre_modal_roughness = Vec::new();
    let mut bass_post_modal_roughness = Vec::new();
    for (curve_index, (pre, post)) in pre.iter().zip(post).enumerate() {
        let samples = aligned_samples(pre, post, target, config)?;
        let mut pre_residual: Vec<f64> = samples.iter().map(|s| s.pre - s.target).collect();
        let mut post_residual: Vec<f64> = samples.iter().map(|s| s.post - s.target).collect();
        let frequencies: Vec<f64> = samples.iter().map(|s| s.frequency).collect();
        let reference_samples = aligned_samples(pre, pre, target, config)?;
        let reference_frequencies: Vec<_> = reference_samples
            .iter()
            .map(|sample| sample.frequency)
            .collect();
        let mut reference_residual: Vec<_> = reference_samples
            .iter()
            .map(|sample| sample.pre - sample.target)
            .collect();
        let (reference, offset) = if config.normalize_level {
            // Candidate-native samples stay eligible for safety metrics, but
            // cannot change the level fitted to the uncorrected measurement.
            let reference = reference_residual[0];
            reference_residual
                .iter_mut()
                .for_each(|value| *value -= reference);
            let offset = weighted_mean(&reference_frequencies, &reference_residual);
            reference_residual
                .iter_mut()
                .for_each(|value| *value -= offset);
            center_pair(
                &mut pre_residual,
                &mut post_residual,
                reference,
                offset,
                permitted_gain_db,
            );
            (reference, offset)
        } else {
            (0.0, 0.0)
        };
        let post_reference_gain_db = if config.normalize_level {
            permitted_gain_db
        } else {
            0.0
        };
        let band = [
            reference_frequencies[0],
            *reference_frequencies.last().unwrap(),
        ];
        let post_covers_baseline_grid = post.freq[0] <= band[0] && curve_max_freq(post)? >= band[1];
        let fixed_pre_rms = weighted_rms(&reference_frequencies, &reference_residual);
        let fixed_post_rms = post_covers_baseline_grid.then(|| {
            let residual: Vec<_> = reference_samples
                .iter()
                .map(|sample| {
                    sample_log(post, sample.frequency, &post.spl)
                        - sample.target
                        - reference
                        - offset
                        - post_reference_gain_db
                })
                .collect();
            weighted_rms(&reference_frequencies, &residual)
        });
        let relative_target_reference = config.normalize_level.then(|| {
            // A relative target's arbitrary constant cancels from the fitted
            // residual. Express its comparison basis with a zero first target
            // sample, retaining the original target and offset below. This
            // changes no score, safety sample, or absolute-target contract.
            let target_level_removed_db = reference_samples[0].target;
            let anchored_residual: Vec<_> = reference_samples
                .iter()
                .map(|sample| sample.pre - (sample.target - target_level_removed_db))
                .collect();
            roomeq_model::RelativeTargetReference {
                method: "first_baseline_frequency_target_level_nanodb_v1".into(),
                target_level_removed_db,
                target_shape_sha256: frozen_samples_sha256(reference_samples.iter().map(
                    |sample| relative_target_hash_sample(sample.target - target_level_removed_db),
                )),
                level_offset_db: weighted_mean(&reference_frequencies, &anchored_residual),
            }
        });
        frozen_grid_residual.push(roomeq_model::FrozenGridResidualEvidence {
            logical_input: None,
            curve_index,
            frequency_grid_sha256: frozen_samples_sha256(
                reference_samples.iter().map(|sample| sample.frequency),
            ),
            baseline_samples_sha256: frozen_samples_sha256(
                reference_samples.iter().map(|sample| sample.pre),
            ),
            target_samples_sha256: frozen_samples_sha256(
                reference_samples.iter().map(|sample| sample.target),
            ),
            sample_count: reference_samples.len(),
            evaluated_band_hz: band,
            normalized_to_pre: config.normalize_level,
            level_offset_db: reference + offset,
            relative_target_reference,
            post_reference_gain_db,
            pre_weighted_rms_db: fixed_pre_rms,
            post_weighted_rms_db: fixed_post_rms,
            improvement_db: fixed_post_rms.map(|post| fixed_pre_rms - post),
            post_covers_baseline_grid,
        });
        pre_rms_values.push(weighted_rms(&frequencies, &pre_residual));
        post_rms_values.push(weighted_rms(&frequencies, &post_residual));
        pre_abs.extend(pre_residual.iter().map(|value| value.abs()));
        post_abs.extend(post_residual.iter().map(|value| value.abs()));
        if let Some(split) = config.schroeder_hz {
            if let Some(value) = band_rms(&frequencies, &post_residual, config.min_freq_hz, split) {
                bass_post.push(value);
            }
            if let Some(value) = band_rms(&frequencies, &pre_residual, split, config.max_freq_hz) {
                upper_pre.push(value);
            }
            if let Some(value) = band_rms(&frequencies, &post_residual, split, config.max_freq_hz) {
                upper_post.push(value);
            }
            if let Some(value) =
                modal_roughness(&frequencies, &pre_residual, config.min_freq_hz, split)
            {
                bass_pre_modal_roughness.push(value);
            }
            if let Some(value) =
                modal_roughness(&frequencies, &post_residual, config.min_freq_hz, split)
            {
                bass_post_modal_roughness.push(value);
            }
        }
    }
    let (mean_spread, max_spread) = normalized_seat_spread(post, target, config)?;
    let worst_position_improvement_db = pre_rms_values
        .iter()
        .zip(&post_rms_values)
        .map(|(pre, post)| pre - post)
        .fold(f64::INFINITY, f64::min);
    let pre_median = percentile(pre_rms_values, 0.5);
    let post_median = percentile(post_rms_values, 0.5);
    let bass_pre_modal_roughness_db_per_octave2 =
        (!bass_pre_modal_roughness.is_empty()).then(|| percentile(bass_pre_modal_roughness, 0.5));
    let bass_post_modal_roughness_db_per_octave2 =
        (!bass_post_modal_roughness.is_empty()).then(|| percentile(bass_post_modal_roughness, 0.5));
    let bass_modal_roughness_improvement_db_per_octave2 = bass_pre_modal_roughness_db_per_octave2
        .zip(bass_post_modal_roughness_db_per_octave2)
        .map(|(pre, post)| pre - post);
    Ok(QualityPartitionMetrics {
        configured_baseline: None,
        frozen_grid_residual,
        curve_count: pre.len(),
        pre_weighted_rms_median_db: pre_median,
        post_weighted_rms_median_db: post_median,
        improvement_median_db: pre_median - post_median,
        worst_position_improvement_db,
        pre_p95_abs_residual_db: percentile(pre_abs, 0.95),
        post_p95_abs_residual_db: percentile(post_abs.clone(), 0.95),
        post_worst_abs_residual_db: post_abs.into_iter().fold(0.0, f64::max),
        mean_normalized_seat_spread_db: mean_spread,
        max_normalized_seat_spread_db: max_spread,
        bass_post_weighted_rms_db: (!bass_post.is_empty()).then(|| percentile(bass_post, 0.5)),
        upper_pre_weighted_rms_db: (!upper_pre.is_empty()).then(|| percentile(upper_pre, 0.5)),
        upper_post_weighted_rms_db: (!upper_post.is_empty()).then(|| percentile(upper_post, 0.5)),
        bass_pre_modal_roughness_db_per_octave2,
        bass_post_modal_roughness_db_per_octave2,
        bass_modal_roughness_improvement_db_per_octave2,
    })
}
