
use super::super::metrics::{rms, weighted_percentile};
use super::helpers::check_seat_grid;
use super::helpers::validate_shared_grid;
use super::multi_seat_acceptance::MultiSeatAcceptance;
use super::runtime::runtime_epsilon;
use super::seat_partition_acceptance::SeatPartitionAcceptance;
use super::types::SeatSpectralOutcome;
use autoeq_core::{Curve, MeasurementQuality, MeasurementQualityReport};
pub use roomeq_model::{
    CorrectionAcceptancePolicy, CorrectionAcceptanceReport, CorrectionDecision,
    CorrectionMetricSummary,
};

/// Evaluate a single pre/post/target triplet against a fixture policy.
///
/// Frequency-measure contract: `pre/post_target_weighted_rms_db`,
/// `improvement_db`, `correction_rms_db`, and `post_p95_abs_residual_db` are
/// all integrated with the ERB-rate measure identified by
/// `auditory_frequency_measure` (`autoeq_core::AUDITORY_FREQUENCY_MEASURE_VERSION`).
/// `post_worst_abs_residual_db` is a bin maximum, not measure-integrated.
/// None of these values is comparable with the log-frequency oracle-path
/// metrics (`ORACLE_FREQUENCY_MEASURE_VERSION` in `super::metrics`) as if it
/// were the same metric, even where field names look alike.
pub fn evaluate_correction_acceptance(
    pre: &Curve,
    post: &Curve,
    target: &Curve,
    measurement_quality: Option<&MeasurementQualityReport>,
    policy: CorrectionAcceptancePolicy,
) -> Result<CorrectionAcceptanceReport, String> {
    validate_shared_grid(pre, post, target)?;
    let pre_residual: Vec<f64> = pre
        .spl
        .iter()
        .zip(&target.spl)
        .map(|(value, target)| value - target)
        .collect();
    let post_residual: Vec<f64> = post
        .spl
        .iter()
        .zip(&target.spl)
        .map(|(value, target)| value - target)
        .collect();
    let correction: Vec<f64> = post
        .spl
        .iter()
        .zip(&pre.spl)
        .map(|(post, pre)| post - pre)
        .collect();
    if pre_residual
        .iter()
        .chain(&post_residual)
        .chain(&correction)
        .any(|value| !value.is_finite())
    {
        return Err("correction acceptance received non-finite curve data".to_string());
    }

    let pre_rms = autoeq_core::erb_rate_weighted_rms(&pre.freq, &pre_residual)
        .ok_or_else(|| "could not compute ERB-rate-weighted pre-correction RMS".to_string())?;
    let post_rms = autoeq_core::erb_rate_weighted_rms(&post.freq, &post_residual)
        .ok_or_else(|| "could not compute ERB-rate-weighted post-correction RMS".to_string())?;
    let improvement = pre_rms - post_rms;
    let improvement_ratio = if pre_rms > 1e-9 {
        improvement / pre_rms
    } else {
        0.0
    };
    // ERB-rate-weighted 0.95 quantile under the same auditory frequency
    // measure as the RMS fields above. The previous unweighted bin percentile
    // moved when a narrow band was duplicated/densified without any change to
    // the physical response; the weighted quantile only sees the band's
    // measure weight.
    let erb_weights = autoeq_core::erb_rate_cell_widths(&post.freq);
    let erb_weights = erb_weights.as_slice().unwrap_or(&[]);
    let absolute_residual: Vec<f64> = post_residual.iter().map(|value| value.abs()).collect();
    let post_p95 = weighted_percentile(&absolute_residual, erb_weights, 0.95);
    // Correction energy under the same ERB-rate measure as pre/post RMS, so
    // the "already good" overcorrection check compares like with like.
    let correction_rms = autoeq_core::erb_rate_weighted_rms(&post.freq, &correction)
        .unwrap_or_else(|| rms(&correction));
    let metrics = CorrectionMetricSummary {
        auditory_frequency_measure: autoeq_core::AUDITORY_FREQUENCY_MEASURE_VERSION.to_string(),
        pre_target_weighted_rms_db: pre_rms,
        post_target_weighted_rms_db: post_rms,
        improvement_db: improvement,
        improvement_ratio,
        post_p95_abs_residual_db: post_p95,
        post_worst_abs_residual_db: absolute_residual.iter().copied().fold(0.0, f64::max),
        correction_rms_db: correction_rms,
        max_abs_correction_db: correction
            .iter()
            .map(|value| value.abs())
            .fold(0.0, f64::max),
    };

    let mut violations = Vec::new();
    match policy {
        CorrectionAcceptancePolicy::RuntimeSafety => {
            if post_rms > pre_rms + runtime_epsilon(pre_rms) {
                violations.push("target_weighted_rms_regressed".to_string());
            }
        }
        CorrectionAcceptancePolicy::CorrectableFixture => {
            if improvement < 0.25 || improvement_ratio < 0.10 {
                violations.push("meaningful_audible_improvement_not_reached".to_string());
            }
        }
        CorrectionAcceptancePolicy::AlreadyGoodFixture => {
            if metrics.correction_rms_db > 0.5 || metrics.max_abs_correction_db > 1.0 {
                violations.push("already_good_input_overcorrected".to_string());
            }
            if post_rms > pre_rms + runtime_epsilon(pre_rms) {
                violations.push("already_good_input_regressed".to_string());
            }
        }
        CorrectionAcceptancePolicy::PoorMeasurementFixture => {
            let scale = measurement_quality
                .map(|report| report.correction_depth_scale)
                .unwrap_or(0.35);
            if scale > 0.35 || metrics.max_abs_correction_db > 3.0 {
                violations.push("poor_measurement_correction_not_restrained".to_string());
            }
        }
    }
    if measurement_quality.is_some_and(|report| report.quality == MeasurementQuality::Unusable) {
        violations.push("measurement_unusable".to_string());
    }

    Ok(CorrectionAcceptanceReport {
        policy,
        runtime_policy: None,
        decision: if violations.is_empty() {
            CorrectionDecision::Accepted
        } else {
            CorrectionDecision::IdentityFallback
        },
        accepted: violations.is_empty(),
        outcome: if violations.is_empty() {
            roomeq_model::RoomEqOutcome::Accepted
        } else {
            roomeq_model::RoomEqOutcome::Unchanged
        },
        metrics,
        violations,
        realized_processing: None,
        processing_fallback: None,
        observations: Vec::new(),
        reverted_stages: Vec::new(),
        acoustic_quality: None,
        realization_quality: None,
    })
}

/// Evaluate per-seat runtime acceptance for training seats and, when given,
/// held-out seats against one shared target.
///
/// Unlike [`evaluate_correction_acceptance`], a structurally broken seat
/// (misaligned grid) aborts with `Err`, while a seat with non-finite curve
/// data is retained with unavailable (`None`) metrics and `accepted == false`
/// so the damaged seat stays visible next to the aggregate instead of failing
/// the whole evaluation opaquely. A seat regresses when its ERB-rate-weighted
/// post RMS exceeds its pre RMS beyond the runtime epsilon; absent metrics
/// never count as passing.
pub fn evaluate_multi_seat_acceptance(
    training_pre: &[Curve],
    training_post: &[Curve],
    held_out_pre: &[Curve],
    held_out_post: &[Curve],
    target: &Curve,
) -> Result<MultiSeatAcceptance, String> {
    let frequency_measure = autoeq_core::AUDITORY_FREQUENCY_MEASURE_VERSION.to_string();
    let training = evaluate_seat_partition(training_pre, training_post, target, "training")?;
    if training.seats.is_empty() {
        return Err("multi-seat acceptance needs a non-empty training seat set".to_string());
    }
    let held_out = if held_out_pre.is_empty() && held_out_post.is_empty() {
        None
    } else {
        Some(evaluate_seat_partition(
            held_out_pre,
            held_out_post,
            target,
            "held-out",
        )?)
    };
    Ok(MultiSeatAcceptance {
        frequency_measure,
        training,
        held_out,
    })
}

pub(super) fn evaluate_seat_partition(
    pre: &[Curve],
    post: &[Curve],
    target: &Curve,
    label: &str,
) -> Result<SeatPartitionAcceptance, String> {
    if pre.len() != post.len() {
        return Err(format!(
            "{label} multi-seat acceptance needs equal pre/post seat counts"
        ));
    }
    let mut seats = Vec::with_capacity(pre.len());
    for (seat_index, (pre, post)) in pre.iter().zip(post.iter()).enumerate() {
        seats.push(evaluate_seat(pre, post, target, seat_index, label)?);
    }
    let mut worst_seat_index = None;
    let mut worst_improvement = f64::INFINITY;
    for seat in &seats {
        if let Some(improvement) = seat.improvement_db
            && improvement < worst_improvement
        {
            worst_improvement = improvement;
            worst_seat_index = Some(seat.seat_index);
        }
    }
    Ok(SeatPartitionAcceptance {
        frequency_measure: autoeq_core::AUDITORY_FREQUENCY_MEASURE_VERSION.to_string(),
        seats,
        primary_seat_index: 0,
        worst_seat_index,
        worst_position_improvement_db: worst_seat_index.map(|_| worst_improvement),
    })
}

pub(super) fn evaluate_seat(
    pre: &Curve,
    post: &Curve,
    target: &Curve,
    seat_index: usize,
    label: &str,
) -> Result<SeatSpectralOutcome, String> {
    check_seat_grid(pre, post, target, seat_index, label)?;
    let unavailable = |violation: &str| SeatSpectralOutcome {
        seat_index,
        pre_target_weighted_rms_db: None,
        post_target_weighted_rms_db: None,
        improvement_db: None,
        post_p95_abs_residual_db: None,
        accepted: false,
        violations: vec![violation.to_string()],
    };
    if pre
        .spl
        .iter()
        .chain(&post.spl)
        .chain(&target.spl)
        .any(|value| !value.is_finite())
    {
        return Ok(unavailable("seat_non_finite_curve_data"));
    }
    let pre_residual: Vec<f64> = pre
        .spl
        .iter()
        .zip(&target.spl)
        .map(|(value, target)| value - target)
        .collect();
    let post_residual: Vec<f64> = post
        .spl
        .iter()
        .zip(&target.spl)
        .map(|(value, target)| value - target)
        .collect();
    let (Some(pre_rms), Some(post_rms)) = (
        autoeq_core::erb_rate_weighted_rms(&pre.freq, &pre_residual),
        autoeq_core::erb_rate_weighted_rms(&post.freq, &post_residual),
    ) else {
        return Ok(unavailable("seat_metric_unavailable"));
    };
    let erb_weights = autoeq_core::erb_rate_cell_widths(&post.freq);
    let post_abs: Vec<f64> = post_residual.iter().map(|value| value.abs()).collect();
    let post_p95 = weighted_percentile(&post_abs, erb_weights.as_slice().unwrap_or(&[]), 0.95);
    let improvement = pre_rms - post_rms;
    let mut violations = Vec::new();
    if post_rms > pre_rms + runtime_epsilon(pre_rms) {
        violations.push("seat_target_weighted_rms_regressed".to_string());
    }
    Ok(SeatSpectralOutcome {
        seat_index,
        pre_target_weighted_rms_db: Some(pre_rms),
        post_target_weighted_rms_db: Some(post_rms),
        improvement_db: Some(improvement),
        post_p95_abs_residual_db: Some(post_p95),
        accepted: violations.is_empty(),
        violations,
    })
}
