
use super::consts::BOOST_HEADROOM_TOLERANCE_DB;
use super::helpers::finite_gate_extreme;
pub use roomeq_model::CorrectionAcceptanceReport;

pub(super) fn runtime_epsilon(pre_rms: f64) -> f64 {
    (pre_rms.abs() * 1e-4).max(1e-6)
}

/// Describe recorded runtime failures with their actual numeric boundaries.
///
/// This does not reassess or change acceptance. Missing or nonnumeric evidence
/// retains an absent observed value and margin; it never becomes a zero margin.
/// Positive signed margins exceed the boundary. Residual limits retain their
/// existing prerequisite that the residual distribution also regressed.
pub fn runtime_acceptance_failure_checks(
    report: &CorrectionAcceptanceReport,
) -> Vec<roomeq_model::StageCheck> {
    let quality = report.acoustic_quality.as_ref();
    let policy = report.runtime_policy.as_ref();
    let partitions = || {
        quality
            .into_iter()
            .flat_map(|quality| std::iter::once(&quality.training).chain(quality.held_out.as_ref()))
    };
    report
        .violations
        .iter()
        .map(|violation| {
            let (observed, limit, minimum, unit) = match violation.as_str() {
                "target_weighted_rms_regressed" => (
                    Some(
                        quality.map_or(report.metrics.post_target_weighted_rms_db, |quality| {
                            quality.training.post_weighted_rms_median_db
                        }),
                    ),
                    Some({
                        let pre = quality
                            .map_or(report.metrics.pre_target_weighted_rms_db, |quality| {
                                quality.training.pre_weighted_rms_median_db
                            });
                        pre + runtime_epsilon(pre)
                    }),
                    false,
                    "dB",
                ),
                "worst_position_regressed" => (
                    finite_gate_extreme(
                        partitions()
                            .map(|part| part.worst_position_improvement_db)
                            .chain(
                                quality
                                    .into_iter()
                                    .flat_map(|quality| quality.final_seats.iter())
                                    .map(|seat| seat.improvement_lower_bound_db),
                            ),
                        false,
                    ),
                    policy.map(|policy| -policy.max_worst_position_regression_db),
                    true,
                    "dB",
                ),
                "post_p95_residual_limit_exceeded" => (
                    finite_gate_extreme(
                        partitions().map(|part| part.post_p95_abs_residual_db),
                        true,
                    ),
                    policy.map(|policy| policy.max_post_p95_abs_residual_db),
                    false,
                    "dB",
                ),
                "post_worst_residual_limit_exceeded" => (
                    finite_gate_extreme(
                        partitions().map(|part| part.post_worst_abs_residual_db),
                        true,
                    ),
                    policy.map(|policy| policy.max_post_worst_abs_residual_db),
                    false,
                    "dB",
                ),
                "max_boost_limit_exceeded" => (
                    quality.and_then(|quality| {
                        finite_gate_extreme(
                            std::iter::once(quality.max_boost_db)
                                .chain(quality.max_electrical_boost_db),
                            true,
                        )
                    }),
                    policy.map(|policy| policy.max_boost_db + BOOST_HEADROOM_TOLERANCE_DB),
                    false,
                    "dB",
                ),
                "headroom_limit_exceeded" => (
                    quality.and_then(|quality| quality.temporal.available_headroom_db),
                    policy.map(|policy| {
                        policy.min_available_headroom_db - BOOST_HEADROOM_TOLERANCE_DB
                    }),
                    true,
                    "dB",
                ),
                "latency_limit_exceeded" => (
                    quality.and_then(|quality| quality.temporal.latency_ms),
                    policy.map(|policy| policy.max_latency_ms),
                    false,
                    "ms",
                ),
                "pre_ringing_limit_exceeded" | "pre_ringing_evidence_missing" => (
                    quality.and_then(|quality| quality.temporal.pre_ringing_audible_db),
                    policy.map(|policy| policy.max_pre_ringing_audible_db),
                    false,
                    "dB",
                ),
                "induced_group_delay_limit_exceeded" => (
                    quality.and_then(|quality| quality.induced_group_delay_rms_ms),
                    policy.map(|policy| policy.max_induced_group_delay_rms_ms),
                    false,
                    "ms",
                ),
                "realization_error_limit_exceeded" => (
                    report
                        .realization_quality
                        .as_ref()
                        .and_then(|quality| quality.max_abs_error_db),
                    policy.map(|policy| policy.max_realization_error_db),
                    false,
                    "dB",
                ),
                _ => (None, None, false, "not_numeric"),
            };
            let observed = observed.filter(|value| value.is_finite());
            let limit = limit.filter(|value| value.is_finite());
            let margin = observed.zip(limit).map(|(observed, limit)| {
                if minimum {
                    limit - observed
                } else {
                    observed - limit
                }
            });
            roomeq_model::StageCheck {
                id: violation.clone(),
                kind: roomeq_model::StageCheckKind::Safety,
                passed: false,
                observed,
                limit,
                diagnostic: Some(serde_json::json!({
                    "scope": "recorded runtime acceptance failure; current report evidence",
                    "comparison": if minimum { "at_least" } else { "at_most" },
                    "unit": unit,
                    "signed_violation_margin": margin.filter(|value| value.is_finite()),
                    "numeric_evidence_available": observed.is_some() && limit.is_some(),
                    "residual_distribution_regression_required": matches!(violation.as_str(),
                        "post_p95_residual_limit_exceeded" | "post_worst_residual_limit_exceeded"),
                }).to_string()),
            }
        })
        .collect()
}
