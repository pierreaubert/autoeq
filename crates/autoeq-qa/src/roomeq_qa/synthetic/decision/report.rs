
use super::super::types::TestResult;
use super::helpers::check_realization;
use crate::roomeq_qa::registry::{DecisionCaseKind, DecisionCaseSpec, QaGatePurpose};

pub(super) fn report_continuous_case(
    spec: &DecisionCaseSpec,
    name: String,
    objective: &str,
    outer_points: usize,
    elapsed_ms: u64,
    result: &roomeq_engine::multiseat::MultiSeatOptimizationResult,
) -> TestResult {
    // Configuration limits are not consumed evaluation counts. Worst-case
    // search samples dynamic positions, not the static quadrature collection.
    let inner_maxiter = if spec.kind == DecisionCaseKind::ContinuousWorstCase {
        spec.inner_maxiter
    } else {
        0
    };
    let counts = format!(
        "configured_quadrature_points={outer_points} static_quadrature_used={} configured_inner_maxiter={inner_maxiter} inner_position_evaluation_count=unavailable elapsed_ms={elapsed_ms}",
        spec.kind != DecisionCaseKind::ContinuousWorstCase,
    );
    // Do not erase completed acoustic objective evidence on a report failure.
    let failure = |reason: String| TestResult {
        name: name.clone(),
        passed: false,
        pre_score: result.objective_before,
        post_score: result.objective_after,
        epa_preference: None,
        reason,
    };
    if spec.kind == DecisionCaseKind::ContinuousWorstCase && elapsed_ms > spec.timeout_ms {
        return failure(format!(
            "worst-case search exceeded timeout: {elapsed_ms}ms > {}ms; {counts}",
            spec.timeout_ms,
        ));
    }
    if result.objective_name != "continuous_area" {
        return failure(format!(
            "unexpected objective '{}'; {counts}",
            result.objective_name
        ));
    }
    report_multiseat_candidate(spec, name, objective, result, &counts)
}

pub(super) fn report_multiseat_candidate(
    spec: &DecisionCaseSpec,
    name: String,
    objective: &str,
    result: &roomeq_engine::multiseat::MultiSeatOptimizationResult,
    counts: &str,
) -> TestResult {
    let failure = |reason: String| TestResult {
        name: name.clone(),
        passed: false,
        pre_score: result.objective_before,
        post_score: result.objective_after,
        epa_preference: None,
        reason,
    };
    let improvement_pct = if result.objective_before > 0.0 {
        100.0 * (result.objective_before - result.objective_after) / result.objective_before
    } else {
        0.0
    };
    let quality_bar = improvement_pct >= spec.expect.improvement_min_pct
        && result.objective_after <= spec.expect.max_post_score;
    let realization = check_realization(objective, result, spec.subs).and_then(|summary| {
        // This candidate contains one gain per physical output followed by
        // delay/polarity/valid all-pass controls, all of unit ideal magnitude.
        // This is not a substitute for replaying a later PEQ/FIR/routed chain.
        let maximum_gain_db = result
            .gains
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        if maximum_gain_db > spec.expect.max_boost_db {
            Err(format!(
                "output gain {maximum_gain_db} dB exceeds registered maximum {} dB",
                spec.expect.max_boost_db,
            ))
        } else {
            Ok(format!(
                "{summary}; maximum_output_gain_db={maximum_gain_db}"
            ))
        }
    });
    match (quality_bar, realization) {
        (true, Ok(summary)) => TestResult {
            name,
            passed: true,
            pre_score: result.objective_before,
            post_score: result.objective_after,
            epa_preference: None,
            reason: format!("OK: {objective} {summary}; {counts}"),
        },
        (false, Ok(_))
            if spec.expect.gate_purpose == QaGatePurpose::Safety
                && spec.expect.allow_safe_revert
                && result.objective_after <= result.objective_before + 0.05 =>
        {
            TestResult {
                name,
                passed: true,
                pre_score: result.objective_before,
                post_score: result.objective_after,
                epa_preference: None,
                reason: format!(
                    "OK: safety-only {objective} is non-regressing; quality thresholds unmet; no rollback inferred; {counts}"
                ),
            }
        }
        (_, Err(reason)) => failure(format!("{reason}; {counts}")),
        (false, Ok(_)) => failure(format!(
            "{objective} missed quality thresholds: {:.6} -> {:.6}, improvement_pct={improvement_pct:.6} required_min_pct={}, required_max_post_score={}; {counts}",
            result.objective_before,
            result.objective_after,
            spec.expect.improvement_min_pct,
            spec.expect.max_post_score,
        )),
    }
}

pub(super) fn report_modal_phase_result(
    spec: &DecisionCaseSpec,
    name: String,
    result: &roomeq_engine::multiseat::MultiSeatOptimizationResult,
) -> TestResult {
    if result.objective_name != "modal_basis" {
        return TestResult {
            name,
            passed: false,
            pre_score: result.objective_before,
            post_score: result.objective_after,
            epa_preference: None,
            reason: format!("unexpected objective '{}'", result.objective_name),
        };
    }
    report_multiseat_candidate(
        spec,
        name,
        "modal_basis",
        result,
        "fixture=synthetic_modal_phase",
    )
}
