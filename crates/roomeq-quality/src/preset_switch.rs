//! Quality of a complete preset replacement on the fitting captures.

// Rust guideline compliant 2026-10-09

use crate::{
    AcousticQualityScorecard, QualityEvaluationConfig, QualityGatePolicy, QualityGateReport,
    evaluate_acoustic_quality, evaluate_quality_gate,
};
use autoeq_core::Curve;

/// Score two delivered responses at the same source level on corresponding training sweeps.
/// With level normalization enabled, both responses use the reference preset's level.
/// A negative improvement floor permits a declared RMS trade for another benefit.
pub fn evaluate_training_preset_switch(
    current: &[Curve],
    candidate: &[Curve],
    config: QualityEvaluationConfig,
    policy: QualityGatePolicy,
    min_improvement_db: f64,
) -> Result<(AcousticQualityScorecard, QualityGateReport), String> {
    if !min_improvement_db.is_finite() {
        return Err("training preset improvement floor must be finite".into());
    }
    if !policy.max_p95_regression_db.is_finite()
        || policy.max_p95_regression_db < 0.0
        || !policy.max_upper_band_regression_db.is_finite()
        || policy.max_upper_band_regression_db < 0.0
        || !policy.max_boost_db.is_finite()
    {
        return Err("invalid training preset regression or boost limit".into());
    }
    let scorecard = evaluate_acoustic_quality(
        current,
        candidate,
        &[],
        &[],
        None,
        config,
        Default::default(),
    )?;
    let mut gate = evaluate_quality_gate(&scorecard, policy, true);
    let training = &scorecard.training;
    if training.improvement_median_db < min_improvement_db {
        gate.violations
            .push("training_preset_improvement_below_threshold".into());
    }
    if training.post_p95_abs_residual_db
        > training.pre_p95_abs_residual_db + policy.max_p95_regression_db
    {
        gate.violations
            .push("training_preset_p95_residual_regressed".into());
    }
    gate.passed = gate.violations.is_empty();
    Ok((scorecard, gate))
}

/// Ranking record for one preset switch on the fitting seats.
///
/// The worst protected seat is the ranking key, not the median: a switch that
/// buys a lower median by regressing one seat must not outrank a switch that
/// keeps every seat at least as good. `worst_seat_regression_db` is
/// `-min(per-seat improvement)`, so it is negative when every seat improves.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
pub struct PresetSwitchRanking {
    /// Curve index of the worst seat in the evaluated training set.
    pub worst_seat_curve_index: usize,
    /// Logical input of the worst seat when the replay supplied it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_seat_logical_input: Option<String>,
    pub worst_seat_regression_db: f64,
    pub worst_seat_improvement_db: f64,
    pub median_improvement_db: f64,
    pub post_rms_median_db: f64,
}

/// Derive the worst-seat ranking record from a training preset-switch scorecard.
///
/// Every training seat must carry a frozen-grid improvement; a seat whose
/// post response does not cover the baseline grid cannot be ranked and is an
/// error rather than being silently dropped from the protected set.
pub fn preset_switch_ranking(
    scorecard: &AcousticQualityScorecard,
) -> Result<PresetSwitchRanking, String> {
    let training = &scorecard.training;
    let mut worst: Option<(usize, f64)> = None;
    for seat in &training.frozen_grid_residual {
        let improvement = seat.improvement_db.ok_or_else(|| {
            format!(
                "training seat {} has no frozen-grid improvement to rank",
                seat.curve_index
            )
        })?;
        if !improvement.is_finite() {
            return Err(format!(
                "training seat {} improvement is not finite",
                seat.curve_index
            ));
        }
        if worst.is_none_or(|(_, current)| improvement < current) {
            worst = Some((seat.curve_index, improvement));
        }
    }
    let (worst_index, worst_improvement) =
        worst.ok_or_else(|| "no training seats to rank".to_string())?;
    let worst_input = training
        .frozen_grid_residual
        .iter()
        .find(|seat| seat.curve_index == worst_index)
        .and_then(|seat| seat.logical_input.clone());
    Ok(PresetSwitchRanking {
        worst_seat_curve_index: worst_index,
        worst_seat_logical_input: worst_input,
        worst_seat_regression_db: -worst_improvement,
        worst_seat_improvement_db: worst_improvement,
        median_improvement_db: training.improvement_median_db,
        post_rms_median_db: training.post_weighted_rms_median_db,
    })
}

/// Order two switch rankings: smaller worst-seat regression first, then
/// smaller median post RMS. Both keys are `f64`; non-finite values cannot
/// reach here from [`preset_switch_ranking`] and panic in debug terms via
/// `total_cmp` ordering (NaN sorts last, never first).
pub fn compare_preset_switch_rankings(
    left: &PresetSwitchRanking,
    right: &PresetSwitchRanking,
) -> std::cmp::Ordering {
    left.worst_seat_regression_db
        .total_cmp(&right.worst_seat_regression_db)
        .then_with(|| left.post_rms_median_db.total_cmp(&right.post_rms_median_db))
}

/// Indices of `rankings` in delivery order: feasible candidates first, each
/// group ordered by [`compare_preset_switch_rankings`]. Ties keep input order.
pub fn sorted_switch_order(rankings: &[PresetSwitchRanking], feasible: &[bool]) -> Vec<usize> {
    assert_eq!(
        rankings.len(),
        feasible.len(),
        "feasibility flags must cover every ranking"
    );
    let mut order: Vec<usize> = (0..rankings.len()).collect();
    order.sort_by(|&a, &b| {
        feasible[b]
            .cmp(&feasible[a])
            .then_with(|| compare_preset_switch_rankings(&rankings[a], &rankings[b]))
    });
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    fn frequencies() -> Vec<f64> {
        (0..=40)
            .map(|i| 20.0 * (1000.0f64).powf(f64::from(i) / 40.0))
            .collect()
    }

    fn ripple(freq: &[f64], amplitude_db: f64, phase: f64) -> Curve {
        Curve {
            freq: Array1::from(freq.to_vec()),
            spl: Array1::from(
                freq.iter()
                    .map(|f| 80.0 + amplitude_db * (f.ln() * 3.0 + phase).sin())
                    .collect::<Vec<_>>(),
            ),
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

    fn switched(candidate: &[Curve]) -> (AcousticQualityScorecard, QualityGateReport) {
        let freq = frequencies();
        let current = [ripple(&freq, 6.0, 0.0), ripple(&freq, 6.0, 1.0)];
        evaluate_training_preset_switch(
            &current,
            candidate,
            config(),
            QualityGatePolicy::default(),
            0.1,
        )
        .expect("switch evaluation")
    }

    #[test]
    fn identity_switch_is_zero_change_and_not_an_improvement() {
        let freq = frequencies();
        let current = [ripple(&freq, 6.0, 0.0), ripple(&freq, 6.0, 1.0)];
        let (scorecard, gate) = switched(&current);
        let ranking = preset_switch_ranking(&scorecard).expect("identity ranking");
        assert!(
            ranking.worst_seat_improvement_db.abs() < 1e-9,
            "{ranking:?}"
        );
        assert!(ranking.median_improvement_db.abs() < 1e-9, "{ranking:?}");
        assert!(
            !gate.passed,
            "identity must not clear a positive improvement floor"
        );
        assert_eq!(
            gate.violations,
            ["training_preset_improvement_below_threshold"]
        );
    }

    #[test]
    fn known_useful_switch_passes_and_ranks_by_worst_seat() {
        let freq = frequencies();
        let useful = [ripple(&freq, 1.0, 0.0), ripple(&freq, 1.5, 1.0)];
        let (scorecard, gate) = switched(&useful);
        assert!(gate.passed, "{gate:?}");
        let useful_ranking = preset_switch_ranking(&scorecard).expect("useful ranking");
        assert!(
            useful_ranking.worst_seat_improvement_db > 0.0,
            "{useful_ranking:?}"
        );

        // Better at seat 0, worse than the incumbent at seat 1: the median can
        // still look attractive, but the worst-seat key must rank it last.
        let mixed = [ripple(&freq, 0.5, 0.0), ripple(&freq, 9.0, 1.0)];
        let (mixed_scorecard, _) = switched(&mixed);
        let mixed_ranking = preset_switch_ranking(&mixed_scorecard).expect("mixed ranking");
        assert_eq!(mixed_ranking.worst_seat_curve_index, 1, "{mixed_ranking:?}");
        assert!(
            mixed_ranking.worst_seat_regression_db > 0.0,
            "{mixed_ranking:?}"
        );
        assert_eq!(
            compare_preset_switch_rankings(&useful_ranking, &mixed_ranking),
            std::cmp::Ordering::Less
        );
        assert_eq!(
            sorted_switch_order(&[mixed_ranking, useful_ranking], &[true, true]),
            [1, 0]
        );
    }

    #[test]
    fn infeasible_candidates_sort_after_feasible_ones() {
        let ranking = |regression: f64| PresetSwitchRanking {
            worst_seat_curve_index: 0,
            worst_seat_logical_input: None,
            worst_seat_regression_db: regression,
            worst_seat_improvement_db: -regression,
            median_improvement_db: 0.0,
            post_rms_median_db: 1.0,
        };
        let order = sorted_switch_order(
            &[ranking(-5.0), ranking(3.0), ranking(-1.0)],
            &[false, true, true],
        );
        assert_eq!(order, [2, 1, 0]);
    }
}
