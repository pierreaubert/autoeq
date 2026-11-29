//! Fitting-time preset-switch scoring against the frozen incumbent.
//!
//! Opt-in via `finalization.protected_preset_scoring`. Accepted candidates
//! (already protected and aligned by trial evaluation) are replayed at the
//! fitting seats and scored as complete preset switches from the incumbent
//! at fixed source level, then ordered by worst protected seat. This prices
//! output protection into ranking instead of discovering at final
//! validation that the winning raw proposal cannot survive it.

// Rust guideline compliant 2026-10-09

use super::*;

/// Bounded number of accepted candidates replayed through the switch scorer.
pub(super) const SHORTLIST_LIMIT: usize = 8;

/// Retain the best `SHORTLIST_LIMIT` accepted candidates by old score.
pub(super) fn push_shortlist(
    shortlist: &mut Vec<(f64, RoomOptimizationResult)>,
    score: f64,
    candidate: RoomOptimizationResult,
) {
    let position = shortlist
        .iter()
        .position(|(existing, _)| score < *existing)
        .unwrap_or(shortlist.len());
    if position < SHORTLIST_LIMIT {
        shortlist.insert(position, (score, candidate));
        shortlist.truncate(SHORTLIST_LIMIT);
    }
}

pub(super) struct ProtectedScoringRow {
    /// Index into the shortlist slice passed to [`score_shortlist`].
    pub shortlist_index: usize,
    pub old_score_db: f64,
    pub feasible: bool,
    pub violations: Vec<String>,
    pub ranking: Option<roomeq_quality::PresetSwitchRanking>,
}

pub(super) struct ProtectedScoringDecision {
    /// Shortlist index of the winning candidate, if any switch is feasible.
    pub winner: Option<usize>,
    pub rows: Vec<ProtectedScoringRow>,
}

/// Delivered fitting-seat curves for one realized graph, in inventory order.
fn delivered_training_curves(
    result: &RoomOptimizationResult,
    physical: &std::collections::BTreeMap<String, Vec<Curve>>,
    seats: &[(String, usize)],
    config: &RoomConfig,
    fs: f64,
    dir: &Path,
) -> Result<Vec<Curve>> {
    let mut delivered = Vec::with_capacity(seats.len());
    for (input, seat) in seats {
        let playback = seat_replay::replay_final_physical_seat(
            result, physical, input, *seat, config, fs, dir, "training",
        )?;
        delivered.push(playback.delivered);
    }
    Ok(delivered)
}

/// Score every shortlisted candidate as a switch from `incumbent`.
///
/// Replay or identity errors are returned so the caller can record the
/// scorer as unavailable and keep the configured-reference selection; a
/// candidate whose switch cannot be ranked is recorded infeasible instead
/// of aborting the whole comparison.
pub(super) fn score_shortlist(
    context: &TrialEvaluationContext<'_>,
    incumbent: &RoomOptimizationResult,
    shortlist: &[(f64, RoomOptimizationResult)],
) -> Result<ProtectedScoringDecision> {
    let seats = crate::evidence_intake::training_logical_seats(context.captures);
    if seats.is_empty() {
        return Err(failed(
            "protected preset scoring has no fitting seats to replay",
        ));
    }
    let physical = seat_replay::training_physical_captures(context.captures, incumbent)?;
    let incumbent_curves = delivered_training_curves(
        incumbent,
        &physical,
        &seats,
        context.config,
        context.fs,
        context.dir,
    )?;
    let policy = &context.config.optimizer.finalization;
    let evaluation = roomeq_quality::QualityEvaluationConfig {
        min_freq_hz: context.config.optimizer.min_freq,
        max_freq_hz: context.config.optimizer.max_freq,
        schroeder_hz: roomeq_model::auto_tune::resolved_schroeder_hz(&context.config.optimizer),
        normalize_level: true,
    };
    let switch_policy = roomeq_quality::QualityGatePolicy {
        max_unexplained_output_loss_db: policy.max_useful_output_loss_db,
        ..Default::default()
    };
    let mut rows = Vec::with_capacity(shortlist.len());
    for (index, (old_score, candidate)) in shortlist.iter().enumerate() {
        let scored = delivered_training_curves(
            candidate,
            &physical,
            &seats,
            context.config,
            context.fs,
            context.dir,
        )
        .and_then(|delivered| {
            roomeq_quality::evaluate_training_preset_switch(
                &incumbent_curves,
                &delivered,
                evaluation,
                switch_policy,
                policy.min_primary_improvement_db,
            )
            .map_err(failed)
        });
        let row = match scored {
            Ok((scorecard, gate)) => {
                let ranking = roomeq_quality::preset_switch_ranking(&scorecard).ok();
                ProtectedScoringRow {
                    shortlist_index: index,
                    old_score_db: *old_score,
                    feasible: gate.passed && ranking.is_some(),
                    violations: gate.violations,
                    ranking,
                }
            }
            Err(error) => ProtectedScoringRow {
                shortlist_index: index,
                old_score_db: *old_score,
                feasible: false,
                violations: vec![format!("protected_preset_scoring_failed: {error}")],
                ranking: None,
            },
        };
        rows.push(row);
    }
    Ok(ProtectedScoringDecision {
        winner: decide_winner(&rows),
        rows,
    })
}

/// Feasible rows with a ranking compete on the worst-seat key; the first in
/// sorted order wins. Separates the pure decision from replay for testing.
fn decide_winner(rows: &[ProtectedScoringRow]) -> Option<usize> {
    let rankings: Vec<_> = rows.iter().map(|row| row.ranking.clone()).collect();
    let ranked: Vec<_> = rankings.iter().map(Option::as_ref).collect();
    let mut order: Vec<usize> = (0..rows.len())
        .filter(|&i| rows[i].feasible && ranked[i].is_some())
        .collect();
    order.sort_by(|&a, &b| {
        roomeq_quality::compare_preset_switch_rankings(
            ranked[a].expect("filtered to ranked rows"),
            ranked[b].expect("filtered to ranked rows"),
        )
    });
    order.first().map(|&i| rows[i].shortlist_index)
}

/// Freeze the structural incumbent, score the shortlist against it, and
/// replace `best` with the switch winner. When no switch is feasible the
/// incumbent wins: `best` is cleared so selection publishes the baseline.
/// Replay failures keep the configured-reference winner and are recorded as
/// a failed check instead of silently changing the delivered preset.
pub(super) fn apply(
    context: &TrialEvaluationContext<'_>,
    incumbent_source: &RoomOptimizationResult,
    best: &mut Option<(f64, RoomOptimizationResult)>,
    mut shortlist: Vec<(f64, RoomOptimizationResult)>,
    trials: &mut Vec<StageCheck>,
) {
    let unavailable = |trials: &mut Vec<StageCheck>, error: &dyn std::fmt::Display| {
        trials.push(StageCheck {
            id: "protected_preset_scoring".into(),
            kind: StageCheckKind::Quality,
            passed: false,
            observed: None,
            limit: None,
            diagnostic: Some(format!(
                "protected preset scoring unavailable; kept configured-reference selection: {error}"
            )),
        });
    };
    let mut incumbent = incumbent_source.clone();
    if let Err(error) = publish_baseline(
        &mut incumbent,
        context.captures,
        context.held_out,
        context.config,
        context.fs,
        context.dir,
        context.store,
        "protected_preset_scoring_incumbent",
        Vec::new(),
    ) {
        unavailable(trials, &error);
        return;
    }
    let incumbent_hash = match diagnostic_graph_hashes(&incumbent) {
        Ok(hashes) => hashes.playback_projection_sha256,
        Err(error) => {
            unavailable(trials, &error);
            return;
        }
    };
    let decision = match score_shortlist(context, &incumbent, &shortlist) {
        Ok(decision) => decision,
        Err(error) => {
            unavailable(trials, &error);
            return;
        }
    };
    for row in &decision.rows {
        trials.push(StageCheck {
            id: format!("protected_preset_scoring_candidate_{}", row.shortlist_index),
            kind: StageCheckKind::Quality,
            passed: row.feasible,
            observed: row.ranking.as_ref().map(|r| r.worst_seat_regression_db),
            limit: Some(0.0),
            diagnostic: Some(
                serde_json::json!({
                    "old_score_db": row.old_score_db,
                    "feasible": row.feasible,
                    "violations": row.violations,
                    "ranking": row.ranking,
                    "incumbent_playback_sha256": incumbent_hash,
                    "selected": decision.winner == Some(row.shortlist_index),
                })
                .to_string(),
            ),
        });
    }
    match decision.winner {
        Some(index) => {
            let (score, candidate) = shortlist.swap_remove(index);
            log::info!(
                "Protected preset scoring: candidate {index} wins the fixed-level switch from the incumbent"
            );
            *best = Some((score, candidate));
        }
        None => {
            log::info!(
                "Protected preset scoring: no candidate beats the incumbent at fixed level; delivering the baseline"
            );
            *best = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(index: usize, feasible: bool, regression: Option<f64>) -> ProtectedScoringRow {
        ProtectedScoringRow {
            shortlist_index: index,
            old_score_db: 0.0,
            feasible,
            violations: Vec::new(),
            ranking: regression.map(|regression| roomeq_quality::PresetSwitchRanking {
                worst_seat_curve_index: 0,
                worst_seat_logical_input: None,
                worst_seat_regression_db: regression,
                worst_seat_improvement_db: -regression,
                median_improvement_db: 0.0,
                post_rms_median_db: 1.0,
            }),
        }
    }

    #[test]
    fn winner_is_the_feasible_candidate_with_the_best_worst_seat() {
        let rows = [
            row(0, true, Some(0.5)),
            row(1, false, Some(-3.0)),
            row(2, true, Some(-1.0)),
            row(3, true, None),
        ];
        assert_eq!(decide_winner(&rows), Some(2));
        assert_eq!(decide_winner(&[row(0, false, Some(-3.0))]), None);
        assert_eq!(decide_winner(&[]), None);
    }
}
