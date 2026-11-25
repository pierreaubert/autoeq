//! Per-search-unit observation records and would-stop counterfactual replay.
//!
//! Observation mode only: checkpoints are recorded at completed adaptive
//! passes and never influence live stopping. The replay applies a frozen
//! stop rule to a complete trajectory and reports what would have shipped
//! then versus what the full budget delivered, so a rule that loses a late
//! winner stays in observation mode.

// Rust guideline compliant 2026-10-09

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Declared fingerprint precision: parameters are quantized to this step
/// before hashing, so responses that differ below it count as repeated.
pub const FINGERPRINT_QUANTUM: f64 = 1e-6;

/// Fingerprint of one candidate parameter vector at the declared precision.
///
/// The parameter vector deterministically defines the candidate's transfer
/// on any fixed fitting grid, so distinct fingerprints and distinct
/// protected responses coincide at this precision.
pub fn candidate_fingerprint(parameters: &[f64]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((parameters.len() as u64).to_le_bytes());
    for value in parameters {
        let quantized = (value / FINGERPRINT_QUANTUM).round() as i64;
        hasher.update(quantized.to_le_bytes());
    }
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The constraint closest to binding at a checkpoint, with its distance.
/// `distance = observed - limit` for improvement-style limits (negative
/// means already short of the limit) and `limit - observed` headroom for
/// budget-style limits; `name` says which.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BindingConstraint {
    pub name: String,
    pub observed: f64,
    pub limit: f64,
    pub distance: f64,
}

/// Observation record for one completed search unit (one adaptive pass).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SearchCheckpoint {
    /// Adaptive pass index (filter count attempted), starting at 1.
    pub unit_index: usize,
    /// Search-charged objective evaluations spent through this unit.
    /// Checkpoint scoring itself performs no extra evaluations.
    pub cumulative_evaluations: usize,
    /// Evaluations charged to this unit alone.
    pub unit_evaluations: usize,
    /// Wall time from search start to the end of this unit, milliseconds.
    pub elapsed_ms: u64,
    /// Loss of this unit's candidate before selection.
    pub loss: f64,
    /// Improvement of this unit's candidate over the previous best.
    /// `None` on the first unit, which has no predecessor to improve on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub improvement: Option<f64>,
    /// Loss of the best feasible candidate retained after this unit.
    pub best_loss: f64,
    /// Fingerprint of the retained best candidate's parameters.
    pub best_fingerprint: String,
    /// Distinct candidate fingerprints seen through this unit.
    pub distinct_candidates: usize,
    pub binding_constraint: BindingConstraint,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_floor: Option<f64>,
}

/// Frozen would-stop rule replayed over complete trajectories.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WouldStopPolicy {
    /// Initial exploration allowance: never stop before this many units.
    pub min_units: usize,
    /// Consecutive stalled units required before the rule fires.
    pub patience: usize,
    /// A unit stalls when its improvement is below this value.
    pub min_improvement: f64,
}

impl WouldStopPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if self.min_units == 0 || self.patience == 0 {
            return Err("would-stop policy requires min_units and patience >= 1".into());
        }
        if !self.min_improvement.is_finite() || self.min_improvement < 0.0 {
            return Err("would-stop min_improvement must be finite and nonnegative".into());
        }
        Ok(())
    }
}

/// Counterfactual outcome of replaying a stop rule over one full trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WouldStopReport {
    /// Unit index at which the rule would have stopped, if ever.
    pub would_stop_unit: Option<usize>,
    /// Best loss available at the would-stop unit (full-budget loss if never).
    pub shipped_then_loss: f64,
    /// Best loss the full trajectory actually reached.
    pub full_budget_loss: f64,
    /// `shipped_then_loss - full_budget_loss`; positive means stopping early
    /// would have shipped a worse candidate than the full budget found.
    pub degradation: f64,
    /// True when the full budget found a strictly better candidate after the
    /// would-stop unit. Any true value keeps the rule in observation mode.
    pub missed_late_winner: bool,
    pub evaluations_saved: usize,
    pub elapsed_saved_ms: u64,
}

/// Replay `policy` over a complete checkpoint trajectory without truncating it.
pub fn replay_would_stop(
    checkpoints: &[SearchCheckpoint],
    policy: WouldStopPolicy,
) -> Result<WouldStopReport, String> {
    policy.validate()?;
    let Some(last) = checkpoints.last() else {
        return Err("would-stop replay needs at least one checkpoint".into());
    };
    let full_budget_loss = last.best_loss;
    let mut stalled = 0usize;
    let mut stop: Option<&SearchCheckpoint> = None;
    for checkpoint in checkpoints {
        if checkpoint
            .improvement
            .is_some_and(|v| v < policy.min_improvement)
        {
            stalled += 1;
        } else {
            stalled = 0;
        }
        if checkpoint.unit_index >= policy.min_units && stalled >= policy.patience {
            stop = Some(checkpoint);
            break;
        }
    }
    let Some(stop) = stop else {
        return Ok(WouldStopReport {
            would_stop_unit: None,
            shipped_then_loss: full_budget_loss,
            full_budget_loss,
            degradation: 0.0,
            missed_late_winner: false,
            evaluations_saved: 0,
            elapsed_saved_ms: 0,
        });
    };
    Ok(WouldStopReport {
        would_stop_unit: Some(stop.unit_index),
        shipped_then_loss: stop.best_loss,
        full_budget_loss,
        degradation: stop.best_loss - full_budget_loss,
        missed_late_winner: full_budget_loss < stop.best_loss - 1e-12,
        evaluations_saved: last
            .cumulative_evaluations
            .saturating_sub(stop.cumulative_evaluations),
        elapsed_saved_ms: last.elapsed_ms.saturating_sub(stop.elapsed_ms),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint(unit: usize, improvement: f64, best_loss: f64) -> SearchCheckpoint {
        SearchCheckpoint {
            unit_index: unit,
            cumulative_evaluations: unit * 100,
            unit_evaluations: 100,
            elapsed_ms: unit as u64 * 1000,
            loss: best_loss,
            improvement: Some(improvement),
            best_loss,
            best_fingerprint: candidate_fingerprint(&[best_loss]),
            distinct_candidates: unit,
            binding_constraint: BindingConstraint {
                name: "min_filter_improvement".into(),
                observed: improvement,
                limit: 0.01,
                distance: improvement - 0.01,
            },
            noise_floor: None,
        }
    }

    fn policy() -> WouldStopPolicy {
        WouldStopPolicy {
            min_units: 2,
            patience: 2,
            min_improvement: 0.01,
        }
    }

    #[test]
    fn fingerprint_quantizes_below_the_declared_precision() {
        let base = candidate_fingerprint(&[0.5, -2.25]);
        assert_eq!(base, candidate_fingerprint(&[0.5 + 1e-9, -2.25 - 1e-9]));
        assert_ne!(base, candidate_fingerprint(&[0.5 + 1e-4, -2.25]));
        assert_ne!(base, candidate_fingerprint(&[0.5]));
    }

    #[test]
    fn early_win_then_plateau_stops_without_loss() {
        let trajectory = [
            checkpoint(1, 5.0, 5.0),
            checkpoint(2, 2.0, 3.0),
            checkpoint(3, 0.001, 3.0),
            checkpoint(4, 0.0, 3.0),
            checkpoint(5, 0.0, 3.0),
        ];
        let report = replay_would_stop(&trajectory, policy()).unwrap();
        assert_eq!(report.would_stop_unit, Some(4));
        assert!(!report.missed_late_winner);
        assert_eq!(report.degradation, 0.0);
        assert_eq!(report.evaluations_saved, 100);
        assert_eq!(report.elapsed_saved_ms, 1000);
    }

    #[test]
    fn late_winner_after_a_plateau_is_reported_as_missed() {
        let trajectory = [
            checkpoint(1, 5.0, 5.0),
            checkpoint(2, 0.0, 5.0),
            checkpoint(3, 0.0, 5.0),
            checkpoint(4, 3.0, 2.0),
        ];
        let report = replay_would_stop(&trajectory, policy()).unwrap();
        assert_eq!(report.would_stop_unit, Some(3));
        assert!(report.missed_late_winner);
        assert_eq!(report.degradation, 3.0);
    }

    #[test]
    fn recovery_resets_the_stall_count_and_exploration_allowance_holds() {
        let trajectory = [
            checkpoint(1, 0.0, 5.0),
            checkpoint(2, 0.0, 5.0),
            checkpoint(3, 1.0, 4.0),
            checkpoint(4, 0.0, 4.0),
            checkpoint(5, 1.0, 3.0),
        ];
        // Patience 2 would fire at unit 2 without the allowance resetting on
        // recovery; with min_units=3 the early stall pair cannot fire at all.
        let strict = WouldStopPolicy {
            min_units: 3,
            ..policy()
        };
        let report = replay_would_stop(&trajectory, strict).unwrap();
        assert_eq!(report.would_stop_unit, None);
        assert!(!report.missed_late_winner);
    }

    #[test]
    fn serialized_trajectory_replays_identically() {
        // QA consumes checkpoints as JSON; the replay verdict must not
        // depend on holding the live structs.
        let trajectory = [
            checkpoint(1, 5.0, 5.0),
            checkpoint(2, 0.0, 5.0),
            checkpoint(3, 0.0, 5.0),
            checkpoint(4, 3.0, 2.0),
        ];
        let json = serde_json::to_string(&trajectory).unwrap();
        let restored: Vec<SearchCheckpoint> = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, trajectory);
        assert_eq!(
            replay_would_stop(&restored, policy()).unwrap(),
            replay_would_stop(&trajectory, policy()).unwrap()
        );
    }

    #[test]
    fn invalid_policies_and_empty_trajectories_are_refused() {
        assert!(replay_would_stop(&[], policy()).is_err());
        let bad = WouldStopPolicy {
            patience: 0,
            ..policy()
        };
        assert!(replay_would_stop(&[checkpoint(1, 1.0, 1.0)], bad).is_err());
    }
}
