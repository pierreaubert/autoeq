//! Multi-objective optimization for Pareto-optimal filter sets.
//!
//! Research:
//! "Multi-Objective Genetic Algorithms for Loudspeaker Equalization"
//! "Pareto-Optimal Solutions for Loudspeaker System Design"

use crate::OptimParams;
use crate::optim::ObjectiveData;
use autoeq_objective::optim::{PhysicalResidual, compute_detailed_fitness};

/// Pareto-optimal filter solution
#[derive(Debug, Clone)]
pub struct ParetoFilter {
    /// Optimized parameters
    pub params: Vec<f64>,
    /// Flatness loss value
    pub flatness_loss: f64,
    /// Score loss value (if computed)
    pub score_loss: Option<f64>,
    /// Number of filters used
    pub num_filters: usize,
    /// Convergence status
    pub converged: bool,
    /// Physical residual re-scored on the named objective after the run,
    /// in dB against the recorded target. The scalar losses keep their
    /// own loss-type units; this is the comparable physical quantity.
    /// `None` for objectives without a single deviation curve or when
    /// the entry was constructed without re-scoring.
    pub physical: Option<PhysicalResidual>,
}

/// Run optimization for different filter counts and collect Pareto front
pub fn pareto_optimization(
    objective_data: &ObjectiveData,
    params: &OptimParams,
    filter_counts: Vec<usize>,
) -> Vec<ParetoFilter> {
    let mut pareto_front = Vec::new();

    for &n_filters in &filter_counts {
        // Clone params with different filter count
        let mut params_with_filters = params.clone();
        params_with_filters.num_filters = n_filters;

        // Run optimization
        // We need to initialize x (params), lower_bounds, upper_bounds
        let (lower_bounds, upper_bounds) = crate::optim::setup::setup_bounds(&params_with_filters);
        // Initialize x with random/initial values or let optimizer handle it
        // The optimizer expects x to be initialized.
        // We can use setup_initial_guess from workflow
        // O1: project the seed onto the configured per-filter gain
        // envelopes. Deterministic and bit-identical without envelopes.
        let mut x = crate::optim::constraint_envelope::project_gains_onto_envelopes(
            &crate::optim::setup::initial_guess(&params_with_filters, &lower_bounds, &upper_bounds),
            params_with_filters.peq_model,
            objective_data.loss_type,
            objective_data.max_boost_envelope.as_deref(),
            objective_data.min_cut_envelope.as_deref(),
        )
        .0;

        let result = crate::optim::optimize_filters(
            &mut x, // Will be filled by optimizer
            &lower_bounds,
            &upper_bounds,
            objective_data.clone(),
            &params_with_filters,
        );

        let (loss, converged) = match result {
            Ok((_, loss)) => (loss, true),
            Err((_, loss)) => (loss, false),
        };
        // Re-score the shortlisted parameters on the named physical
        // objective before any frontier is shown: one detailed
        // evaluation per filter count, charged like any gated call.
        let physical = compute_detailed_fitness(&x, objective_data).physical;
        pareto_front.push(ParetoFilter {
            params: x,
            flatness_loss: loss,
            score_loss: None,
            num_filters: n_filters,
            converged,
            physical,
        });
    }

    pareto_front
}

/// Whether a front entry is usable for dominance ranking.
///
/// Only finite-loss entries participate: a failed optimisation may still
/// leave a finite best-effort loss (kept, with `converged == false`), but a
/// non-finite loss (`NaN`/`±inf`) carries no ordering information — every
/// `NaN` comparison is false, so such an entry would otherwise survive
/// alongside a valid converged candidate.
fn is_rankable(filter: &ParetoFilter) -> bool {
    filter.flatness_loss.is_finite()
}

/// Extract non-dominated solutions from Pareto front
///
/// Entries with non-finite loss are filtered out before ranking (see
/// [`is_rankable`]). Finite best-effort entries from failed runs are kept and
/// ranked on equal footing with converged ones, except for exact ties in
/// both objectives, where a converged entry dominates a non-converged one so
/// callers can distinguish convergence from best-effort.
pub fn extract_non_dominated(filters: &[ParetoFilter]) -> Vec<&ParetoFilter> {
    let mut non_dominated = Vec::new();

    for candidate in filters {
        if !is_rankable(candidate) {
            continue;
        }
        let mut is_dominated = false;
        for other in filters {
            if std::ptr::eq(other, candidate) {
                continue;
            }
            if !is_rankable(other) {
                continue;
            }
            // other dominates candidate if:
            // - other has less or equal loss in all objectives
            // - and strictly less in at least one
            let other_flat_le = other.flatness_loss <= candidate.flatness_loss;
            let other_flat_lt = other.flatness_loss < candidate.flatness_loss;
            let other_filters_le = other.num_filters <= candidate.num_filters;
            let other_filters_lt = other.num_filters < candidate.num_filters;

            // Physical RMS participates only when both entries were
            // re-scored against the same target identity: residuals
            // against different targets are not comparable quantities.
            let (other_phys_le, other_phys_lt) = match (&other.physical, &candidate.physical) {
                (Some(a), Some(b))
                    if a.target_samples_sha256 == b.target_samples_sha256
                        && a.weighting == b.weighting
                        && a.band_hz == b.band_hz =>
                {
                    (
                        a.target_weighted_rms_db <= b.target_weighted_rms_db,
                        a.target_weighted_rms_db < b.target_weighted_rms_db,
                    )
                }
                _ => (true, false),
            };

            // Exact tie on both objectives: prefer the converged entry so a
            // finite best-effort result never masks a genuine convergence.
            let convergence_wins = other.converged
                && !candidate.converged
                && other_flat_le
                && other_filters_le
                && !other_flat_lt
                && !other_filters_lt;

            if (other_flat_le
                && other_filters_le
                && other_phys_le
                && (other_flat_lt || other_filters_lt || other_phys_lt))
                || convergence_wins
            {
                is_dominated = true;
                break;
            }
        }

        if !is_dominated {
            non_dominated.push(candidate);
        }
    }

    non_dominated
}

/// Print Pareto front for user selection
pub fn print_pareto_front(filters: &[ParetoFilter]) {
    log::info!("\nPareto-Optimal Filter Configurations:");
    log::info!("=====================================");
    log::info!("# | Filters | Flatness Loss | Physical RMS (dB) | Converged");
    log::info!("--+---------+---------------+-------------------+-----------");

    for (i, f) in filters.iter().enumerate() {
        let physical = f.physical.as_ref().map_or_else(
            || "-".to_string(),
            |p| format!("{:.3}", p.target_weighted_rms_db),
        );
        log::info!(
            "{} | {:3}     | {:12.6}   | {:17} | {}",
            i + 1,
            f.num_filters,
            f.flatness_loss,
            physical,
            if f.converged { "Yes" } else { "No" }
        );
    }

    log::info!("\nRecommendation: Choose the configuration with the fewest");
    log::info!("filters that meets your loss tolerance threshold.");
}

#[cfg(test)]
mod pareto_front_tests {
    use super::{ParetoFilter, PhysicalResidual, extract_non_dominated};

    fn entry(loss: f64, num_filters: usize, converged: bool) -> ParetoFilter {
        entry_with_rms(loss, num_filters, converged, None)
    }

    fn entry_with_rms(
        loss: f64,
        num_filters: usize,
        converged: bool,
        rms: Option<f64>,
    ) -> ParetoFilter {
        ParetoFilter {
            params: vec![0.0],
            flatness_loss: loss,
            score_loss: None,
            num_filters,
            converged,
            physical: rms.map(|rms| PhysicalResidual {
                auditory_frequency_measure: "test".into(),
                band_hz: [20.0, 20_000.0],
                target_weighted_rms_db: rms,
                p95_abs_residual_db: rms,
                worst_abs_residual_db: rms,
                band_rms_db: autoeq_objective::optim::BandRms {
                    bass: Some(rms),
                    mid: None,
                    treble: None,
                },
                worst_band: None,
                target_samples_sha256: None,
                weighting: autoeq_objective::optim::RESIDUAL_WEIGHTING_IDENTITY.into(),
            }),
        }
    }

    #[test]
    fn nan_failed_candidate_does_not_survive_valid_converged() {
        let filters = vec![entry(5.0, 2, true), entry(f64::NAN, 1, false)];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 1);
        assert!(front[0].converged);
        assert_eq!(front[0].flatness_loss, 5.0);
    }

    #[test]
    fn infinite_losses_are_filtered_before_ranking() {
        let filters = vec![
            entry(5.0, 2, true),
            entry(f64::INFINITY, 1, false),
            entry(f64::NEG_INFINITY, 3, false),
        ];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 1);
        assert_eq!(front[0].flatness_loss, 5.0);
    }

    #[test]
    fn all_failed_front_is_empty() {
        let filters = vec![entry(f64::NAN, 1, false), entry(f64::INFINITY, 2, false)];
        assert!(extract_non_dominated(&filters).is_empty());
        assert!(extract_non_dominated(&[]).is_empty());
    }

    #[test]
    fn finite_best_effort_is_kept_and_ranked() {
        // A failed run with a finite best-effort loss must still participate:
        // here it strictly beats the converged entry on loss.
        let filters = vec![entry(8.0, 2, true), entry(5.0, 2, false)];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 1);
        assert_eq!(front[0].flatness_loss, 5.0);
        assert!(!front[0].converged);
    }

    #[test]
    fn exact_tie_prefers_converged_entry() {
        let filters = vec![entry(5.0, 2, false), entry(5.0, 2, true)];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 1);
        assert!(front[0].converged);
    }

    #[test]
    fn nonfinite_other_never_dominates() {
        // Guard against NaN comparisons leaking through the `other` side:
        // a NaN entry must not dominate, nor be dominated into, the ranking.
        let filters = vec![
            entry(5.0, 2, true),
            entry(3.0, 3, true),
            entry(f64::NAN, 1, false),
        ];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 2);
        assert!(front.iter().all(|f| f.flatness_loss.is_finite()));
    }

    #[test]
    fn physically_dominated_choice_drops_out() {
        // Same scalar loss and filter count, worse physical RMS against
        // the same target: dominated on the physical objective alone.
        let filters = vec![
            entry_with_rms(5.0, 2, true, Some(2.0)),
            entry_with_rms(5.0, 2, true, Some(4.0)),
        ];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 1);
        assert_eq!(
            front[0].physical.as_ref().unwrap().target_weighted_rms_db,
            2.0
        );
    }

    #[test]
    fn physical_tradeoff_keeps_both_entries() {
        // Better scalar loss but worse physical RMS: a genuine tradeoff
        // once the physical quantity is named, so neither drops out.
        let filters = vec![
            entry_with_rms(5.0, 2, true, Some(4.0)),
            entry_with_rms(6.0, 2, true, Some(2.0)),
        ];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 2);
    }

    #[test]
    fn unscored_entries_keep_scalar_only_dominance() {
        let filters = vec![entry_with_rms(5.0, 2, true, Some(9.0)), entry(5.0, 2, true)];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 2, "missing physical score must not dominate");
    }

    #[test]
    fn conflicting_objectives_keep_tradeoff_front() {
        // Lower loss costs more filters: neither dominates the other.
        let filters = vec![
            entry(10.0, 1, true),
            entry(5.0, 2, true),
            entry(20.0, 3, true),
        ];
        let front = extract_non_dominated(&filters);
        assert_eq!(front.len(), 2);
    }
}
