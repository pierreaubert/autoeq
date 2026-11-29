//! Multi-objective optimization for Pareto-optimal filter sets.
//!
//! Research:
//! "Multi-Objective Genetic Algorithms for Loudspeaker Equalization"
//! "Pareto-Optimal Solutions for Loudspeaker System Design"

use crate::OptimParams;
use crate::optim::ObjectiveData;
use autoeq_objective::optim::compute_detailed_fitness;

pub use super::types::{ParetoFilter, extract_non_dominated, print_pareto_front};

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
        let (lower_bounds, upper_bounds) = crate::optim::params::setup_bounds(&params_with_filters);
        // Initialize x with random/initial values or let optimizer handle it
        // The optimizer expects x to be initialized.
        // We can use setup_initial_guess from workflow
        // O1: project the seed onto the configured per-filter gain
        // envelopes. Deterministic and bit-identical without envelopes.
        let mut x = crate::optim::constraint_envelope::project_gains_onto_envelopes(
            &crate::optim::params::initial_guess(
                &params_with_filters,
                &lower_bounds,
                &upper_bounds,
            ),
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

#[cfg(test)]
mod pareto_front_tests {
    use super::{ParetoFilter, extract_non_dominated};
    use autoeq_objective::optim::PhysicalResidual;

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
