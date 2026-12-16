use super::super::ObjectiveData;
use super::constrained_candidate::constrain_candidate;
use super::enforce::enforce_local_q_at_centers;
use super::helpers::envelope_bound_at;
use super::judge::judge_pareto_members_with_stop;
use crate::LossType;
use crate::PeqModel;

#[cfg(test)]
pub(super) mod constraint_envelope_tests {
    
    
    use super::super::*;
    use super::*;
    use crate::optim::ObjectiveDataBuilder;
    use ndarray::Array1;

    struct CancelOnFirstScore {
        control: super::super::super::run_control::OptimizerRunControl,
        scores: std::sync::atomic::AtomicUsize,
    }

    impl super::super::super::loss::Objective for CancelOnFirstScore {
        fn compute(
            &self,
            _parameters: &[f64],
            _context: &super::super::super::loss::ObjectiveContext<'_>,
        ) -> f64 {
            if self
                .scores
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                == 0
            {
                self.control.request_cancel();
            }
            1.0
        }
    }

    fn flat_objective(freqs: Vec<f64>) -> ObjectiveData {
        let freqs = Array1::from_vec(freqs);
        let n = freqs.len();
        ObjectiveDataBuilder::new(
            freqs,
            Array1::zeros(n),
            Array1::from_elem(n, 5.0),
            48_000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
        )
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20_000.0)
        .build()
        .expect("valid test objective")
    }

    fn log_grid() -> Vec<f64> {
        Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 200).to_vec()
    }

    #[test]
    fn pareto_front_validation_propagates_its_own_mid_pass_stop_without_partial_members() {
        use std::num::NonZeroUsize;

        let control = super::super::super::run_control::OptimizerRunControl::new(
            NonZeroUsize::new(8).expect("positive score budget"),
        );
        let mut data = flat_objective(log_grid());
        // SpeakerScore takes the custom Objective path in compute_base_fitness_single;
        // SpeakerFlat uses the prepared flat scorer and would never request cancellation.
        data.loss_type = LossType::SpeakerScore;
        data.objective = Some(std::sync::Arc::new(CancelOnFirstScore {
            control: control.clone(),
            scores: std::sync::atomic::AtomicUsize::new(0),
        }));
        let validation = data.with_validation_tracking(control.clone());
        let candidate = vec![500.0_f64.log10(), 1.0, 0.0];
        let result = judge_pareto_members_with_stop(
            "cancel-during-pareto",
            &[candidate.clone(), candidate],
            &validation,
            &ConstraintSpec::unconstrained(),
        );

        assert!(matches!(result, Err(ParetoValidationError::Stopped(_))));
        let snapshot = control.snapshot();
        assert!(snapshot.cancellation_requested);
        assert_eq!(snapshot.validation_evaluations_started, 1);
        assert_eq!(snapshot.validation_evaluations_completed, 1);
        assert_eq!(snapshot.validation_evaluations_refused, 0);
    }

    #[test]
    fn terminal_stop_does_not_mask_malformed_or_infeasible_front_errors() {
        use std::num::NonZeroUsize;

        let control = super::super::super::run_control::OptimizerRunControl::new(
            NonZeroUsize::new(8).expect("positive score budget"),
        );
        control.request_cancel();
        let data = flat_objective(log_grid()).with_validation_tracking(control.clone());
        let spec = ConstraintSpec::unconstrained();

        let malformed = judge_pareto_members_with_stop(
            "cancelled-malformed-front",
            &[vec![f64::NAN]],
            &data,
            &spec,
        );
        assert!(matches!(malformed, Err(ParetoValidationError::Invalid(_))));

        let empty = judge_pareto_members_with_stop("cancelled-empty-front", &[], &data, &spec);
        assert!(matches!(empty, Err(ParetoValidationError::Invalid(_))));

        let zero_boost = [(20.0, 0.0), (20_000.0, 0.0)];
        let restrictive = ConstraintSpec {
            boost_knots: Some(&zero_boost),
            ..ConstraintSpec::unconstrained()
        };
        let infeasible_front = vec![
            vec![500.0_f64.log10(), 1.0, 6.0],
            vec![1_000.0_f64.log10(), 1.0, 6.0],
        ];
        let infeasible = judge_pareto_members_with_stop(
            "cancelled-infeasible-front",
            &infeasible_front,
            &data,
            &restrictive,
        );
        assert!(matches!(infeasible, Err(ParetoValidationError::Invalid(_))));
        assert!(infeasible.unwrap_err().to_string().contains("refused all"));

        let snapshot = control.snapshot();
        assert!(snapshot.cancellation_requested);
        assert_eq!(snapshot.validation_evaluations_started, 0);
    }

    #[test]
    fn all_candidate_layouts_reject_nonfinite_parameters_without_envelopes() {
        for loss_type in [
            LossType::SpeakerFlat,
            LossType::DriversFlat,
            LossType::MultiSubFlat,
        ] {
            let mut data = flat_objective(log_grid());
            data.loss_type = loss_type;
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let error = constrain_candidate(
                    "invalid",
                    &[3.0, 1.0, value],
                    &data,
                    &ConstraintSpec::unconstrained(),
                )
                .unwrap_err();
                assert!(error.contains("nonfinite parameter at index 2"), "{error}");
            }
        }
    }

    #[test]
    fn optim_local_q_preserves_bass_and_caps_treble() {
        // Explicit two-cap fixture at an arbitrary 100/1000 Hz hinge: not a
        // production Schroeder crossover, so the test pins the mechanism
        // rather than a hard-coded band split.
        let knots = vec![(100.0, 10.0), (1000.0, 1.0)];
        // Log-frequency interpolation is exact at the geometric mid-hinge.
        assert!((envelope_bound_at(&knots, 316.227_766_016_837_9) - 5.5).abs() < 1e-9);
        let x = vec![60.0_f64.log10(), 8.0, -6.0, 6000.0_f64.log10(), 8.0, -6.0];
        let (out, adjustments) =
            enforce_local_q_at_centers(&x, PeqModel::Pk, LossType::SpeakerFlat, 12.0, Some(&knots))
                .expect("valid knots");
        // Bass filter keeps its high Q: the treble guard must not leak down.
        assert_eq!(out[1], 8.0);
        // Treble filter is capped at the local bound 1.0.
        assert_eq!(out[4], 1.0);
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].filter_index, 1);
        assert!((adjustments[0].local_cap - 1.0).abs() < 1e-12);
        assert!(!adjustments[0].bound_by_global());

        // A stricter global cap binds everywhere, including bass.
        let (out, adjustments) =
            enforce_local_q_at_centers(&x, PeqModel::Pk, LossType::SpeakerFlat, 0.5, Some(&knots))
                .expect("valid knots");
        assert_eq!(out[1], 0.5);
        assert_eq!(out[4], 0.5);
        assert!(adjustments.iter().all(|a| a.bound_by_global()));
    }

    #[test]
    fn optim_local_q_skips_shelf_filters() {
        // LsPk shelf Q is pinned and unused by the DSP core; a treble cap
        // must not rewrite it, while the peak still enforces.
        let knots = vec![(20.0, 0.5), (20_000.0, 0.5)];
        let x = vec![60.0_f64.log10(), 1.0, -3.0, 3000.0_f64.log10(), 4.0, -3.0];
        let (out, adjustments) = enforce_local_q_at_centers(
            &x,
            PeqModel::LsPk,
            LossType::SpeakerFlat,
            12.0,
            Some(&knots),
        )
        .expect("valid knots");
        assert_eq!(out[1], 1.0, "shelf Q must stay pinned");
        assert_eq!(out[4], 0.5, "peak Q enforces the local cap");
        assert_eq!(adjustments.len(), 1);
        assert_eq!(adjustments[0].filter_index, 1);
    }

    // Resolution-guard x envelope integration tests (moved with the
    // guard to autoeq-objective in Phase 3c; they exercise
    // constrain_candidate, which stays in this crate).

    
    
    
    
    

}
