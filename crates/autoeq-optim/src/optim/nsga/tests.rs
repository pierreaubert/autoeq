
use super::super::ObjectiveData;
use math_audio_optimisation::{NsgaConfig, NsgaVariant};

#[cfg(test)]
pub(super) mod nsga_front_report_tests {
    use super::super::super::backend::{FilterOptimizer, FilterOptimizerOutput};
    use super::super::super::compute::compute_pareto_objectives;
    use super::super::super::constraint_envelope::{ConstraintSpec, ParetoValidationError};
    use super::super::super::loss::{Objective, ObjectiveContext};
    use super::super::super::params::OptimParams;
    use super::super::super::run_control::OptimizerRunControl;
    use super::super::{
        ParetoSolution, autoeq_nsga_backend::AutoeqNsgaBackend, build::build_nsga_front_report,
        compromise::choose_compromise, nsga_front_report_json, types::judge_front_members,
    };
    use super::*;
    use crate::loss::LossType;
    use crate::roomeq::MultiMeasurementStrategy;
    use crate::{MultiObjectiveData, ObjectiveDataBuilder, PeqModel};
    use ndarray::Array1;
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    struct GainDistance {
        center_db: f64,
    }

    impl Objective for GainDistance {
        fn compute(&self, parameters: &[f64], _context: &ObjectiveContext<'_>) -> f64 {
            parameters
                .get(2)
                .map_or(f64::INFINITY, |gain| (gain - self.center_db).powi(2))
        }
    }

    struct ScoreCallCounter(std::sync::atomic::AtomicUsize);

    impl Objective for ScoreCallCounter {
        fn compute(&self, _parameters: &[f64], _context: &ObjectiveContext<'_>) -> f64 {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            1.0
        }
    }

    fn base_objective() -> ObjectiveData {
        let freqs = Array1::from_vec(vec![100.0, 200.0, 400.0, 800.0, 1600.0]);
        let n = freqs.len();
        ObjectiveDataBuilder::new(
            freqs,
            Array1::from_elem(n, 80.0),
            Array1::from_elem(n, 5.0),
            48000.0,
            PeqModel::Pk,
            LossType::SpeakerFlat,
        )
        .min_spacing_oct(0.5)
        .max_db(12.0)
        .min_db(0.0)
        .freq_range(20.0, 20000.0)
        .smoothing(false, 0)
        .build()
        .expect("valid base objective")
    }

    fn two_seat_objective(weights: Vec<f64>) -> ObjectiveData {
        let mut obj = base_objective();
        let seat = obj.clone();
        obj.multi_objective = Some(MultiObjectiveData {
            objectives: vec![obj.clone(), seat],
            strategy: MultiMeasurementStrategy::WeightedSum,
            weights,
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        obj
    }

    fn tradeoff_objective() -> ObjectiveData {
        let objective_for = |center_db| {
            let mut objective = base_objective();
            objective.loss_type = LossType::SpeakerScore;
            objective.min_db = -6.0;
            objective.max_db = 6.0;
            objective.objective = Some(Arc::new(GainDistance { center_db }));
            objective
        };
        let left = objective_for(-1.0);
        let right = objective_for(1.0);
        let mut objective = left.clone();
        objective.multi_objective = Some(MultiObjectiveData {
            objectives: vec![left, right],
            strategy: MultiMeasurementStrategy::WeightedSum,
            weights: vec![0.5, 0.5],
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        objective
    }

    fn candidate_at_gain(gain_db: f64) -> Vec<f64> {
        vec![500.0_f64.log10(), 1.0, gain_db]
    }

    fn sol(o1: f64, o2: f64) -> ParetoSolution {
        // One neutral peak filter: valid for the single-filter test objective.
        let x = Array1::from(vec![500f64.log10(), 1.0, 0.0]);
        ParetoSolution {
            x,
            objectives: vec![o1, o2],
            rank: 0,
            crowding_distance: 1.0,
        }
    }

    fn cfg() -> NsgaConfig {
        NsgaConfig {
            bounds: vec![(0.0, 1.0)],
            x0: None,
            population_size: 16,
            maxeval: 64,
            variant: NsgaVariant::Nsga2,
            seed: Some(1),
            ..Default::default()
        }
    }

    #[test]
    fn conflicting_front_selects_balanced_compromise() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        let front = vec![sol(0.0, 10.0), sol(5.0, 5.0), sol(10.0, 0.0)];
        let best = choose_compromise(&front, &objective).expect("non-empty front");
        assert_eq!(best.objectives, vec![5.0, 5.0]);

        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        assert_eq!(report.schema, "autoeq.nsga_front/v1");
        assert_eq!(report.backend, "autoeq:nsga2");
        assert_eq!(report.selection.rule, "normalized_compromise");
        assert_eq!(report.selection.selected_index, 1);
        assert_eq!(
            report.selection.scalar_baseline_rule,
            "configured_scalar:weightedsum"
        );
        // WeightedSum ties at 5.0 everywhere: scalar-best is the first minimum.
        assert_eq!(report.selection.scalar_best_index, 0);
        assert_eq!(report.objectives.len(), 2);
        assert_eq!(report.objectives[0].label, "seat_0");
        assert_eq!(report.objectives[1].label, "seat_1");
        assert_eq!(report.replay.variant, "NSGA-II");
        assert_eq!(report.replay.seed, Some(1));
        assert_eq!(report.replay.population_size, 16);
        assert_eq!(report.replay.maxeval, 64);
        assert_eq!(report.replay.n_params, 1);
        assert_eq!(report.nfev, 64);
        assert_eq!(report.generations, 4);
        for point in &report.points {
            assert_eq!(point.objectives.len(), 2);
            assert!(point.compromise_distance.is_finite());
            assert!(point.constraint.scalar_loss.is_finite());
        }
    }

    #[test]
    fn report_json_round_trip() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        let front = vec![sol(0.0, 10.0), sol(5.0, 5.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        let json = nsga_front_report_json(&report);
        assert!(json.contains("autoeq.nsga_front/v1"));
        assert!(json.contains("normalized_compromise"));
        let decoded: super::super::types::NsgaFrontReport =
            serde_json::from_str(&json).expect("report JSON decodes");
        assert_eq!(decoded, report);
    }

    #[test]
    fn duplicates_select_first_deterministically() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        // Duplicate nondominated points plus a dominated one: both copies are
        // kept, and the tie resolves to the first index every time.
        let front = vec![sol(3.0, 3.0), sol(3.0, 3.0), sol(5.0, 5.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        assert_eq!(report.points.len(), 3);
        assert_eq!(report.selection.selected_index, 0);
        assert!(
            (report.points[0].compromise_distance - report.points[1].compromise_distance).abs()
                < 1e-15
        );
    }

    #[test]
    fn constant_axis_does_not_poison_normalisation() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        // First axis is constant (zero ideal-nadir span): it must contribute
        // 0.0 to the distance, leaving the second axis decisive.
        let front = vec![sol(5.0, 1.0), sol(5.0, 9.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        assert_eq!(report.selection.ideal, vec![5.0, 1.0]);
        assert_eq!(report.selection.nadir, vec![5.0, 9.0]);
        assert_eq!(report.points[0].compromise_distance, 0.0);
        assert!(report.points[1].compromise_distance > 0.0);
        assert_eq!(report.selection.selected_index, 0);
    }

    #[test]
    fn extreme_weights_ignore_zero_weight_axis() {
        let objective = two_seat_objective(vec![1.0, 0.0]);
        let front = vec![sol(0.0, 100.0), sol(1.0, 0.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        assert_eq!(report.selection.weights, vec![1.0, 0.0]);
        assert_eq!(report.points[0].compromise_distance, 0.0);
        assert_eq!(report.selection.selected_index, 0);
    }

    #[test]
    fn empty_front_returns_none() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        assert!(choose_compromise(&[], &objective).is_none());
        assert!(build_nsga_front_report("autoeq:nsga2", &cfg(), &[], &objective, 0, 0).is_none());
    }

    #[test]
    fn exhausted_search_cap_uses_validation_front_for_compromise_ordering() {
        let objective = tradeoff_objective();
        let control = OptimizerRunControl::new(NonZeroUsize::new(1).expect("positive cap"));
        let search = objective.with_run_control(control.clone());

        // Consume the single search slot. Later Pareto calls through this view
        // are deliberately refused as +infinity by the exhausted search gate.
        assert!(
            compute_pareto_objectives(&candidate_at_gain(0.0), &search)
                .iter()
                .all(|value| value.is_finite())
        );
        assert!(control.snapshot().budget_exhausted);

        let raw_front = [-1.0, 0.0, 1.0]
            .into_iter()
            .enumerate()
            .map(|(rank, gain)| ParetoSolution {
                x: Array1::from(candidate_at_gain(gain)),
                objectives: vec![0.0, 0.0],
                rank,
                crowding_distance: 1.0,
            })
            .collect::<Vec<_>>();
        let invalid_search_front = judge_front_members(
            "test-nsga",
            &raw_front,
            &search,
            &ConstraintSpec::unconstrained(),
        )
        .expect_err("an exhausted search view cannot be used for validation scoring");
        assert!(matches!(
            invalid_search_front,
            ParetoValidationError::Invalid(_)
        ));

        let validation = search.post_search_validation_view();
        let finite_front = judge_front_members(
            "test-nsga",
            &raw_front,
            &validation,
            &ConstraintSpec::unconstrained(),
        )
        .expect("validation scores are outside the exhausted search cap");
        assert_eq!(
            finite_front
                .members
                .iter()
                .map(|point| point.objectives.clone())
                .collect::<Vec<_>>(),
            vec![vec![0.0, 4.0], vec![1.0, 1.0], vec![4.0, 0.0]]
        );
        let best =
            choose_compromise(&finite_front.members, &validation).expect("finite tradeoff point");
        assert!((best.x[2] - 0.0).abs() < 1e-12);
        let snapshot = control.snapshot();
        assert_eq!(snapshot.evaluations_started, 1);
        assert_eq!(snapshot.validation_evaluations_started, 3);
        assert_eq!(snapshot.validation_evaluations_completed, 3);
    }

    #[test]
    fn fixed_seed_nsga16_cap_allows_finite_post_search_front_scoring() {
        let objective = tradeoff_objective();
        let control = OptimizerRunControl::new(NonZeroUsize::new(16).expect("positive cap"));
        let search = objective.with_run_control(control.clone());
        let args = crate::OptimizationConfig {
            num_filters: 1,
            population: 16,
            maxeval: 16,
            seed: Some(20261003),
            no_parallel: true,
            ..crate::OptimizationConfig::default()
        };
        let params = OptimParams::from(&args);
        let backend = AutoeqNsgaBackend::new_nsga2("autoeq:nsga2");
        let lower = vec![2.0, 0.3, -6.0];
        let upper = vec![3.0, 8.0, 6.0];
        let mut x = vec![500.0_f64.log10(), 1.0, 0.0];
        let profile = backend
            .evaluation_budget_profile(&lower, &upper, &params)
            .expect("NSGA reports its search budget profile");
        assert_eq!(profile.requested_evaluations, 16);
        assert_eq!(profile.solver_evaluation_limit, Some(16));
        assert_eq!(profile.minimum_complete_batch, 16);

        let output = backend.optimize_with_report(&mut x, &lower, &upper, search, &params, None);
        let (status, loss) = match output {
            FilterOptimizerOutput::Completed {
                result: Ok(result),
                pareto_report: Some(report),
            } => {
                report
                    .validate()
                    .expect("dispatch report is internally consistent");
                assert_eq!(report.returned_parameters, x);
                let selected = &report.candidates[report.selection.selected_candidate_index];
                assert_eq!(selected.validated_parameters, x);
                assert_eq!(
                    selected.source_index,
                    report.selection.selected_source_index
                );
                result
            }
            other => panic!("fixed-seed NSGA should return a validated report, got {other:?}"),
        };
        assert!(loss.is_finite(), "status={status}");
        assert!(status.contains("selected compromise scalar loss"));
        assert!(x.iter().all(|value| value.is_finite()));

        let snapshot = control.snapshot();
        assert_eq!(snapshot.evaluation_budget, 16);
        assert_eq!(snapshot.evaluations_started, 16);
        assert!(snapshot.budget_exhausted);
        assert!(snapshot.validation_evaluations_started > 0);
        assert_eq!(
            snapshot.validation_evaluations_started,
            snapshot.validation_evaluations_completed
        );
    }

    #[test]
    fn compromise_and_report_refuse_nonfinite_or_mismatched_objectives() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        let infinite_front = vec![
            sol(f64::INFINITY, f64::INFINITY),
            sol(f64::INFINITY, f64::INFINITY),
        ];
        // The old normalization treated inf-inf as a non-finite span and set
        // every axis distance to zero, so this front selected its first row.
        assert_eq!(
            super::super::super::helpers::compromise_distance(
                &[f64::INFINITY, f64::INFINITY],
                &[f64::INFINITY, f64::INFINITY],
                &[f64::INFINITY, f64::INFINITY],
                &[0.5, 0.5],
            ),
            0.0
        );
        assert!(choose_compromise(&infinite_front, &objective).is_none());
        assert!(
            build_nsga_front_report("autoeq:nsga2", &cfg(), &infinite_front, &objective, 16, 1)
                .is_none()
        );

        let nan_front = vec![sol(f64::NAN, 1.0), sol(1.0, 1.0)];
        assert!(choose_compromise(&nan_front, &objective).is_none());
        let mismatched_front = vec![sol(0.0, 1.0), {
            let mut point = sol(1.0, 0.0);
            point.objectives.pop();
            point
        }];
        assert!(choose_compromise(&mismatched_front, &objective).is_none());
    }

    #[test]
    fn invalid_report_front_is_rejected_before_scalar_scoring() {
        let counter = Arc::new(ScoreCallCounter(std::sync::atomic::AtomicUsize::new(0)));
        let mut objective = two_seat_objective(vec![0.5, 0.5]);
        let multi = objective
            .multi_objective
            .as_mut()
            .expect("two-seat objective");
        for seat in &mut multi.objectives {
            seat.loss_type = LossType::SpeakerScore;
            seat.objective = Some(counter.clone());
        }
        let invalid_front = vec![sol(f64::NAN, 1.0)];

        assert!(
            build_nsga_front_report("autoeq:nsga2", &cfg(), &invalid_front, &objective, 16, 1)
                .is_none()
        );
        assert_eq!(counter.0.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn per_point_evidence_is_internally_consistent() {
        let objective = two_seat_objective(vec![0.5, 0.5]);
        let front = vec![sol(0.0, 10.0), sol(5.0, 5.0)];
        let report = build_nsga_front_report("autoeq:nsga2", &cfg(), &front, &objective, 64, 4)
            .expect("report");
        for point in &report.points {
            let ev = &point.constraint;
            assert!((ev.scalar_loss - (ev.base_scalar + ev.total_penalty)).abs() < 1e-9);
            assert!(
                ev.feasible
                    == (ev.ceiling_violation == 0.0
                        && ev.spacing_violation == 0.0
                        && ev.min_gain_violation == 0.0)
            );
            assert!(ev.ceiling_violation >= 0.0);
            assert!(ev.spacing_violation >= 0.0);
            assert!(ev.min_gain_violation >= 0.0);
        }
        // scalar_best_index is the argmin of the reported scalar losses.
        let best = report
            .points
            .iter()
            .min_by(|a, b| {
                a.constraint
                    .scalar_loss
                    .total_cmp(&b.constraint.scalar_loss)
            })
            .expect("points");
        assert_eq!(report.selection.scalar_best_index, best.index);
    }
}
