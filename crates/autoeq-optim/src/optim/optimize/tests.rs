use super::super::backend::FilterOptimizerOutput;
use super::helpers::finalize_dispatch_winner;
use super::helpers::project_scalar_ceiling;
use super::helpers::validation_refusal_caused_by_stop;
use super::normalize::normalize_backend_output;
use super::optimize_filters_with_callback;
use super::optimize_filters_with_run_control_and_algo_override_detailed;
use super::optimize_filters_with_run_control_detailed;

#[cfg(test)]
pub(super) mod evidence_validation_tests {
    use super::super::*;
    use super::*;

    fn pareto_report(parameters: Vec<f64>) -> autoeq_core::optim_types::ParetoDispatchReport {
        autoeq_core::optim_types::ParetoDispatchReport {
            schema: "roomeq.pareto_dispatch/v1".into(),
            backend: "autoeq:nsga2".into(),
            submitted_count: 1,
            refused_source_indices: Vec::new(),
            candidates: vec![autoeq_core::optim_types::ParetoCandidateEvidence {
                source_index: 0,
                search_parameters: parameters.clone(),
                search_objectives: vec![1.0],
                validated_parameters: parameters.clone(),
                validated_objectives: vec![1.0],
                rank: Some(0),
                crowding_distance: Some(
                    autoeq_core::optim_types::ParetoCrowdingDistance::Unbounded,
                ),
                scalar_loss: Some(1.0),
            }],
            selection: autoeq_core::optim_types::ParetoSelectionEvidence {
                rule: "normalized_compromise".into(),
                weights: vec![1.0],
                ideal: vec![1.0],
                nadir: vec![1.0],
                selected_candidate_index: 0,
                selected_source_index: 0,
                scalar_baseline_rule: Some("configured_scalar:single".into()),
                scalar_best_source_index: Some(0),
                scalar_best_loss: Some(1.0),
                objective_units: Vec::new(),
                sensitivity: None,
            },
            returned_parameters: parameters,
            search_evaluations: Some(16),
            generations: Some(1),
        }
    }

    #[test]
    fn backend_output_accepts_only_a_valid_report_matching_the_returned_vector() {
        let parameters = vec![0.25];
        let valid = normalize_backend_output(
            FilterOptimizerOutput::Completed {
                result: Ok(("done".into(), 1.0)),
                pareto_report: Some(pareto_report(parameters.clone())),
            },
            "autoeq:nsga2",
            &parameters,
        );
        assert!(valid.result.is_ok());
        assert_eq!(valid.pareto_report.unwrap().returned_parameters, parameters);
        assert!(!valid.validation_stop_refusal);

        let mismatched = normalize_backend_output(
            FilterOptimizerOutput::Completed {
                result: Ok(("done".into(), 1.0)),
                pareto_report: Some(pareto_report(vec![0.5])),
            },
            "autoeq:nsga2",
            &[0.25],
        );
        assert!(mismatched.result.is_err());
        assert!(mismatched.pareto_report.is_none());
        assert!(!mismatched.validation_stop_refusal);

        let wrong_backend = normalize_backend_output(
            FilterOptimizerOutput::Completed {
                result: Ok(("done".into(), 2.0)),
                pareto_report: Some(pareto_report(parameters.clone())),
            },
            "autoeq:bo",
            &parameters,
        );
        assert!(
            wrong_backend
                .result
                .unwrap_err()
                .0
                .contains("resolved backend")
        );
        assert!(wrong_backend.pareto_report.is_none());

        let wrong_score = normalize_backend_output(
            FilterOptimizerOutput::Completed {
                result: Ok(("done".into(), 2.0)),
                pareto_report: Some(pareto_report(parameters.clone())),
            },
            "autoeq:nsga2",
            &parameters,
        );
        assert!(wrong_score.result.unwrap_err().0.contains("scalar loss"));
        assert!(wrong_score.pareto_report.is_none());
    }

    #[test]
    fn backend_output_never_keeps_reports_on_errors_or_typed_stops() {
        let parameters = vec![0.25];
        let failed = normalize_backend_output(
            FilterOptimizerOutput::Completed {
                result: Err(("real backend failure".into(), f64::INFINITY)),
                pareto_report: Some(pareto_report(parameters.clone())),
            },
            "autoeq:nsga2",
            &parameters,
        );
        assert!(failed.result.is_err());
        assert!(
            failed
                .result
                .unwrap_err()
                .0
                .contains("attached Pareto evidence")
        );
        assert!(failed.pareto_report.is_none());
        assert!(!failed.validation_stop_refusal);

        let stopped = normalize_backend_output(
            FilterOptimizerOutput::StoppedDuringValidation {
                reason: "cancelled during front validation".into(),
            },
            "autoeq:nsga2",
            &parameters,
        );
        assert!(stopped.result.is_err());
        assert!(stopped.pareto_report.is_none());
        assert!(stopped.validation_stop_refusal);
    }

    #[test]
    fn converged_backend_cannot_authorize_nonfinite_parameters_or_invalid_bounds() {
        for (parameters, lower, upper) in [
            (vec![f64::NAN], vec![0.0], vec![1.0]),
            (vec![f64::INFINITY], vec![0.0], vec![1.0]),
            (vec![0.5], vec![f64::NAN], vec![1.0]),
            (vec![0.5], vec![0.0], vec![f64::NAN]),
            (vec![0.5], vec![1.0], vec![0.0]),
            (vec![0.5], vec![f64::NEG_INFINITY], vec![f64::INFINITY]),
            (vec![0.5], vec![], vec![1.0]),
        ] {
            let evidence = OptimizerRunEvidence::from_backend_result(
                "autoeq:de",
                Ok(("converged nfev=10".into(), 0.0)),
                &parameters,
                &lower,
                &upper,
                10,
                Some(7),
            );
            assert_eq!(evidence.termination, OptimizerTermination::InvalidResult);
            assert_eq!(evidence.confidence, OptimizerConfidence::Unusable);
            assert!(!evidence.converged && !evidence.best_effort);
            assert!(evidence.max_constraint_violation.is_infinite());
        }
    }

    #[test]
    fn valid_budget_limited_candidate_retains_best_effort_evidence() {
        let evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok(("maximum evaluations reached nfev=10".into(), 0.5)),
            &[0.0, 1.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            10,
            Some(7),
        );
        assert_eq!(evidence.termination, OptimizerTermination::EvaluationLimit);
        assert!(evidence.best_effort);
        assert_eq!(evidence.max_constraint_violation, 0.0);
    }

    #[test]
    fn failed_result_with_invalid_parameters_is_invalid_result() {
        let evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Err(("solver returned an invalid candidate".into(), f64::INFINITY)),
            &[f64::NAN],
            &[0.0],
            &[1.0],
            10,
            Some(7),
        );

        assert_eq!(evidence.termination, OptimizerTermination::InvalidResult);
        assert!(!evidence.has_valid_candidate());
        assert!(!evidence.best_effort);
    }

    #[test]
    fn failed_result_with_valid_candidate_and_infinite_sentinel_is_backend_failure() {
        let evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Err(("solver failed independently".into(), f64::INFINITY)),
            &[0.5],
            &[0.0],
            &[1.0],
            10,
            Some(7),
        );

        assert_eq!(evidence.termination, OptimizerTermination::BackendFailure);
        assert!(!evidence.has_valid_candidate());
        assert!(!evidence.best_effort);
    }

    #[test]
    fn validation_stop_refusal_maps_only_a_valid_backend_winner_to_stop_evidence() {
        use super::super::super::run_control::{EvaluationStage, OptimizerRunControl};
        use std::num::NonZeroUsize;

        let parameters = [0.5];
        let lower = [0.0];
        let upper = [1.0];
        let backend_winner = Ok(("backend best".to_owned(), 0.25));
        let refused_finalization = Err(("finalizer score refused".to_owned(), f64::INFINITY));

        for deadline in [false, true] {
            let control = OptimizerRunControl::new(NonZeroUsize::new(3).unwrap());
            let before = control.snapshot();
            if deadline {
                control.request_deadline();
            } else {
                control.request_cancel();
            }
            assert!(
                control
                    .begin_evaluation(EvaluationStage::Validation, 1)
                    .is_none()
            );
            let after = control.snapshot();

            assert!(validation_refusal_caused_by_stop(
                &backend_winner,
                &refused_finalization,
                &parameters,
                (&lower, &upper),
                (&before, &after),
                (None, None),
            ));
            let mut evidence = OptimizerRunEvidence::from_backend_result(
                "autoeq:cobra",
                refused_finalization.clone(),
                &parameters,
                &lower,
                &upper,
                3,
                Some(1),
            );
            assert_eq!(evidence.termination, OptimizerTermination::BackendFailure);
            evidence.apply_validation_refusal_stop(&after, true);
            assert_eq!(
                evidence.termination,
                if deadline {
                    OptimizerTermination::TimedOut
                } else {
                    OptimizerTermination::UserStopped
                }
            );

            let real_backend_failure = Err(("solver failed before finalization".to_owned(), 1.0));
            assert!(!validation_refusal_caused_by_stop(
                &real_backend_failure,
                &refused_finalization,
                &parameters,
                (&lower, &upper),
                (&before, &after),
                (None, None),
            ));
            let mut failure = OptimizerRunEvidence::from_backend_result(
                "autoeq:cobra",
                real_backend_failure,
                &parameters,
                &lower,
                &upper,
                3,
                Some(1),
            );
            failure.apply_validation_refusal_stop(&after, false);
            assert_eq!(failure.termination, OptimizerTermination::BackendFailure);

            let invalid_parameters = [f64::NAN];
            assert!(!validation_refusal_caused_by_stop(
                &backend_winner,
                &refused_finalization,
                &invalid_parameters,
                (&lower, &upper),
                (&before, &after),
                (None, None),
            ));
            let mut invalid = OptimizerRunEvidence::from_backend_result(
                "autoeq:cobra",
                refused_finalization.clone(),
                &invalid_parameters,
                &lower,
                &upper,
                3,
                Some(1),
            );
            assert_eq!(invalid.termination, OptimizerTermination::InvalidResult);
            invalid.apply_validation_refusal_stop(&after, true);
            assert_eq!(invalid.termination, OptimizerTermination::InvalidResult);
        }
    }

    #[test]
    fn validation_refusal_in_another_stage_does_not_reclassify_finalizer_failure() {
        use super::super::super::run_control::{EvaluationStage, OptimizerRunControl};
        use std::num::NonZeroUsize;

        let root = OptimizerRunControl::new(NonZeroUsize::new(3).unwrap());
        let finalizing_stage = root.with_stage_budget(NonZeroUsize::new(2).unwrap());
        let unrelated_stage = root.with_stage_budget(NonZeroUsize::new(2).unwrap());
        let before_root = finalizing_stage.snapshot();
        let before_stage = finalizing_stage.stage_snapshot();

        root.request_cancel();
        assert!(
            unrelated_stage
                .begin_evaluation(EvaluationStage::Validation, 1)
                .is_none()
        );

        let after_root = finalizing_stage.snapshot();
        let after_stage = finalizing_stage.stage_snapshot();
        assert_eq!(after_root.validation_evaluations_refused, 1);
        assert_eq!(
            after_stage.as_ref().unwrap().validation_evaluations_refused,
            0
        );
        assert!(!validation_refusal_caused_by_stop(
            &Ok(("backend best".to_owned(), 0.25)),
            &Err(("finalizer failed".to_owned(), f64::INFINITY)),
            &[0.5],
            (&[0.0], &[1.0]),
            (&before_root, &after_root),
            (before_stage.as_ref(), after_stage.as_ref()),
        ));
    }
}

#[cfg(test)]
pub(super) mod staged_run_control_tests {
    use super::super::*;
    use super::*;
    use crate::Curve;
    use crate::OptimizationConfig as Args;
    use ndarray::Array1;
    use std::num::NonZeroUsize;

    fn scalar_fixture() -> (
        ObjectiveData,
        crate::OptimParams,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
    ) {
        let args = Args {
            num_filters: 1,
            population: 6,
            maxeval: 60,
            seed: Some(1),
            min_freq: 20.0,
            max_freq: 20_000.0,
            min_db: -12.0,
            max_db: 12.0,
            ..Args::default()
        };
        let params = crate::OptimParams::from(&args);
        let frequencies = Array1::from(vec![
            20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 5120.0, 10_240.0,
        ]);
        let input = Curve {
            freq: frequencies.clone(),
            spl: Array1::from_elem(frequencies.len(), 5.0),
            ..Default::default()
        };
        let target = Curve {
            freq: frequencies.clone(),
            spl: Array1::zeros(frequencies.len()),
            ..Default::default()
        };
        let deviation = Curve {
            freq: frequencies,
            spl: Array1::from_elem(10, 5.0),
            ..Default::default()
        };
        let (objective, _) = super::super::super::setup::setup_objective_data(
            &params, &input, &target, &deviation, &None,
        )
        .expect("valid fixture objective");
        let (lower, upper) = super::super::super::setup::setup_bounds(&params);
        let initial = super::super::super::setup::initial_guess(&params, &lower, &upper);
        (objective, params, lower, upper, initial)
    }

    #[test]
    fn scalar_ceiling_projection_repairs_captured_penalty_winner_without_relaxation() {
        let (mut objective, _, _, _, _) = scalar_fixture();
        objective.freqs = std::sync::Arc::new(Array1::from_iter(
            (0..=120).map(|index| 20.0 + 4.0 * f64::from(index)),
        ));
        objective.max_db = 4.0;
        objective.min_db = -9.0;
        objective.peq_model = crate::PeqModel::Pk;
        // Retained medium QA seed 424283: the penalty winner exceeds the
        // summed 4 dB ceiling although both individual boosts obey their box.
        let original = vec![
            2.0403492166056214,
            5.999999763230809,
            3.999999618977638,
            2.203774829173711,
            3.960197449423821,
            4.0,
            2.3297769726370374,
            4.968916657871044,
            -9.0,
            2.659911160584285,
            3.9715693590382495,
            -6.51035342083007,
        ];
        let lower: Vec<_> = (0..4).flat_map(|_| [20.0_f64.log10(), 0.5, -9.0]).collect();
        let before = super::super::super::compute::compute_ceiling_violation_into(
            &objective.freqs,
            &original,
            objective.srate,
            objective.peq_model,
            4.0,
        );
        assert!(
            before > 0.0,
            "the captured winner must reproduce the violation: {before}"
        );
        let repaired = project_scalar_ceiling(&original, &lower, &objective)
            .expect("boost reductions admit a feasible ceiling");
        assert_eq!(
            super::super::super::compute::compute_ceiling_violation_into(
                &objective.freqs,
                &repaired,
                objective.srate,
                objective.peq_model,
                4.0,
            ),
            0.0
        );
        for (before, after) in original
            .as_chunks::<3>()
            .0
            .iter()
            .zip(repaired.as_chunks::<3>().0.iter())
        {
            assert_eq!(
                &before[..2],
                &after[..2],
                "frequency and Q remain unchanged"
            );
            if before[2] <= 0.0 {
                assert_eq!(before[2], after[2], "cuts remain unchanged");
            } else {
                assert!(after[2] >= 0.0 && after[2] <= before[2]);
                assert!(
                    before[2] - after[2] < 1e-4,
                    "repair the defect without discarding the correction"
                );
            }
        }
        // Independent complex biquad transfer evaluation bypasses the cached
        // polynomial response used by the production ceiling constraint.
        for frequency in objective.freqs.iter().copied() {
            let db: f64 = repaired
                .as_chunks::<3>()
                .0
                .iter()
                .map(|filter| {
                    crate::iir::Biquad::new(
                        crate::iir::BiquadFilterType::Peak,
                        10.0_f64.powf(filter[0]),
                        objective.srate,
                        filter[1],
                        filter[2],
                    )
                    .complex_response(frequency)
                    .norm()
                    .log10()
                        * 20.0
                })
                .sum();
            assert!(
                db <= 4.0 + 1e-8,
                "independent response {db} dB at {frequency} Hz"
            );
        }
        assert_eq!(
            project_scalar_ceiling(&repaired, &lower, &objective).expect("already feasible winner"),
            repaired
        );
        let mut fixed = lower;
        fixed[2] = original[2];
        fixed[5] = original[5];
        assert!(
            project_scalar_ceiling(&original, &fixed, &objective).is_err(),
            "fixed boosts cannot be falsely certified feasible"
        );
    }

    #[test]
    fn dispatch_repairs_composite_ceiling_after_resolution_broadens_boosts() {
        let (mut objective, mut params, _, _, _) = scalar_fixture();
        params.num_filters = 2;
        params.max_db = 4.0;
        params.min_q = 0.1;
        params.max_q = 6.0;
        params.min_spacing_oct = 0.0;
        objective.max_db = 4.0;
        objective.min_spacing_oct = 0.0;
        objective.peak_resolution_guard = Some(super::super::super::PeakResolutionGuard {
            support: std::sync::Arc::new(
                autoeq_core::resolution::MeasurementResolution::from_grid(
                    objective.freqs.as_slice().unwrap(),
                )
                .unwrap(),
            ),
            minimum_q: 0.1,
            maximum_q: 6.0,
            boost_max_q: None,
            low_freq_max_q: None,
            smoothing_octaves: 0.5,
        });
        let lower = vec![20.0_f64.log10(), 0.1, -12.0, 20.0_f64.log10(), 0.1, -12.0];
        let upper = vec![
            20_000.0_f64.log10(),
            6.0,
            4.0,
            20_000.0_f64.log10(),
            6.0,
            4.0,
        ];
        let mut candidate = vec![100.0_f64.log10(), 6.0, 4.0, 160.0_f64.log10(), 6.0, 4.0];
        finalize_dispatch_winner(
            "width-then-ceiling",
            &mut candidate,
            &lower,
            &upper,
            &objective,
            &params,
            Ok((String::from("captured"), 0.0)),
        )
        .expect("gain reduction preserves both bandwidth and the strict composite ceiling");
        assert!(candidate[1] < 1.0 && candidate[4] < 1.0);
        assert!(candidate[2] < 4.0 && candidate[5] < 4.0);
        assert_eq!(
            super::super::super::compute::compute_ceiling_violation_into(
                &objective.freqs,
                &candidate,
                objective.srate,
                objective.peq_model,
                4.0,
            ),
            0.0
        );
        for frequency in objective.freqs.iter().copied() {
            let response_db: f64 = candidate
                .as_chunks::<3>()
                .0
                .iter()
                .map(|filter| {
                    crate::iir::Biquad::new(
                        crate::iir::BiquadFilterType::Peak,
                        10.0_f64.powf(filter[0]),
                        objective.srate,
                        filter[1],
                        filter[2],
                    )
                    .complex_response(frequency)
                    .norm()
                    .log10()
                        * 20.0
                })
                .sum();
            assert!(response_db <= 4.0 + 1e-8);
        }
    }

    #[test]
    fn scalar_ceiling_projection_preserves_active_gain_floor_and_fixed_boost() {
        let (mut objective, _, _, _, _) = scalar_fixture();
        objective.freqs = std::sync::Arc::new(Array1::from_iter(
            (0..=120).map(|index| 20.0 + 4.0 * f64::from(index)),
        ));
        objective.min_db = 2.0;
        objective.max_db = 4.0;
        let original = vec![100.0_f64.log10(), 0.8, 4.0, 200.0_f64.log10(), 0.8, 4.0];
        let lower = vec![20.0_f64.log10(), 0.5, 0.0, 20.0_f64.log10(), 0.5, 0.0];
        let repaired = project_scalar_ceiling(&original, &lower, &objective)
            .expect("active-gain floor admits a feasible composite response");
        assert!(repaired[2] >= 2.0 && repaired[5] >= 2.0);
        assert!(repaired[2] < 4.0 && repaired[5] < 4.0);
        assert_eq!(
            crate::constraints::viol_min_gain_from_xs(&repaired, objective.peq_model, 2.0),
            0.0
        );
        assert_eq!(
            super::super::super::compute::compute_ceiling_violation_into(
                &objective.freqs,
                &repaired,
                objective.srate,
                objective.peq_model,
                4.0,
            ),
            0.0
        );
        let mut fixed = lower;
        fixed[2] = original[2];
        objective.max_db = 5.0;
        let mixed = project_scalar_ceiling(&original, &fixed, &objective)
            .expect("one free boost can satisfy the ceiling with the other fixed");
        assert_eq!(mixed[2], original[2]);
        assert!(mixed[5] >= 2.0 && mixed[5] < original[5]);
        assert_eq!(&mixed[..2], &original[..2]);
        assert_eq!(&mixed[3..5], &original[3..5]);
        assert_eq!(
            super::super::super::compute::compute_ceiling_violation_into(
                &objective.freqs,
                &mixed,
                objective.srate,
                objective.peq_model,
                5.0,
            ),
            0.0
        );
        objective.max_db = 1.0;
        assert!(
            project_scalar_ceiling(&original, &fixed, &objective).is_err(),
            "an incompatible floor and fixed boost must refuse"
        );
    }

    #[test]
    fn dispatch_limits_are_remaining_global_and_stage_budgets() {
        let (objective, mut params, lower, upper, mut initial) = scalar_fixture();
        params.algo = "autoeq:cobra".to_owned();
        params.maxeval = 60;
        let root = OptimizerRunControl::new(NonZeroUsize::new(30).unwrap());

        let first_stage = root.with_stage_budget(NonZeroUsize::new(12).unwrap());
        assert_eq!(first_stage.remaining_evaluations(), 12);
        let first = optimize_filters_with_run_control_detailed(
            &mut initial,
            &lower,
            &upper,
            objective.clone(),
            &params,
            &first_stage,
        );
        assert!(first.result.is_ok(), "{:?}", first.result);
        assert_eq!(first.evidence.evaluation_limit, 12);
        assert_eq!(first.evidence.evaluation_count, Some(12));
        assert_eq!(first.stage_snapshot.unwrap().evaluations_started, 12);
        assert_eq!(first.snapshot.evaluations_started, 12);

        params.algo = "autoeq:cobyla".to_owned();
        let second_stage = root.with_stage_budget(NonZeroUsize::new(25).unwrap());
        assert_eq!(second_stage.effective_evaluation_limit(), 18);
        let second = optimize_filters_with_run_control_and_algo_override_detailed(
            &mut initial,
            &lower,
            &upper,
            objective,
            &params,
            Some("autoeq:cobra"),
            None,
            &second_stage,
        );
        assert!(second.result.is_ok(), "{:?}", second.result);
        assert_eq!(second.evidence.algorithm, "autoeq:cobra");
        assert_eq!(second.evidence.evaluation_limit, 18);
        assert_eq!(second.evidence.evaluation_count, Some(18));
        assert_eq!(second.stage_snapshot.unwrap().evaluations_started, 18);
        assert_eq!(second.snapshot.evaluations_started, 30);
        assert_eq!(second.snapshot.evaluation_budget, 30);
    }

    #[test]
    fn stage_preflight_uses_effective_cap_and_refuses_before_scoring() {
        let (objective, mut params, lower, upper, mut initial) = scalar_fixture();
        params.algo = "autoeq:de".to_owned();
        params.population = 6;
        let root = OptimizerRunControl::new(NonZeroUsize::new(20).unwrap());
        let stage = root.with_stage_budget(NonZeroUsize::new(1).unwrap());

        let run = optimize_filters_with_run_control_detailed(
            &mut initial,
            &lower,
            &upper,
            objective,
            &params,
            &stage,
        );

        let OptimizerDispatchOutcome::NotStartedBudgetRefusal(refusal) = run.dispatch else {
            panic!(
                "expected stage-budget preflight refusal, got {:?}",
                run.dispatch
            );
        };
        assert_eq!(refusal.requested_evaluations, 1);
        assert!(refusal.required_evaluations > 1);
        assert_eq!(run.snapshot.evaluations_started, 0);
        assert_eq!(run.stage_snapshot.unwrap().evaluations_started, 0);
        assert_eq!(run.evidence.evaluation_count, Some(0));
        assert_eq!(run.evidence.evaluation_limit, 1);
    }

    #[test]
    fn callbackless_backend_refuses_observer_without_scoring() {
        let (objective, mut params, lower, upper, mut initial) = scalar_fixture();
        params.algo = "autoeq:cobyla".to_owned();
        let control = OptimizerRunControl::new(NonZeroUsize::new(20).unwrap());
        let callback: OptimProgressCallback =
            Box::new(|_, _, _| crate::de::CallbackAction::Continue);

        let run = optimize_filters_with_run_control_and_algo_override_detailed(
            &mut initial,
            &lower,
            &upper,
            objective,
            &params,
            None,
            Some(callback),
            &control,
        );

        assert_eq!(
            run.dispatch,
            OptimizerDispatchOutcome::NotStartedCallbackUnsupported
        );
        assert_eq!(run.snapshot.evaluations_started, 0);
        assert_eq!(run.snapshot.validation_evaluations_started, 0);
    }

    #[test]
    fn bo_callback_capability_tracks_actual_objective_mode() {
        let (objective, mut params, _, _, _) = scalar_fixture();
        let backend = super::super::super::registry::resolve("autoeq:bo").unwrap();
        params.bo_ehvi = true;
        assert!(backend.supports_iteration_callback(&params, &objective));
        let mut multi = objective.clone();
        multi.multi_objective = Some(super::super::super::types::MultiObjectiveData {
            objectives: vec![objective.clone(), objective],
            strategy: crate::roomeq::MultiMeasurementStrategy::WeightedSum,
            weights: vec![0.5, 0.5],
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        assert!(!backend.supports_iteration_callback(&params, &multi));
        params.bo_ehvi = false;
        assert!(backend.supports_iteration_callback(&params, &multi));
    }

    #[test]
    fn bo_ehvi_observer_refuses_all_entry_points_before_scoring() {
        let (mut objective, mut params, lower, upper, mut initial) = scalar_fixture();
        params.algo = "autoeq:bo".into();
        params.bo_ehvi = true;
        objective.multi_objective = Some(super::super::super::types::MultiObjectiveData {
            objectives: vec![objective.clone(), objective.clone()],
            strategy: crate::roomeq::MultiMeasurementStrategy::WeightedSum,
            weights: vec![0.5, 0.5],
            variance_lambda: 0.0,
            uncertainty_cvar_alpha: None,
        });
        let control = OptimizerRunControl::new(NonZeroUsize::new(60).unwrap());
        let before = initial.clone();
        let observer = || -> OptimProgressCallback {
            Box::new(|_, _, _| panic!("unsupported EHVI observer must not run"))
        };
        let run = optimize_filters_with_run_control_and_algo_override_detailed(
            &mut initial,
            &lower,
            &upper,
            objective.clone(),
            &params,
            None,
            Some(observer()),
            &control,
        );
        assert_eq!(
            run.dispatch,
            OptimizerDispatchOutcome::NotStartedCallbackUnsupported
        );
        let error = optimize_filters_with_callback(
            &mut initial,
            &lower,
            &upper,
            objective.clone().with_run_control(control.clone()),
            &params,
            observer(),
        )
        .unwrap_err();
        assert!(
            error
                .0
                .contains("cannot provide requested optimizer progress callbacks")
        );
        let backend = super::super::super::registry::resolve("autoeq:bo").unwrap();
        let error = backend
            .optimize(
                &mut initial,
                &lower,
                &upper,
                objective.with_run_control(control.clone()),
                &params,
                Some(observer()),
            )
            .unwrap_err();
        assert!(
            error
                .0
                .contains("cannot provide requested optimizer progress callbacks")
        );
        assert_eq!(initial, before);
        let snapshot = control.snapshot();
        assert_eq!(snapshot.evaluations_started, 0);
        assert_eq!(snapshot.validation_evaluations_started, 0);
    }

    #[test]
    fn observer_stop_latches_cancel_and_skips_finalization_scores() {
        let (objective, mut params, lower, upper, mut initial) = scalar_fixture();
        params.algo = "autoeq:cobra".to_owned();
        params.maxeval = 30;
        let control = OptimizerRunControl::new(NonZeroUsize::new(30).unwrap());
        let callback: OptimProgressCallback = Box::new(|_, _, _| crate::de::CallbackAction::Stop);

        let run = optimize_filters_with_run_control_and_algo_override_detailed(
            &mut initial,
            &lower,
            &upper,
            objective,
            &params,
            None,
            Some(callback),
            &control,
        );

        assert!(run.snapshot.cancellation_requested);
        assert_eq!(run.snapshot.validation_evaluations_started, 0);
        assert_eq!(run.evidence.termination, OptimizerTermination::UserStopped);
        assert!(run.snapshot.evaluations_started > 0);
        assert_eq!(run.dispatch, OptimizerDispatchOutcome::BackendInvoked);
    }

    #[test]
    fn prelatched_stop_returns_before_backend_and_finalization_scoring() {
        let (objective, mut params, lower, upper, mut initial) = scalar_fixture();
        params.algo = "autoeq:cobra".to_owned();
        let control = OptimizerRunControl::new(NonZeroUsize::new(20).unwrap());
        control.request_cancel();

        let run = optimize_filters_with_run_control_detailed(
            &mut initial,
            &lower,
            &upper,
            objective,
            &params,
            &control,
        );

        assert_eq!(run.dispatch, OptimizerDispatchOutcome::NotStartedRunStopped);
        assert!(run.result.is_err());
        assert_eq!(run.evidence.termination, OptimizerTermination::UserStopped);
        assert_eq!(run.evidence.evaluation_count, Some(0));
        assert_eq!(run.snapshot.evaluations_started, 0);
        assert_eq!(run.snapshot.validation_evaluations_started, 0);
    }

    #[test]
    fn finalized_bound_projection_reports_the_returned_parameters_loss() {
        let (objective, params, mut lower, upper, mut candidate) = scalar_fixture();
        lower[2] = -4.2;
        candidate[2] = -4.2000000001;
        let (_, reported_loss) = finalize_dispatch_winner(
            "captured-roundoff",
            &mut candidate,
            &lower,
            &upper,
            &objective,
            &params,
            Ok((String::from("captured"), 0.0)),
        )
        .expect("roundoff is projected to an exact feasible control");
        assert_eq!(candidate[2], lower[2]);
        assert_eq!(
            reported_loss,
            super::super::super::compute::compute_fitness_penalties_ref(&candidate, &objective),
            "reported loss must describe the exact returned controls"
        );
    }

    #[test]
    fn epsilon_overshoot_clamps_to_the_bound() {
        // Regression: a finalized gain of 0.7000000000000002 against an
        // upper bound of 0.7 refused an otherwise usable candidate.
        let mut params = vec![0.7000000000000002, -4.200000000000001, 100.0];
        let lower = vec![-4.2, -4.2, 20.0];
        let upper = vec![0.7, 0.7, 20_000.0];
        assert!(super::super::helpers::clamp_epsilon_overshoot(
            &mut params,
            &lower,
            &upper
        ));
        assert_eq!(params, vec![0.7, -4.2, 100.0]);
    }

    #[test]
    fn real_overshoot_and_nonfinite_stay_untouched() {
        let mut params = vec![0.71, f64::NAN, 19.0];
        let lower = vec![-4.2, -4.2, 20.0];
        let upper = vec![0.7, 0.7, 20_000.0];
        assert!(!super::super::helpers::clamp_epsilon_overshoot(
            &mut params,
            &lower,
            &upper
        ));
        assert_eq!(params[0], 0.71);
        assert!(params[1].is_nan());
        assert_eq!(params[2], 19.0);
    }
}
