
#[cfg(test)]
pub(super) mod comparison_metric_tests {
    use super::super::{
        benchmark_manifest::benchmark_manifest, helpers::refresh_evidence_from_final_control,
        types::ObjectiveMetric, types::delivered_decision, types::worst_metric,
    };
    use autoeq_optim::optim::run_control::OptimizerRunControl;
    use autoeq_optim::optim::{OptimizerRunEvidence, OptimizerTermination};
    use std::num::NonZeroUsize;

    fn metric(final_loss: Option<f64>) -> ObjectiveMetric {
        ObjectiveMetric {
            measurement_id: "test".to_string(),
            baseline_loss: Some(1.0),
            final_loss,
        }
    }

    #[test]
    fn checked_in_manifest_resolves_legacy_budget_unchanged() {
        let manifest = benchmark_manifest().expect("checked-in manifest");
        assert!(manifest.search_budget.is_none());
        let resolved = manifest.resolved_search_budget(42).expect("resolves");
        assert_eq!(resolved.policy.search_evaluations.get(), 128);
        assert_eq!(resolved.policy.latency_budget_ms, Some(10_000));
        assert_eq!(resolved.resolved_seed, Some(42));
        assert_eq!(
            format!("{:?}", resolved.policy.scope),
            "Pass",
            "per-cell scope"
        );
        // An explicit policy in a synthetic manifest wins over legacy fields.
        let mut synthetic = manifest.clone();
        synthetic.search_budget = Some(
            autoeq_core::optim_types::SearchBudgetPolicy::from_legacy(
                autoeq_core::optim_types::SearchBudgetScope::Pass,
                512,
                0.0,
                0.0,
                Some(7),
            )
            .expect("nonzero"),
        );
        let resolved = synthetic.resolved_search_budget(42).expect("resolves");
        assert_eq!(resolved.policy.search_evaluations.get(), 512);
        assert_eq!(resolved.resolved_seed, Some(7));
    }

    #[test]
    fn delivered_decision_separates_delivery_improvement_and_timeouts() {
        use super::super::types::DeliveredDecision::*;
        // Feasible and better than baseline: a useful correction.
        assert_eq!(
            delivered_decision(true, false, false, false, true, Some(3.0), Some(2.0)),
            AcceptedImprovement
        );
        // Feasible but no better: delivered, not useful.
        assert_eq!(
            delivered_decision(true, false, false, false, true, Some(3.0), Some(3.0)),
            AcceptedNoImprovement
        );
        // A timed-out feasible incumbent is not convergence.
        assert_eq!(
            delivered_decision(true, true, false, true, true, Some(3.0), Some(2.0)),
            TimedOutWithIncumbent
        );
        assert_eq!(
            delivered_decision(false, true, false, true, false, None, None),
            TimedOutNoCandidate
        );
        assert_eq!(
            delivered_decision(false, false, false, true, false, None, None),
            Refused
        );
        assert_eq!(
            delivered_decision(false, false, false, false, false, None, None),
            Infeasible
        );
        assert_eq!(
            delivered_decision(true, false, false, false, false, None, None),
            AcceptedComparisonUnavailable
        );
    }

    #[test]
    fn worst_metric_requires_every_selected_score_to_be_finite() {
        let complete = [metric(Some(1.5)), metric(Some(2.0))];
        assert_eq!(worst_metric(&complete, |row| row.final_loss), Some(2.0));

        let missing_and_non_finite = [metric(Some(0.1)), metric(None), metric(Some(f64::NAN))];
        assert_eq!(
            worst_metric(&missing_and_non_finite, |row| row.final_loss),
            None
        );
    }

    #[test]
    fn final_snapshot_captures_deadline_latched_after_optimizer_return() {
        let control = OptimizerRunControl::new(NonZeroUsize::new(2).unwrap());
        let optimizer_return_snapshot = control.snapshot();
        assert!(!optimizer_return_snapshot.deadline_reached);

        let mut evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok(("legacy backend status".into(), 0.25)),
            &[0.5],
            &[0.0],
            &[1.0],
            2,
            Some(7),
        );
        control.request_deadline();
        let final_snapshot = refresh_evidence_from_final_control(&mut evidence, &control);

        assert!(final_snapshot.deadline_reached);
        assert_eq!(evidence.termination, OptimizerTermination::TimedOut);
        assert!(evidence.has_valid_candidate());
    }

    #[test]
    fn final_snapshot_preserves_simultaneous_cancel_and_deadline_flags() {
        let control = OptimizerRunControl::new(NonZeroUsize::new(2).unwrap());
        let mut evidence = OptimizerRunEvidence::from_backend_result(
            "autoeq:de",
            Ok(("legacy backend status".into(), 0.25)),
            &[0.5],
            &[0.0],
            &[1.0],
            2,
            Some(7),
        );
        control.request_deadline();
        control.request_cancel();
        let final_snapshot = refresh_evidence_from_final_control(&mut evidence, &control);

        assert!(final_snapshot.deadline_reached);
        assert!(final_snapshot.cancellation_requested);
        assert_eq!(evidence.termination, OptimizerTermination::UserStopped);
        assert!(evidence.has_valid_candidate());
    }
}
