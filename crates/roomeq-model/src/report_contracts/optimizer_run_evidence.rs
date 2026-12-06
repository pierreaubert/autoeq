
use super::helpers::default_true;
use super::types::OptimizerConfidence;
use super::types::OptimizerRestartEvidence;
use super::types::OptimizerTermination;
pub use autoeq_core::optim_types::{
    InputNormalizationEvidence, MultiInputNormalizationEvidence, ParetoDispatchReport,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[cfg(test)]
pub(super) mod pareto_dispatch_report_tests {

    use super::super::{
        ParetoCandidateEvidence, ParetoCrowdingDistance, ParetoDispatchReport,
        ParetoSelectionEvidence, SelectionSensitivity,
    };

    fn report() -> ParetoDispatchReport {
        ParetoDispatchReport {
            schema: "roomeq.pareto_dispatch/v1".to_string(),
            backend: "autoeq:nsga2".to_string(),
            submitted_count: 3,
            refused_source_indices: vec![1],
            candidates: vec![
                ParetoCandidateEvidence {
                    source_index: 0,
                    search_parameters: vec![0.2, 0.4],
                    search_objectives: vec![3.0, 1.5],
                    validated_parameters: vec![0.2, 0.4],
                    validated_objectives: vec![3.0, 1.5],
                    rank: Some(0),
                    crowding_distance: Some(ParetoCrowdingDistance::Finite(0.5)),
                    scalar_loss: Some(3.0),
                },
                ParetoCandidateEvidence {
                    source_index: 2,
                    search_parameters: vec![0.7, 0.1],
                    search_objectives: vec![1.0, 2.0],
                    validated_parameters: vec![0.7, 0.1],
                    validated_objectives: vec![1.0, 2.0],
                    rank: Some(0),
                    crowding_distance: Some(ParetoCrowdingDistance::Unbounded),
                    scalar_loss: Some(2.0),
                },
            ],
            selection: ParetoSelectionEvidence {
                rule: "normalized_compromise".to_string(),
                weights: vec![0.5, 0.5],
                ideal: vec![1.0, 1.5],
                nadir: vec![3.0, 2.0],
                selected_candidate_index: 1,
                selected_source_index: 2,
                scalar_baseline_rule: Some("configured_scalar:minimax".to_string()),
                scalar_best_source_index: Some(2),
                scalar_best_loss: Some(2.0),
                objective_units: vec!["dB".to_string(), "scalar loss units".to_string()],
                sensitivity: Some(SelectionSensitivity {
                    runner_up_candidate_index: 0,
                    runner_up_source_index: 0,
                    margin: 0.25,
                    weight_flip_radius: Some(0.05),
                }),
            },
            returned_parameters: vec![0.7, 0.1],
            search_evaluations: Some(64),
            generations: Some(4),
        }
    }

    #[test]
    fn pareto_report_validates_and_roundtrips_tagged_unbounded_distance() {
        let report = report();
        report.validate().unwrap();
        let json = serde_json::to_string(&report).unwrap();
        assert!(json.contains(r#""kind":"unbounded""#));
        assert!(!json.contains("Infinity"));
        let decoded: ParetoDispatchReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, report);
        decoded.validate().unwrap();
    }

    #[test]
    fn pareto_report_rejects_return_mismatch_and_non_finite_values() {
        let mut mismatched = report();
        mismatched.returned_parameters[0] = 0.8;
        assert!(
            mismatched
                .validate()
                .unwrap_err()
                .contains("does not match returned parameters")
        );

        let mut non_finite = report();
        non_finite.candidates[0].validated_objectives[0] = f64::NAN;
        assert!(
            non_finite
                .validate()
                .unwrap_err()
                .contains("malformed or non-finite")
        );
    }

    #[test]
    fn pareto_report_rejects_impossible_selection_policy_values() {
        let mut negative_crowding = report();
        negative_crowding.candidates[0].crowding_distance =
            Some(ParetoCrowdingDistance::Finite(-0.1));
        assert!(
            negative_crowding
                .validate()
                .unwrap_err()
                .contains("malformed or non-finite")
        );

        let mut negative_weight = report();
        negative_weight.selection.weights = vec![-0.5, 1.5];
        assert!(
            negative_weight
                .validate()
                .unwrap_err()
                .contains("selection frame")
        );

        let mut zero_weights = report();
        zero_weights.selection.weights = vec![0.0, 0.0];
        assert!(
            zero_weights
                .validate()
                .unwrap_err()
                .contains("selection frame")
        );

        let mut blank_rule = report();
        blank_rule.selection.rule = "  ".to_string();
        assert!(
            blank_rule
                .validate()
                .unwrap_err()
                .contains("selection frame")
        );

        let mut non_minimum_scalar = report();
        non_minimum_scalar.selection.scalar_best_source_index = Some(0);
        non_minimum_scalar.selection.scalar_best_loss = Some(3.0);
        assert!(
            non_minimum_scalar
                .validate()
                .unwrap_err()
                .contains("does not select the minimum")
        );
    }

    #[test]
    fn legacy_optimizer_evidence_defaults_to_no_pareto_report() {
        let value = serde_json::json!({
            "algorithm": "autoeq:cobyla",
            "termination": "converged",
            "converged": true,
            "best_effort": false,
            "status": "done",
            "evaluation_limit": 10,
            "max_constraint_violation": 0.0,
            "confidence": "high"
        });
        let evidence: super::super::optimizer_run_evidence::OptimizerRunEvidence =
            serde_json::from_value(value).unwrap();
        assert!(evidence.pareto_report.is_none());
        assert!(
            serde_json::to_value(evidence)
                .unwrap()
                .get("pareto_report")
                .is_none()
        );
    }
}

///
/// Structured evidence for one optimizer invocation.
///
/// Backends retain their historical tuple API, but callers should use this
/// type for production acceptance. In particular, an `Ok` tuple containing
/// "not converged" is classified as best-effort rather than success.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizerRunEvidence {
    /// Per-objective conditioning; objective indices are not authenticated seat identities.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multi_input_normalization: Option<MultiInputNormalizationEvidence>,
    /// Absent means conditioning was not recorded by this producer, not zero gain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_normalization: Option<InputNormalizationEvidence>,
    pub algorithm: String,
    pub termination: OptimizerTermination,
    pub converged: bool,
    pub best_effort: bool,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation_count: Option<usize>,
    pub evaluation_limit: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub max_constraint_violation: f64,
    pub confidence: OptimizerConfidence,
    /// Whether this invocation supplied the parameters used in the emitted
    /// result. Attempts superseded by a better pass/refinement remain in the
    /// report but are not production-acceptance inputs.
    #[serde(default = "default_true")]
    pub selected_for_output: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub restart_history: Vec<OptimizerRestartEvidence>,
    /// Pareto selection evidence from this invocation, when the backend emitted it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pareto_report: Option<ParetoDispatchReport>,
}

impl OptimizerRunEvidence {
    /// Whether the reported objective and recorded bound checks retain a valid candidate.
    ///
    /// This does not imply convergence, deployment acceptance, or that a stop
    /// request did not occur.
    pub fn has_valid_candidate(&self) -> bool {
        self.objective.is_some_and(f64::is_finite)
            && self.max_constraint_violation.is_finite()
            && self.max_constraint_violation <= 1e-9
    }
}
