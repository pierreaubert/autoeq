
use super::helpers::median_accepted_seed;
use super::helpers::seed_distribution;
use super::helpers::total_optimizer_evaluations;
use super::qa::finish_selected_seed;
use super::qa::qa_seed_values;
use super::select::select_median_seed;
use super::select::select_median_seed_recording;
use roomeq_model::RoomOptimizerEvidence;
use roomeq_model::{CorrectionDecision, QaSeedDistribution, RoomConfig, StageOutcome, StageStatus};

use super::*;
use std::collections::HashMap;

fn seed_fixture(post_score: f64) -> RoomOptimizationResult {
    RoomOptimizationResult {
        finalized_decisions: None,
        channels: HashMap::new(),
        channel_results: HashMap::new(),
        deployed_source_curves: HashMap::new(),
        combined_pre_score: 2.0,
        combined_post_score: post_score,
        metadata: serde_json::from_value(serde_json::json!({
            "pre_score": 2.0, "post_score": 1.0, "algorithm": "injected",
            "iterations": 0, "timestamp": "test"
        }))
        .unwrap(),
    }
}

fn evidence_with_counts(counts: &[Option<usize>]) -> RoomOptimizerEvidence {
    let runs: Vec<_> = counts
        .iter()
        .map(|count| {
            serde_json::json!({
                "algorithm": "injected", "termination": "converged",
                "converged": true, "best_effort": false, "status": "ok",
                "evaluation_count": count, "evaluation_limit": 100,
                "max_constraint_violation": 0.0, "confidence": "high",
            })
        })
        .collect();
    serde_json::from_value(serde_json::json!({
        "policy_version": "test", "confidence": "high",
        "runs_by_channel": {"L": runs},
    }))
    .unwrap()
}

#[test]
fn seed_outcomes_record_elapsed_and_evaluation_totals() {
    // Complete counts sum across channels/runs.
    assert_eq!(
        total_optimizer_evaluations(Some(&evidence_with_counts(&[Some(120), Some(30)]))),
        Some(150)
    );
    // One unrecorded count makes the total unknown, not partial.
    assert_eq!(
        total_optimizer_evaluations(Some(&evidence_with_counts(&[Some(120), None]))),
        None
    );
    assert_eq!(total_optimizer_evaluations(None), None);

    // The seed-selection loop stamps elapsed time on every outcome.
    let config = RoomConfig::default();
    let (_, scores) =
        super::select_median_seed_recording(&config, |_| Ok(seed_fixture(1.0)), |_| Ok(()))
            .unwrap();
    assert_eq!(scores.len(), 5);
    assert!(
        scores
            .iter()
            .all(|outcome| outcome.elapsed_millis.is_some())
    );
    assert!(
        scores
            .iter()
            .all(|outcome| outcome.optimizer_evaluations.is_none()),
        "fixture carries no optimizer evidence, so totals stay unknown"
    );
}

#[test]
fn selected_seed_metadata_keeps_final_payload_binding() {
    use roomeq_engine::room_result::FinalizedDecisions;
    use roomeq_workflow::final_ledger::{ReconciliationEvents, finalize_output_ledger};

    let mut selected = seed_fixture(1.5);
    let mut output = selected.to_dsp_chain_output();
    finalize_output_ledger(&mut output, &[], &ReconciliationEvents::default()).unwrap();
    let evidence = roomeq_model::quality::graph_acceptance_evidence(&output, 48_000.0).unwrap();
    output
        .correction_decisions
        .as_mut()
        .unwrap()
        .acceptance_evidence = Some(evidence);
    selected.finalized_decisions = Some(FinalizedDecisions::from_output(&output).unwrap());
    let config = RoomConfig::default();
    let (_, scores) =
        super::select_median_seed_recording(&config, |_| Ok(seed_fixture(1.0)), |_| Ok(()))
            .unwrap();

    let result =
        super::finish_selected_seed(&config, 42, &scores, Ok(selected), |_| Ok(())).unwrap();
    assert!(result.metadata.qa_seed_distribution.is_some());
    let delivered = result.to_dsp_chain_output();
    assert!(FinalizedDecisions::from_output(&delivered).is_ok());
    assert!(
        delivered
            .correction_decisions
            .as_ref()
            .unwrap()
            .payload_binding
            .is_some()
    );
}

#[test]
fn stale_selected_seed_cannot_emit_completion_record() {
    use roomeq_engine::room_result::FinalizedDecisions;
    use roomeq_workflow::final_ledger::{ReconciliationEvents, finalize_output_ledger};

    let mut selected = seed_fixture(1.5);
    let mut output = selected.to_dsp_chain_output();
    finalize_output_ledger(&mut output, &[], &ReconciliationEvents::default()).unwrap();
    selected.finalized_decisions = Some(FinalizedDecisions::from_output(&output).unwrap());
    selected.metadata.iterations += 1;
    let mut records = Vec::new();
    let result =
        super::finish_selected_seed(&RoomConfig::default(), 42, &[], Ok(selected), |record| {
            records.push(record.clone());
            Ok(())
        });
    assert!(result.is_err());
    assert!(records.is_empty());
}

#[test]
fn seed_errors_preserve_all_attempts_and_fail_the_population() {
    for error_count in [0, 1, 5] {
        let config = RoomConfig::default();
        let mut attempted = Vec::new();
        let mut records = Vec::new();
        let result = select_median_seed_recording(
            &config,
            |seeded| {
                let seed = seeded.optimizer.seed.unwrap();
                attempted.push(seed);
                if attempted.len() <= error_count {
                    anyhow::bail!("injected seed {seed} failure");
                }
                Ok(seed_fixture(1.0))
            },
            |record| {
                records.push(record.clone());
                Ok(())
            },
        );
        assert_eq!(attempted, qa_seed_values(&config));
        assert_eq!(result.is_err(), error_count != 0);
        if error_count == 0 {
            assert!(records.is_empty());
            continue;
        }
        let message = result.err().unwrap().to_string();
        for seed in attempted.iter().take(error_count) {
            assert!(message.contains(&format!("seed {seed}: injected seed {seed} failure")));
        }
        for seed in attempted.iter().skip(error_count) {
            assert!(!message.contains(&format!("seed {seed}:")));
        }
        assert_eq!(records.len(), 1);
        let record = &records[0];
        assert_eq!(record["status"], "failed");
        assert_eq!(record["errors"].as_array().unwrap().len(), error_count);
        assert_eq!(
            record["outcomes"].as_array().unwrap().len(),
            5 - error_count
        );
        assert_eq!(record["safe_output_rate"], 0.0);
        assert_eq!(record["accepted_useful_rate"], 0.0);
        assert_eq!(record["final_artifact_delivered"], false);
        assert!(record["selected_seed"].is_null());
    }
}

#[test]
fn identical_seed_errors_skip_the_remaining_seeds() {
    let mut attempted = Vec::new();
    let mut records = Vec::new();
    let error = select_median_seed_recording(
        &RoomConfig::default(),
        |seeded| {
            attempted.push(seeded.optimizer.seed.unwrap());
            anyhow::bail!("injected deterministic configuration failure");
        },
        |record| {
            records.push(record.clone());
            Ok(())
        },
    )
    .unwrap_err();
    assert_eq!(attempted.len(), 2);
    let message = error.to_string();
    assert!(message.contains("2 of 5 QA seeds failed"));
    assert!(message.contains("remaining seeds skipped after identical deterministic failure"));
    assert_eq!(records.len(), 1);
    assert_eq!(records[0]["errors"].as_array().unwrap().len(), 2);
    assert_eq!(records[0]["outcomes"].as_array().unwrap().len(), 0);
    assert_eq!(records[0]["final_artifact_delivered"], false);
}

#[test]
fn nonfinite_seed_preserves_failure_evidence_and_runs_remaining_seeds() {
    let mut attempted = 0;
    let mut records = Vec::new();
    let result = select_median_seed_recording(
        &RoomConfig::default(),
        |_| {
            attempted += 1;
            Ok(seed_fixture(if attempted == 1 { f64::NAN } else { 1.0 }))
        },
        |record| {
            records.push(record.clone());
            Ok(())
        },
    );
    assert!(result.is_err());
    assert_eq!(attempted, 5);
    assert_eq!(
        records[0]["errors"][0]["error"],
        "non-finite pre/post score"
    );
    assert_eq!(records[0]["outcomes"].as_array().unwrap().len(), 4);
    assert!(records[0]["errors"][0].get("optimizer_evidence").is_some());
}

#[test]
fn seed_failure_artifact_errors_cannot_be_reported_as_success() {
    let error = select_median_seed_recording(
        &RoomConfig::default(),
        |_| anyhow::bail!("injected optimizer failure"),
        |_| anyhow::bail!("injected evidence write failure"),
    )
    .unwrap_err();
    assert!(error.to_string().contains("evidence write failure"));
}

#[test]
fn selected_seed_completion_retains_context_and_independent_rerun_verdict() {
    let config = RoomConfig::default();
    let (selected, mut outcomes) = select_median_seed_recording(
        &config,
        |_| Ok(seed_fixture(1.0)),
        |_| panic!("no seed failed"),
    )
    .unwrap();
    for outcome in &mut outcomes {
        outcome.safe_output = true;
        outcome.accepted_useful = true;
    }
    let mut records = Vec::new();
    let result = finish_selected_seed(
        &config,
        selected,
        &outcomes,
        Ok(seed_fixture(1.5)),
        |record| {
            records.push(record.clone());
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(records.len(), 1);
    let record = &records[0];
    assert_eq!(record["status"], "completed");
    assert_eq!(
        record["optimizer"],
        serde_json::to_value(&config.optimizer).unwrap()
    );
    assert_eq!(
        record["requested_seeds"],
        serde_json::json!(qa_seed_values(&config))
    );
    assert_eq!(record["rate_scope"], "five_seed_selection_population");
    assert_eq!(
        record["safe_output_scope"],
        "correction_policy_acceptance_not_electrical_or_native_safety"
    );
    assert_eq!(record["final_artifact_delivered"], true);
    assert_eq!(record["seed_distribution"]["accepted_useful_rate"], 1.0);
    // A successful rerun is not inferred to be accepted from selection rates.
    assert!(record["final_artifact"]["acceptance"].is_null());
    assert_eq!(record["final_artifact"]["post_score"], 1.5);
    assert_eq!(record["final_artifact"]["seed"], selected);
    assert_eq!(
        result.metadata.qa_seed_distribution.unwrap().outcomes,
        outcomes
    );
    let error = finish_selected_seed(&config, selected, &outcomes, Ok(seed_fixture(1.5)), |_| {
        anyhow::bail!("injected completion evidence write failure")
    })
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("completion evidence write failure")
    );
}

#[test]
fn selected_seed_artifact_failure_retains_population_without_claiming_delivery() {
    let config = RoomConfig::default();
    let (selected, mut outcomes) = select_median_seed_recording(
        &config,
        |_| Ok(seed_fixture(1.0)),
        |_| panic!("no seed failed"),
    )
    .unwrap();
    // Even a fully useful selection population does not prove the final
    // rerun successfully emitted its artifacts.
    for outcome in &mut outcomes {
        outcome.safe_output = true;
        outcome.accepted_useful = true;
    }
    let mut records = Vec::new();
    let result = finish_selected_seed(
        &config,
        selected,
        &outcomes,
        Err(anyhow::anyhow!("sidecar write failed")),
        |record| {
            records.push(record.clone());
            Ok(())
        },
    );
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("sidecar write failed")
    );
    assert_eq!(records.len(), 1);
    let record = &records[0];
    assert_eq!(record["phase"], "selected_artifact_run");
    assert_eq!(record["selected_seed"], selected);
    assert_eq!(record["outcomes"].as_array().unwrap().len(), 5);
    assert_eq!(record["safe_output_rate"], 1.0);
    assert_eq!(record["accepted_useful_rate"], 1.0);
    assert_eq!(record["rate_scope"], "five_seed_selection_population");
    assert_eq!(record["final_artifact_delivered"], false);
}

#[test]
fn selected_seed_nonfinite_rerun_is_a_recorded_failure() {
    let mut records = Vec::new();
    let result = finish_selected_seed(
        &RoomConfig::default(),
        42,
        &[],
        Ok(seed_fixture(f64::INFINITY)),
        |record| {
            records.push(record.clone());
            Ok(())
        },
    );
    assert!(result.unwrap_err().to_string().contains("non-finite"));
    assert_eq!(records[0]["status"], "failed");
    assert_eq!(records[0]["phase"], "selected_artifact_run");
    assert_eq!(records[0]["final_artifact_delivered"], false);
}

#[test]
fn identical_selected_scores_do_not_hide_seed_reliability() {
    for accepted_count in [0, 1, 5] {
        let curve = |spl: Vec<f64>| roomeq_model::Curve {
            freq: vec![20.0, 100.0, 1000.0, 20_000.0].into(),
            spl: spl.into(),
            ..Default::default()
        };
        let mut index = 0;
        let (selected, outcomes) = select_median_seed(&RoomConfig::default(), 48_000.0, |_| {
            let accepted = index < accepted_count;
            index += 1;
            let mut acceptance = roomeq_model::quality::evaluate_correction_acceptance(
                &curve(vec![0.0, 6.0, 0.0, 0.0]),
                &curve(vec![0.0; 4]),
                &curve(vec![0.0; 4]),
                None,
                roomeq_model::CorrectionAcceptancePolicy::CorrectableFixture,
            )
            .unwrap();
            acceptance.accepted = accepted;
            if !accepted {
                acceptance.decision = CorrectionDecision::RevertedStage;
                acceptance.violations.push("injected_regression".into());
                acceptance.reverted_stages.push("primary_correction".into());
                acceptance.refresh_outcome();
            }
            let mut metadata: roomeq_model::OptimizationMetadata =
                serde_json::from_value(serde_json::json!({"pre_score": 2.0, "post_score": 1.0,
                        "algorithm": "injected", "iterations": 1, "timestamp": "test"}))
                .unwrap();
            metadata.correction_acceptance = Some(acceptance);
            metadata.stage_outcomes = vec![StageOutcome {
                stage: "injected_final_outcome".into(),
                status: if accepted {
                    StageStatus::Applied
                } else {
                    StageStatus::Degraded
                },
                checks: vec![],
                advisories: if accepted {
                    vec![]
                } else {
                    vec!["regression_reverted".into()]
                },
            }];
            Ok(RoomOptimizationResult {
                finalized_decisions: None,
                channels: HashMap::new(),
                channel_results: HashMap::new(),
                deployed_source_curves: HashMap::new(),
                combined_pre_score: 2.0,
                combined_post_score: 1.0,
                metadata,
            })
        })
        .unwrap();
        let report = seed_distribution(selected, &outcomes);
        assert_eq!(report.accepted_useful_rate, accepted_count as f64 / 5.0);
        assert_eq!(report.safe_output_rate, accepted_count as f64 / 5.0);
        assert_eq!(report.post_score_spread, 0.0);
        assert_eq!(report.outcomes.len(), 5);
        let serialized = serde_json::to_string(&report).unwrap();
        let restored: QaSeedDistribution = serde_json::from_str(&serialized).unwrap();
        assert_eq!(report, restored);
        assert_eq!(
            restored
                .outcomes
                .iter()
                .filter(|o| o.stage_outcomes[0]
                    .advisories
                    .contains(&"regression_reverted".to_string()))
                .count(),
            5 - accepted_count as usize
        );
    }
}

#[test]
fn missing_acceptance_is_not_safe_output_evidence() {
    let (selected, outcomes) = select_median_seed(&RoomConfig::default(), 48_000.0, |_| {
        let metadata = serde_json::from_value(serde_json::json!({
            "pre_score": 1.0, "post_score": 1.0, "algorithm": "fixture",
            "iterations": 0, "timestamp": "test"
        }))
        .unwrap();
        Ok(RoomOptimizationResult {
            finalized_decisions: None,
            channels: HashMap::new(),
            channel_results: HashMap::new(),
            deployed_source_curves: HashMap::new(),
            combined_pre_score: 1.0,
            combined_post_score: 1.0,
            metadata,
        })
    })
    .unwrap();
    let distribution = seed_distribution(selected, &outcomes);
    assert_eq!(distribution.safe_output_rate, 0.0);
    assert_eq!(distribution.accepted_useful_rate, 0.0);
    assert!(outcomes.iter().all(|outcome| outcome.acceptance.is_none()));
}

#[test]
fn median_seed_prefers_runtime_accepted_candidates() {
    let scores = [
        (1, 1.0, false),
        (2, 2.0, true),
        (3, 3.0, false),
        (4, 4.0, true),
        (5, 5.0, false),
    ];
    assert_eq!(median_accepted_seed(&scores), 4);
}

#[test]
fn median_seed_falls_back_to_all_candidates_when_every_run_reverts() {
    let scores = [
        (1, 1.0, false),
        (2, 2.0, false),
        (3, 3.0, false),
        (4, 4.0, false),
        (5, 5.0, false),
    ];
    assert_eq!(median_accepted_seed(&scores), 3);
}
