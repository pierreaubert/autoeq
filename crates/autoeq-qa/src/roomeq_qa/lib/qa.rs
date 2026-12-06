
use super::helpers::QA_SEED_OFFSETS;
use super::helpers::seed_distribution;
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::{QaSeedOutcome, RoomConfig, StageOutcome, StageStatus};

pub(crate) fn qa_seed_values(config: &RoomConfig) -> [u64; 5] {
    let base = config.optimizer.seed.unwrap_or(42);
    QA_SEED_OFFSETS.map(|offset| base.wrapping_add(offset))
}

pub(super) fn failed_seed_record(
    config: &RoomConfig,
    phase: &str,
    selected_seed: Option<u64>,
    outcomes: &[QaSeedOutcome],
    errors: &[serde_json::Value],
) -> serde_json::Value {
    let count = QA_SEED_OFFSETS.len() as f64;
    serde_json::json!({
        "status": "failed", "phase": phase, "selected_seed": selected_seed,
        "requested_seeds": qa_seed_values(config),
        "optimizer": config.optimizer,
        "outcomes": outcomes, "errors": errors,
        "accepted_useful_rate": outcomes.iter().filter(|o| o.accepted_useful).count() as f64 / count,
        "safe_output_rate": outcomes.iter().filter(|o| o.safe_output).count() as f64 / count,
        "rate_scope": "five_seed_selection_population",
        "safe_output_scope": "correction_policy_acceptance_not_electrical_or_native_safety",
        "final_artifact_delivered": false,
    })
}

pub(super) fn prepare_seed_distribution(
    config: &RoomConfig,
    result: &mut RoomOptimizationResult,
    selected_seed: u64,
    scores: &[QaSeedOutcome],
) -> serde_json::Value {
    let details = scores
        .iter()
        .map(|outcome| {
            format!(
                "{}:{:.6}:useful={}",
                outcome.seed, outcome.post_score, outcome.accepted_useful
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let min_score = scores
        .iter()
        .map(|outcome| outcome.post_score)
        .fold(f64::INFINITY, f64::min);
    let max_score = scores
        .iter()
        .map(|outcome| outcome.post_score)
        .fold(f64::NEG_INFINITY, f64::max);
    eprintln!(
        "QA seed distribution: selected={selected_seed}, min={min_score:.6}, max={max_score:.6}, spread={:.6}, scores=[{details}]",
        max_score - min_score
    );
    result.metadata.stage_outcomes.push(StageOutcome {
        stage: "qa_seed_distribution".to_string(),
        status: StageStatus::Applied,
        checks: Vec::new(),
        advisories: vec![
            format!("selected_median_seed={selected_seed}"),
            format!("seed_post_scores={details}"),
            "safe_output_scope=correction_policy_acceptance_not_electrical_or_native_safety".into(),
        ],
    });
    let distribution = seed_distribution(selected_seed, scores);
    eprintln!(
        "QA reliability: useful={:.0}% policy_accepted={:.0}% ({} seeds; not electrical/native safety)",
        100.0 * distribution.accepted_useful_rate,
        100.0 * distribution.safe_output_rate,
        scores.len()
    );
    // Many QA adapters retain only their selected scorecard and remove their
    // temporary DSP directory. Preserve every population in a durable JSONL
    // artifact as well as in the returned DSP metadata.
    let mut channels: Vec<_> = result.channels.keys().collect();
    channels.sort();
    let record = serde_json::json!({
        "status": "completed",
        "phase": "selected_artifact_run",
        "safe_output_scope": "correction_policy_acceptance_not_electrical_or_native_safety",
        "optimizer": config.optimizer,
        "requested_seeds": qa_seed_values(config),
        "rate_scope": "five_seed_selection_population",
        "final_artifact_delivered": true,
        "final_artifact": {
            "seed": selected_seed,
            "pre_score": result.combined_pre_score,
            "post_score": result.combined_post_score,
            "acceptance": result.metadata.correction_acceptance,
            "optimizer_evidence": result.metadata.optimizer_evidence,
            "stage_outcomes": result.metadata.stage_outcomes,
        },
        "algorithm": result.metadata.algorithm,
        "loss_type": result.metadata.loss_type,
        "timestamp": result.metadata.timestamp,
        "channels": channels,
        "seed_distribution": &distribution,
    });
    result.metadata.qa_seed_distribution = Some(distribution);
    record
}

pub(super) fn finish_selected_seed<E>(
    config: &RoomConfig,
    selected_seed: u64,
    scores: &[QaSeedOutcome],
    result: anyhow::Result<RoomOptimizationResult>,
    mut record_outcome: E,
) -> anyhow::Result<RoomOptimizationResult>
where
    E: FnMut(&serde_json::Value) -> anyhow::Result<()>,
{
    let result = result.and_then(|result| {
        anyhow::ensure!(
            result.combined_pre_score.is_finite() && result.combined_post_score.is_finite(),
            "selected QA seed {selected_seed} produced a non-finite pre/post score"
        );
        Ok(result)
    });
    match result {
        Ok(mut result) => {
            // Validate the selected processing payload before QA adds descriptive
            // seed metadata. Never rebind an already stale processing claim.
            let selected_output = result.to_dsp_chain_output();
            let carried = selected_output.correction_decisions.clone();
            if carried.is_some() {
                roomeq_engine::room_result::FinalizedDecisions::from_output(&selected_output)
                    .map_err(anyhow::Error::msg)?;
            }
            let completion = prepare_seed_distribution(config, &mut result, selected_seed, scores);
            if let Some(mut ledger) = carried {
                let mut output = result.to_dsp_chain_output();
                output.correction_decisions = None;
                let value = serde_json::to_value(&output)?;
                let identity = roomeq_model::decision_ledger::canonical_value_identity(&value);
                if let Some(evidence) = &ledger.acceptance_evidence {
                    let sample_rate = evidence
                        .payload
                        .get("sample_rate_hz")
                        .and_then(serde_json::Value::as_f64)
                        .ok_or_else(|| {
                            anyhow::anyhow!("QA acceptance diagnostics lack their sample rate")
                        })?;
                    ledger.acceptance_evidence = Some(
                        roomeq_model::quality::graph_acceptance_evidence(&output, sample_rate)
                            .map_err(anyhow::Error::msg)?,
                    );
                }
                roomeq_model::decision_ledger::rebind_ledger_to_repackaged_graph(
                    &mut ledger,
                    &identity,
                )
                .map_err(anyhow::Error::msg)?;
                ledger.payload_binding = Some(roomeq_model::payload_binding::PayloadBinding::new(
                    &value,
                    &identity.fingerprint,
                ));
                output.correction_decisions = Some(ledger);
                result.finalized_decisions = Some(
                    roomeq_engine::room_result::FinalizedDecisions::from_output(&output)
                        .map_err(anyhow::Error::msg)?,
                );
            }
            // The success artifact is emitted only after the returned graph is bound.
            record_outcome(&completion)?;
            Ok(result)
        }
        Err(error) => {
            record_outcome(&failed_seed_record(
                config,
                "selected_artifact_run",
                Some(selected_seed),
                scores,
                &[serde_json::json!({"seed": selected_seed, "error": format!("{error:#}")})],
            ))?;
            Err(error)
        }
    }
}

/// QA evidence directory for test artifact retention (test builds only).
///
/// Tests that retain JSON evidence for the QA harness write through this
/// directory: `ROOMEQ_QA_DIR` when set, otherwise the workspace `target/qa`
/// directory beside the crate. The override keeps runs hermetic where the
/// shared workspace target is read-only, without changing default
/// artifact locations.
#[cfg(test)]
pub(crate) fn qa_evidence_dir() -> std::path::PathBuf {
    std::env::var_os("ROOMEQ_QA_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/qa"))
}
