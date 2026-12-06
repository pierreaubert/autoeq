
use super::append::append_seed_record_at_rate;
use super::helpers::QA_SEED_OFFSETS;
use super::helpers::median_accepted_seed;
use super::helpers::total_optimizer_evaluations;
use super::qa::failed_seed_record;
use super::qa::qa_seed_values;
use roomeq_engine::room_result::RoomOptimizationResult;
use roomeq_model::{CorrectionDecision, QaSeedOutcome, RoomConfig, StageStatus};

pub(super) fn select_median_seed<F>(
    config: &RoomConfig,
    sample_rate: f64,
    run: F,
) -> anyhow::Result<(u64, Vec<QaSeedOutcome>)>
where
    F: FnMut(&RoomConfig) -> anyhow::Result<RoomOptimizationResult>,
{
    select_median_seed_recording(config, run, |record| {
        append_seed_record_at_rate(record, sample_rate)
    })
}

pub(super) fn select_median_seed_recording<F, E>(
    config: &RoomConfig,
    mut run: F,
    mut record_failure: E,
) -> anyhow::Result<(u64, Vec<QaSeedOutcome>)>
where
    F: FnMut(&RoomConfig) -> anyhow::Result<RoomOptimizationResult>,
    E: FnMut(&serde_json::Value) -> anyhow::Result<()>,
{
    let mut scores = Vec::with_capacity(QA_SEED_OFFSETS.len());
    let mut errors: Vec<serde_json::Value> = Vec::new();
    let mut skipped_remaining = false;
    for seed in qa_seed_values(config) {
        let mut seeded = config.clone();
        seeded.optimizer.seed = Some(seed);
        // Time every seed attempt, rejected and failed ones included: cost
        // histograms split by outcome need the runs that delivered nothing.
        let seed_started = std::time::Instant::now();
        let run_outcome = run(&seeded);
        let elapsed_millis = u64::try_from(seed_started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let result = match run_outcome {
            Ok(result) => result,
            Err(error) => {
                let message = format!("{error:#}");
                // Two seeds failing with the identical error is a
                // deterministic configuration or fixture rejection, not a
                // convergence signal: re-running the remaining seeds only
                // re-proves the same refusal at full optimizer cost.
                let repeated = errors
                    .iter()
                    .any(|entry| entry["error"].as_str() == Some(message.as_str()));
                errors.push(serde_json::json!({
                    "seed": seed, "error": message, "elapsed_millis": elapsed_millis,
                }));
                if repeated {
                    skipped_remaining = true;
                    break;
                }
                continue;
            }
        };
        if !result.combined_pre_score.is_finite() || !result.combined_post_score.is_finite() {
            errors.push(serde_json::json!({
                "seed": seed, "error": "non-finite pre/post score",
                "elapsed_millis": elapsed_millis,
                "acceptance": result.metadata.correction_acceptance,
                "optimizer_evidence": result.metadata.optimizer_evidence,
                "stage_outcomes": result.metadata.stage_outcomes,
            }));
            continue;
        }
        let accepted = result
            .metadata
            .correction_acceptance
            .as_ref()
            .is_some_and(|report| {
                report.accepted && matches!(report.decision, CorrectionDecision::Accepted)
            });
        log::debug!(
            "QA seed candidate {seed}: post {:.6}, decision {:?}, violations {:?}, reverted stages {:?}, max boost {:?} dB, available headroom {:?} dB, accepted candidate {accepted}",
            result.combined_post_score,
            result
                .metadata
                .correction_acceptance
                .as_ref()
                .map(|report| &report.decision),
            result
                .metadata
                .correction_acceptance
                .as_ref()
                .map(|report| &report.violations),
            result
                .metadata
                .correction_acceptance
                .as_ref()
                .map(|report| &report.reverted_stages),
            result
                .metadata
                .correction_acceptance
                .as_ref()
                .and_then(|report| report.acoustic_quality.as_ref())
                .map(|quality| quality.max_boost_db),
            result
                .metadata
                .correction_acceptance
                .as_ref()
                .and_then(|report| report.acoustic_quality.as_ref())
                .and_then(|quality| quality.temporal.available_headroom_db),
        );
        // Absence of a Failed stage is not affirmative safety evidence:
        // degraded routed replay can restore DSP that failed acceptance.
        // Conservatively count only explicitly accepted final output. A
        // reverted/unknown output may be safe, but is not certified here.
        let safe_output = result
            .metadata
            .correction_acceptance
            .as_ref()
            .is_some_and(|report| report.accepted)
            && !result
                .metadata
                .stage_outcomes
                .iter()
                .any(|s| s.status == StageStatus::Failed);
        let optimizer_evaluations =
            total_optimizer_evaluations(result.metadata.optimizer_evidence.as_ref());
        scores.push(QaSeedOutcome {
            seed,
            pre_score: result.combined_pre_score,
            post_score: result.combined_post_score,
            elapsed_millis: Some(elapsed_millis),
            optimizer_evaluations,
            accepted_useful: safe_output
                && accepted
                && result.combined_pre_score - result.combined_post_score
                    > 1e-6 * result.combined_pre_score.abs().max(1.0),
            safe_output,
            acceptance: result.metadata.correction_acceptance,
            optimizer_evidence: result.metadata.optimizer_evidence,
            stage_outcomes: result.metadata.stage_outcomes,
        });
    }
    if !errors.is_empty() {
        record_failure(&failed_seed_record(
            config,
            "seed_selection",
            None,
            &scores,
            &errors,
        ))?;
        // The caller attaches the case name to this error. Keep each seed's
        // cause here as well: the shared artifact alone cannot associate
        // concurrent failures with their originating QA cases.
        let causes = errors
            .iter()
            .map(|entry| {
                format!(
                    "seed {}: {}",
                    entry["seed"],
                    entry["error"].as_str().unwrap_or("unreported seed failure")
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        let skipped_note = if skipped_remaining {
            "; remaining seeds skipped after identical deterministic failure"
        } else {
            ""
        };
        anyhow::bail!(
            "{} of {} QA seeds failed; reliability evidence recorded; causes: {causes}{skipped_note}",
            errors.len(),
            QA_SEED_OFFSETS.len()
        );
    }
    scores.sort_by(|left, right| left.post_score.total_cmp(&right.post_score));
    let selection: Vec<_> = scores
        .iter()
        .map(|outcome| {
            (
                outcome.seed,
                outcome.post_score,
                outcome.acceptance.as_ref().is_some_and(|report| {
                    report.accepted && report.decision == CorrectionDecision::Accepted
                }),
            )
        })
        .collect();
    let selected_seed = median_accepted_seed(&selection);
    Ok((selected_seed, scores))
}
