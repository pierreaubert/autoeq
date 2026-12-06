
use super::channel::channel_evidence_algorithm;
use super::channel::channel_evidence_confidence;
use super::channel::channel_evidence_converged;
use super::channel::channel_evidence_objective;
use super::channel::evidence_convergence;
use super::helpers::acceptance_status_label;
use super::helpers::final_reason_or_unavailable;
use super::helpers::unassessed_bands;
use super::helpers::worst_channel;
use super::types::FinalDecisionSummary;
use roomeq_model::RoomConfig;
use roomeq_workflow::RoomOptimizationResult;

/// Summarize the final decision from the authoritative acceptance record.
pub fn summarize_final_decision(
    report: Option<&roomeq_model::CorrectionAcceptanceReport>,
    scorecard: Option<&roomeq_model::AcousticQualityScorecard>,
) -> FinalDecisionSummary {
    FinalDecisionSummary {
        outcome: acceptance_status_label(report).to_string(),
        reason: final_reason_or_unavailable(report),
        correction_band_hz: scorecard.and_then(|scorecard| scorecard.correction_band_hz),
        evaluated_band_hz: scorecard.map(|scorecard| scorecard.evaluated_band_hz),
        unassessed_bands_hz: scorecard
            .map(|scorecard| {
                unassessed_bands(
                    scorecard.evaluated_band_hz,
                    scorecard.measurement_overlap_hz,
                )
            })
            .unwrap_or_default(),
    }
}

/// Human-readable run summary lines: average scores plus worst-channel,
/// primary-seat, and objective/confidence evidence.
pub(super) fn summarize_run(
    result: &RoomOptimizationResult,
    config: &RoomConfig,
    sample_rate: f64,
) -> Vec<String> {
    let mut lines = vec![format!(
        "Average pre-score: {:.4}, post-score: {:.4}",
        result.combined_pre_score, result.combined_post_score
    )];
    if let Some((name, channel)) = worst_channel(&result.channel_results) {
        lines.push(format!(
            "Worst channel '{}': pre-score {:.4}, post-score {:.4}",
            name, channel.pre_score, channel.post_score
        ));
        lines.push(format!(
            "Worst-channel evidence: algorithm {}, objective {}, confidence {:?}, converged {}",
            channel_evidence_algorithm(channel),
            channel_evidence_objective(channel),
            channel_evidence_confidence(channel),
            channel_evidence_converged(channel),
        ));
    }
    if let Some(multi_seat) = config.optimizer.multi_seat.as_ref()
        && multi_seat.enabled
    {
        lines.push(format!(
            "Primary seat: index {} (multi-seat strategy {:?})",
            multi_seat.primary_seat, multi_seat.strategy
        ));
    }
    let (converged, total) = evidence_convergence(&result.channel_results);
    lines.push(format!(
        "Optimizer evidence: {converged}/{total} channels converged"
    ));
    lines.push(format!(
        "Run contract: sample_rate {sample_rate} Hz; calibration, latency and headroom \
carried in the DSP output metadata unchanged"
    ));
    lines
}
