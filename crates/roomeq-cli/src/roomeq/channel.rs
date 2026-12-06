
use super::helpers::selected_evidence;
use roomeq_workflow::ChannelOptimizationResult;

pub(super) fn channel_evidence_algorithm(channel: &ChannelOptimizationResult) -> String {
    selected_evidence(channel)
        .map(|evidence| evidence.algorithm.clone())
        .unwrap_or_else(|| "unknown".to_string())
}

pub(super) fn channel_evidence_objective(channel: &ChannelOptimizationResult) -> String {
    selected_evidence(channel)
        .and_then(|evidence| evidence.objective)
        .map(|objective| format!("{objective:.6}"))
        .unwrap_or_else(|| "n/a".to_string())
}

pub(super) fn channel_evidence_confidence(channel: &ChannelOptimizationResult) -> String {
    selected_evidence(channel)
        .map(|evidence| format!("{:?}", evidence.confidence))
        .unwrap_or_else(|| "n/a".to_string())
}

pub(super) fn channel_evidence_converged(channel: &ChannelOptimizationResult) -> bool {
    selected_evidence(channel).is_some_and(|evidence| evidence.converged)
}

pub(super) fn evidence_convergence(
    channels: &std::collections::HashMap<String, ChannelOptimizationResult>,
) -> (usize, usize) {
    let total = channels.len();
    let converged = channels
        .values()
        .filter(|channel| channel_evidence_converged(channel))
        .count();
    (converged, total)
}
