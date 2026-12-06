//! AutoEQ NSGA-II/III Pareto backends.
//!
//! The shared optimizer trait returns a single parameter vector, so this
//! backend performs a genuine generational Pareto search, logs a compact
//! summary of the rank-0 front, then writes back a normalised compromise point
//! from that front.


use math_audio_optimisation::ParetoSolution;

#[path = "nsga/autoeq_nsga_backend.rs"]
mod autoeq_nsga_backend;
#[path = "nsga/build.rs"]
mod build;
#[path = "nsga/compromise.rs"]
mod compromise;
#[path = "nsga/misc_mod.rs"]
mod misc_mod;
#[path = "nsga/objective.rs"]
mod objective;
#[cfg(test)]
#[path = "nsga/tests.rs"]
mod tests;
#[path = "nsga/types.rs"]
mod types;

pub use autoeq_nsga_backend::*;
pub use build::*;
pub use types::*;

use types::JudgedNsgaFront;

#[expect(
    clippy::too_many_arguments,
    reason = "binds search, validated-front, and returned-winner evidence from one NSGA invocation"
)]
fn nsga_dispatch_report(
    backend_name: &str,
    search_front: &[ParetoSolution],
    judged: &JudgedNsgaFront,
    scalar_scores: &[f64],
    selection: &NsgaFrontReport,
    returned_parameters: &[f64],
    nfev: usize,
    generations: usize,
) -> Result<autoeq_core::optim_types::ParetoDispatchReport, String> {
    if judged.members.len() != judged.source_indices.len()
        || judged.members.len() != scalar_scores.len()
        || selection.points.len() != judged.members.len()
    {
        return Err("NSGA report inputs have inconsistent candidate counts".to_string());
    }
    let mut candidates = Vec::with_capacity(judged.members.len());
    for (candidate_index, member) in judged.members.iter().enumerate() {
        let source_index = judged.source_indices[candidate_index];
        let original = search_front
            .get(source_index)
            .ok_or_else(|| "NSGA report source index is out of range".to_string())?;
        let crowding_distance = if original.crowding_distance.is_finite() {
            if original.crowding_distance < 0.0 {
                return Err("NSGA reported a negative crowding distance".to_string());
            }
            Some(autoeq_core::optim_types::ParetoCrowdingDistance::Finite(
                original.crowding_distance,
            ))
        } else if original.crowding_distance == f64::INFINITY {
            Some(autoeq_core::optim_types::ParetoCrowdingDistance::Unbounded)
        } else {
            return Err("NSGA reported an invalid crowding distance".to_string());
        };
        candidates.push(autoeq_core::optim_types::ParetoCandidateEvidence {
            source_index,
            search_parameters: original.x.as_slice().unwrap_or(&[]).to_vec(),
            search_objectives: original.objectives.clone(),
            validated_parameters: member.x.as_slice().unwrap_or(&[]).to_vec(),
            validated_objectives: member.objectives.clone(),
            rank: Some(original.rank),
            crowding_distance,
            scalar_loss: Some(scalar_scores[candidate_index]),
        });
    }
    let selected_candidate_index = selection.selection.selected_index;
    let scalar_best_index = selection.selection.scalar_best_index;
    let selected_source_index = *judged
        .source_indices
        .get(selected_candidate_index)
        .ok_or_else(|| "NSGA selected candidate index is out of range".to_string())?;
    let scalar_best_source_index = *judged
        .source_indices
        .get(scalar_best_index)
        .ok_or_else(|| "NSGA scalar-best candidate index is out of range".to_string())?;
    let scalar_best_loss = *scalar_scores
        .get(scalar_best_index)
        .ok_or_else(|| "NSGA scalar-best score index is out of range".to_string())?;
    let sensitivity = super::helpers::selection_sensitivity(
        &judged
            .members
            .iter()
            .map(|member| member.objectives.clone())
            .collect::<Vec<_>>(),
        &selection.selection.ideal,
        &selection.selection.nadir,
        &selection.selection.weights,
        selected_candidate_index,
    )
    .and_then(|(runner_up, margin, flip)| {
        judged.source_indices.get(runner_up).map(|&source| {
            autoeq_core::optim_types::SelectionSensitivity {
                runner_up_candidate_index: runner_up,
                runner_up_source_index: source,
                margin,
                weight_flip_radius: flip,
            }
        })
    });
    let objective_units: Vec<String> = selection
        .objectives
        .iter()
        .map(|label| {
            if label.loss_type.contains("Flat") {
                "dB (ERB/band RMS blend)".to_string()
            } else if label.loss_type.contains("Score") {
                "scalar score-loss units".to_string()
            } else {
                "scalar loss units".to_string()
            }
        })
        .collect();
    Ok(autoeq_core::optim_types::ParetoDispatchReport {
        schema: "roomeq.pareto_dispatch/v1".to_string(),
        backend: backend_name.to_string(),
        submitted_count: judged.submitted,
        refused_source_indices: judged.refused_source_indices.clone(),
        candidates,
        selection: autoeq_core::optim_types::ParetoSelectionEvidence {
            rule: selection.selection.rule.clone(),
            weights: selection.selection.weights.clone(),
            ideal: selection.selection.ideal.clone(),
            nadir: selection.selection.nadir.clone(),
            selected_candidate_index,
            selected_source_index,
            scalar_baseline_rule: Some(selection.selection.scalar_baseline_rule.clone()),
            scalar_best_source_index: Some(scalar_best_source_index),
            scalar_best_loss: Some(scalar_best_loss),
            objective_units,
            sensitivity,
        },
        returned_parameters: returned_parameters.to_vec(),
        search_evaluations: Some(nfev),
        generations: Some(generations),
    })
}

/// Serialise a front report to JSON (compact: fronts can hold dozens of
/// points, so this stays on one log line at debug level).
pub fn nsga_front_report_json(report: &NsgaFrontReport) -> String {
    serde_json::to_string(report).unwrap_or_else(|e| format!(r#"{{"error":{e:?}}}"#))
}
