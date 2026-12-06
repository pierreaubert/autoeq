
use super::expand::expand_independent_electrical_paths;
use super::expand::expand_routed_electrical_paths;
use super::helpers::MAX_ELECTRICAL_PATH_SAMPLES;
use super::helpers::canonical_electrical_routing;
use super::helpers::independent_graph_output_ports;
use super::replay::replay_sampled_electrical_assessment;
use super::replay::replay_sampled_electrical_headroom;
use super::types::SerializedElectricalPath;
use roomeq_engine::quality::electrical_headroom::SampledElectricalOutputPeak;
use roomeq_model::{AutoeqError, Result};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

/// Assess declared physical amplitudes on the actual serialized final routes.
///
/// No physical calibration is inferred from microphone SPL. Only declared
/// steady-sine samples are assessed; missing policy returns no assessments.
///
/// # Errors
/// Rejects incomplete output coverage, incompatible declarations, unsupported
/// routes/resources, or physical samples outside the digital replay support.
pub fn assess_final_graph_physical_drive(
    graph: &roomeq_model::DspGraph,
    sample_rate_hz: f64,
    sidecar_dir: &Path,
    policy: &roomeq_model::FinalizationConfig,
) -> Result<Vec<roomeq_engine::quality::physical_drive::PhysicalDriveAssessment>> {
    let Some(physical) = &policy.physical_drive else {
        return Ok(Vec::new());
    };
    policy
        .validate()
        .map_err(|message| AutoeqError::InvalidConfiguration { message })?;
    let expanded = if let Some(routing) = canonical_electrical_routing(graph)? {
        expand_routed_electrical_paths(&graph.channels, routing)?
    } else {
        expand_independent_electrical_paths(
            &graph.channels,
            &independent_graph_output_ports(&graph.channels),
        )?
    };
    let stages: Vec<Vec<_>> = expanded
        .iter()
        .map(|path| path.stages.iter().collect())
        .collect();
    let paths: Vec<_> = expanded
        .iter()
        .zip(&stages)
        .map(|(path, stages)| SerializedElectricalPath {
            input: &path.input,
            output: &path.output,
            stages,
        })
        .collect();
    let mut limits: BTreeMap<_, _> = expanded
        .iter()
        .map(|path| (path.input.clone(), policy.default_input_peak))
        .collect();
    if let Some(routing) = canonical_electrical_routing(graph)? {
        for input in &routing.input_channels {
            limits
                .entry(input.clone())
                .or_insert(policy.default_input_peak);
        }
    }
    for (input, peak) in &policy.input_peak_limits {
        *limits
            .get_mut(input)
            .ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: format!(
                    "physical_drive input peak override names unknown input '{input}'"
                ),
            })? = *peak;
    }
    let mut frequencies: Vec<_> = physical
        .outputs
        .values()
        .flatten()
        .flat_map(|envelope| envelope.frequencies_hz.iter().copied())
        .collect();
    frequencies.sort_by(f64::total_cmp);
    frequencies.dedup();
    // Bound path-by-grid memory/work; this is an engineering resource budget.
    if expanded
        .len()
        .checked_mul(frequencies.len())
        .is_none_or(|work| work > MAX_ELECTRICAL_PATH_SAMPLES)
    {
        return Err(AutoeqError::InvalidConfiguration {
            message: "physical_drive replay exceeds the path/sample budget".into(),
        });
    }
    let assessment = replay_sampled_electrical_assessment(
        &paths,
        &frequencies,
        sample_rate_hz,
        &limits,
        sidecar_dir,
        &HashMap::new(),
    )?;
    roomeq_engine::quality::physical_drive::assess_declared_physical_drive(
        physical,
        &frequencies,
        &assessment.amplitudes_by_output,
    )
    .map_err(|message| AutoeqError::InvalidConfiguration { message })
}

/// Evaluate the small-signal final graph under explicitly configured input peaks.
///
/// A recognized runtime limiter contributes its lookahead delay, not a linear
/// gain cap. Returned peaks therefore retain pre-limiter overload evidence;
/// finalization separately validates terminal physical-output protection.
/// Returns errors for unavailable evidence; no acoustic cancellation is used.
pub fn assess_final_graph(
    graph: &roomeq_model::DspGraph,
    sample_rate_hz: f64,
    sidecar_dir: &Path,
    policy: &roomeq_model::FinalizationConfig,
) -> Result<Vec<SampledElectricalOutputPeak>> {
    let expanded = if let Some(routing) = canonical_electrical_routing(graph)? {
        expand_routed_electrical_paths(&graph.channels, routing)?
    } else {
        expand_independent_electrical_paths(
            &graph.channels,
            &independent_graph_output_ports(&graph.channels),
        )?
    };
    let stages: Vec<Vec<_>> = expanded
        .iter()
        .map(|path| path.stages.iter().collect())
        .collect();
    let paths: Vec<_> = expanded
        .iter()
        .zip(&stages)
        .map(|(path, stages)| SerializedElectricalPath {
            input: &path.input,
            output: &path.output,
            stages,
        })
        .collect();
    let mut limits: BTreeMap<String, f64> = expanded
        .iter()
        .map(|path| (path.input.clone(), policy.default_input_peak))
        .collect();
    if let Some(routing) = canonical_electrical_routing(graph)? {
        for input in &routing.input_channels {
            limits
                .entry(input.clone())
                .or_insert(policy.default_input_peak);
        }
    }
    policy
        .validate()
        .map_err(|message| AutoeqError::InvalidConfiguration { message })?;
    for (input, peak) in &policy.input_peak_limits {
        let limit = limits
            .get_mut(input)
            .ok_or_else(|| AutoeqError::InvalidConfiguration {
                message: format!("electrical input peak override names unknown input '{input}'"),
            })?;
        *limit = *peak;
    }
    let mut frequencies: Vec<_> = (0..=8192)
        .map(|i| sample_rate_hz * 0.5 * i as f64 / 8192.0)
        .collect();
    // Retain narrow serialized EQ/crossover centers independently of any
    // optimizer cache, which may have been cleared by rollback or export.
    for path in &expanded {
        for stage in &path.stages {
            for plugin in &stage.plugins {
                let filters = plugin.parameters.get("filters").and_then(|v| v.as_array());
                for value in
                    std::iter::once(&plugin.parameters).chain(filters.into_iter().flatten())
                {
                    for key in ["freq", "frequency"] {
                        if let Some(frequency) = value.get(key).and_then(|v| v.as_f64())
                            && frequency.is_finite()
                            && frequency > 0.0
                            && frequency < sample_rate_hz / 2.0
                        {
                            frequencies.push(frequency);
                        }
                    }
                }
            }
        }
    }
    frequencies.sort_by(f64::total_cmp);
    frequencies.dedup();
    replay_sampled_electrical_headroom(
        &paths,
        &frequencies,
        sample_rate_hz,
        &limits,
        sidecar_dir,
        &HashMap::new(),
    )
}

/// Final serialized-graph assessment under an explicit independent unit-peak
/// logical-input policy. Passing sampled frequencies is not a continuous-band,
/// transient, true-peak, native-backend, or physical-device safety certificate.
pub fn final_graph_unit_peak_stage(
    graph: &roomeq_model::DspGraph,
    sample_rate_hz: f64,
    sidecar_dir: &Path,
) -> roomeq_model::StageOutcome {
    use roomeq_model::{StageCheck, StageCheckKind, StageOutcome, StageStatus};
    let assessment = || {
        assess_final_graph(
            graph,
            sample_rate_hz,
            sidecar_dir,
            &roomeq_model::FinalizationConfig::default(),
        )
    };
    let mut outcome = StageOutcome {
        stage: "final_graph_sampled_electrical_headroom".into(),
        status: StageStatus::Applied,
        advisories: vec![
            "input_policy_independently_phased_unit_peak_logical_inputs".into(),
            "sampled_sinusoidal_only_not_full_band_transient_or_native_certificate".into(),
            "assessment_only_existing_correction_acceptance_policy_unchanged".into(),
        ],
        checks: Vec::new(),
    };
    match assessment() {
        Ok(outputs) => {
            for output in outputs {
                let passed = output.required_attenuation_db <= 1e-6;
                if !passed {
                    outcome.status = StageStatus::Degraded;
                }
                outcome.checks.push(StageCheck {
                    id: format!("sampled_unit_peak_output:{}", output.output),
                    kind: StageCheckKind::Safety, passed,
                    observed: Some(output.peak_amplitude), limit: Some(1.0),
                    diagnostic: Some(format!(
                        "peak_frequency_hz={}; required_attenuation_db={}; peak_dbfs={:?}; grid_points={}; evaluated_band_hz={:?}; input_peak_limits={:?}",
                        output.peak_frequency_hz, output.required_attenuation_db,
                        output.peak_dbfs, output.grid_points, output.evaluated_band_hz,
                        output.input_peak_limits,
                    )),
                });
            }
            if outcome.status == StageStatus::Degraded {
                outcome.advisories.push(
                    "sampled_electrical_full_scale_exceeded_requires_explicit_gain_budget".into(),
                );
            }
        }
        Err(error) => {
            outcome.status = StageStatus::Degraded;
            outcome
                .advisories
                .push("final_graph_electrical_evidence_unavailable".into());
            outcome.checks.push(StageCheck::fail(
                "final_graph_electrical_replay_available",
                StageCheckKind::Safety,
                error.to_string(),
            ));
        }
    }
    outcome
}
