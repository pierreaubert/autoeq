
use autoeq::optim::ObjectiveData;
use autoeq::read;
use ndarray::Array1;
use serde_json::Value;
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::Path;
use std::sync::Mutex;

#[path = "helpers/active_run_control.rs"]
mod active_run_control;
#[path = "helpers/controlled_optimization.rs"]
mod controlled_optimization;
#[path = "helpers/run.rs"]
mod run;
#[cfg(test)]
#[path = "helpers/tests.rs"]
mod tests;
#[path = "helpers/types.rs"]
mod types;

#[cfg(test)]
pub(super) use super::types::ShutdownSignal;
#[cfg(test)]
pub(super) use active_run_control::{ActiveRunControl, await_blocking_worker};
#[cfg(test)]
pub(super) use types::BlockingOutcome;

pub(super) use run::*;

pub(super) fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.6}", x),
        _ => String::from(""),
    }
}

pub(super) fn finite_diff(lhs: Option<f64>, rhs: Option<f64>) -> Option<f64> {
    match (lhs, rhs) {
        (Some(lhs), Some(rhs)) if lhs.is_finite() && rhs.is_finite() => Some(lhs - rhs),
        _ => None,
    }
}

pub(super) fn percentage(count: usize, total: usize) -> f64 {
    if total == 0 {
        0.0
    } else {
        count as f64 * 100.0 / total as f64
    }
}

pub(super) fn push_finite_diff(out: &mut Vec<f64>, lhs: Option<f64>, rhs: Option<f64>) {
    if let Some(delta) = finite_diff(lhs, rhs) {
        out.push(delta);
    }
}

pub(super) fn list_speakers<P: AsRef<Path>>(data_dir: P) -> Result<Vec<String>, Box<dyn Error>> {
    let mut out = Vec::new();
    let entries = match fs::read_dir(data_dir) {
        Ok(e) => e,
        Err(e) => {
            if e.kind() == std::io::ErrorKind::NotFound {
                return Ok(out);
            } else {
                return Err(e.into());
            }
        }
    };
    for ent in entries {
        let ent = ent?;
        let p = ent.path();
        if p.is_dir()
            && let Some(name) = p
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.to_string())
        {
            out.push(name);
        }
    }
    out.sort();
    Ok(out)
}

pub(super) async fn load_input_curve(
    args: &crate::cli::Args,
) -> Result<(autoeq::Curve, Option<HashMap<String, autoeq::Curve>>), String> {
    autoeq::workflow::load_input_curve(&autoeq::workflow::InputConfig::from(args))
        .await
        .map_err(|e| e.to_string())
}

pub(super) fn build_target_curve(
    args: &crate::cli::Args,
    standard_freq: &Array1<f64>,
    input_curve: &autoeq::Curve,
) -> Result<autoeq::Curve, autoeq::AutoeqError> {
    autoeq::workflow::build_target_curve(
        &autoeq::workflow::TargetConfig::from(args),
        standard_freq,
        input_curve,
    )
}

pub(super) fn setup_objective_data(
    args: &crate::cli::Args,
    input_curve: &autoeq::Curve,
    target_curve: &autoeq::Curve,
    deviation_curve: &autoeq::Curve,
    spin_data: &Option<HashMap<String, autoeq::Curve>>,
) -> Result<(ObjectiveData, bool), autoeq::AutoeqError> {
    let params = autoeq::OptimParams::from(args);
    autoeq::workflow::setup_objective_data(
        &params,
        input_curve,
        target_curve,
        deviation_curve,
        spin_data,
    )
}

fn refinement_is_selected(global: Option<f64>, refined: Option<f64>) -> bool {
    // Strict improvement only: on an exact tie the global chain wins
    // (simpler provenance, already the selected output).
    refined
        .zip(global)
        .is_some_and(|(refined, global)| refined < global)
}

fn select_refined_candidate(
    global_parameters: Vec<f64>,
    refined_parameters: Vec<f64>,
    global_objective: Option<f64>,
    refined_objective: Option<f64>,
) -> Vec<f64> {
    if refinement_is_selected(global_objective, refined_objective) {
        refined_parameters
    } else {
        global_parameters
    }
}

fn controlled_run_error(run: &autoeq::optim::ControlledOptimizerRun) -> Option<String> {
    if let Err((error, _)) = &run.result {
        return Some(error.clone());
    }
    if !run.evidence.has_valid_candidate() {
        return Some(format!(
            "{} returned no finite feasible candidate ({:?})",
            run.evidence.algorithm, run.evidence.termination
        ));
    }
    None
}

pub(super) fn read_metadata_pref_score(speaker: &str) -> Result<Option<f64>, Box<dyn Error>> {
    let p = read::data_dir_for(speaker).join("metadata.json");
    let content = match fs::read_to_string(&p) {
        Ok(s) => s,
        Err(e) => {
            if e.kind() == std::io::ErrorKind::NotFound {
                return Ok(None);
            } else {
                return Err(e.into());
            }
        }
    };
    let v: Value = serde_json::from_str(&content)?;
    Ok(extract_pref_from_metadata_value(&v))
}

pub(super) fn extract_pref_from_metadata_value(v: &Value) -> Option<f64> {
    // Path: measurements[default_measurement][pref_rating_eq].pref_score
    let default_measurement = v.get("default_measurement").and_then(|x| x.as_str())?;
    let measurements = v.get("measurements")?;
    let m = measurements.get(default_measurement)?;
    let pref = m.get("pref_rating_eq")?;
    pref.get("pref_score").and_then(|x| x.as_f64())
}

pub(super) fn scenario_qa_failure(
    converged: bool,
    spacing_ok: bool,
    pre: f64,
    post: f64,
    threshold: f64,
    lower_is_better: bool,
) -> Option<String> {
    let analysis = crate::autoeq_command::qa::perform_qa_analysis(
        converged,
        spacing_ok,
        Some(pre),
        Some(post),
        threshold,
        lower_is_better,
    );
    crate::autoeq_command::qa::require_qa_pass(&analysis)
        .err()
        .map(|error| error.to_string())
}

pub(super) fn record_scenario(
    result: Result<(f64, Option<String>), String>,
    speaker: &str,
    scenario: &str,
    failures: &Mutex<Vec<String>>,
) -> Option<f64> {
    let (score, failure) = match result {
        Ok((score, failure)) => (Some(score), failure),
        Err(error) => (None, Some(error)),
    };
    if let Some(error) = failure {
        failures
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(format!("{speaker} / {scenario}: {error}"));
    }
    score
}

pub(super) fn require_complete_benchmark(
    expected: usize,
    completed: usize,
    failures: &[String],
) -> Result<(), String> {
    if expected == 0 || completed != expected || !failures.is_empty() {
        Err(format!(
            "Benchmark QA failed: completed {completed}/{expected} speakers; {} scenario failures",
            failures.len()
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod qa_contract_tests {
    use super::{record_scenario, require_complete_benchmark, scenario_qa_failure};
    use std::sync::Mutex;

    #[test]
    fn owning_qa_rejects_nonconvergence_spacing_and_nonpositive_improvement() {
        assert!(scenario_qa_failure(true, true, 5.0, 6.0, 0.0, false).is_none());
        for (converged, spacing, post, threshold) in [
            (false, true, 6.0, 0.0),
            (true, false, 6.0, 0.0),
            (true, true, 5.0, 0.0),
            (true, true, 4.0, 0.0),
            (true, true, 6.0, 1.0),
            (true, true, f64::NAN, 0.0),
        ] {
            assert!(scenario_qa_failure(converged, spacing, 5.0, post, threshold, false).is_some());
        }
        assert!(scenario_qa_failure(true, true, 5.0, 6.01, 1.0, false).is_none());
        assert!(scenario_qa_failure(true, true, 5.0, 4.0, 0.5, true).is_none());
        assert!(scenario_qa_failure(true, true, 5.0, 4.9, 0.5, true).is_some());
    }

    #[test]
    fn incomplete_scenarios_refuse_qa_without_discarding_actual_scores() {
        let failures = Mutex::new(Vec::new());
        assert_eq!(
            record_scenario(
                Ok((6.0, Some("not converged".into()))),
                "A",
                "score",
                &failures
            ),
            Some(6.0)
        );
        assert_eq!(
            record_scenario(
                Err("missing Listening Window".into()),
                "B",
                "flat",
                &failures
            ),
            None
        );
        let failures = failures.into_inner().unwrap();
        assert_eq!(failures.len(), 2);
        assert!(failures[0].contains("A / score: not converged"));
        assert!(failures[1].contains("B / flat: missing Listening Window"));
        assert!(require_complete_benchmark(2, 2, &failures).is_err());
        assert!(require_complete_benchmark(0, 0, &[]).is_err());
        assert!(require_complete_benchmark(2, 1, &[]).is_err());
        assert!(require_complete_benchmark(2, 2, &[]).is_ok());
    }

    #[test]
    fn bare_and_explicit_qa_thresholds_parse_without_changing_explicit_values() {
        use crate::benchmark::BenchArgs;
        use clap::Parser;
        assert_eq!(
            BenchArgs::parse_from(["benchmark", "--qa", "--jobs", "1"])
                .base
                .qa,
            Some(0.0)
        );
        assert_eq!(
            BenchArgs::parse_from(["benchmark", "--qa", "1.5", "--jobs", "1"])
                .base
                .qa,
            Some(1.5)
        );
        assert_eq!(
            BenchArgs::parse_from(["benchmark", "--jobs", "1"]).base.qa,
            None
        );
    }
}
