
use super::execute::execute_case;
use super::helpers::is_sha256_hex;
use super::helpers::panic_message;
use super::helpers::registry_cases;
use super::helpers::repository_root;
use super::helpers::run_id;
use super::helpers::sha256_hex;
use autoeq_qa::roomeq_qa::registry::ScenarioRegistry;
use serde::Serialize;
use serde_json::Value;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;

#[derive(Debug, Clone)]
pub(super) struct FixtureFile {
    pub(super) name: &'static str,
    pub(super) bytes: Vec<u8>,
}

#[derive(Debug, Serialize)]
pub(super) struct WorkflowRunReport {
    pub(super) schema_version: u32,
    pub(super) runner: &'static str,
    pub(super) invocation: &'static str,
    pub(super) run_id: String,
    pub(super) status: &'static str,
    pub(super) source_commit: Option<String>,
    pub(super) source_files: Vec<SourceFileIdentity>,
    pub(super) cases: Vec<WorkflowCaseReport>,
    pub(super) errors: Vec<String>,
}

#[derive(Debug, Serialize)]
pub(super) struct SourceFileIdentity {
    pub(super) path: String,
    pub(super) sha256: String,
}

#[derive(Debug, Serialize)]
pub(super) struct WorkflowCaseReport {
    pub(super) case_id: String,
    pub(super) kind: String,
    pub(super) evidence_class: String,
    pub(super) sample_rate_hz: f64,
    pub(super) seed: Option<u64>,
    pub(super) controls: Value,
    pub(super) fixture_id: String,
    pub(super) expected_input_sha256: String,
    pub(super) actual_input_sha256: String,
    pub(super) refusal_fixture_id: String,
    pub(super) refusal_trigger: String,
    pub(super) expected_refusal_input_sha256: String,
    pub(super) actual_refusal_input_sha256: String,
    pub(super) positive: WorkflowOutcome,
    pub(super) refusal: WorkflowOutcome,
}

#[derive(Debug, Serialize)]
pub(super) struct WorkflowOutcome {
    pub(super) role: &'static str,
    pub(super) expected_outcome: String,
    pub(super) observed_outcome: Option<String>,
    pub(super) passed: bool,
    pub(super) fixture_id: String,
    pub(super) expected_input_sha256: String,
    pub(super) actual_input_sha256: String,
    pub(super) artifact_sha256: Option<String>,
    pub(super) details: Value,
    pub(super) error: Option<String>,
}

pub(super) struct ObservedOutcome {
    pub(super) label: String,
    pub(super) artifact_sha256: Option<String>,
    pub(super) details: Value,
}

pub(super) fn source_identity() -> (Option<String>, Vec<SourceFileIdentity>) {
    let root = repository_root();
    let commit = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(&root)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|value| value.trim().to_string())
        .filter(|value| value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit()));
    let paths = [
        "crates/autoeq-qa/src/roomeq_qa/registry.rs",
        "crates/autoeq-qa/src/roomeq_qa/registry.json",
        "crates/autoeq-qa/tests/qa_contract.rs",
        "crates/autoeq-qa/tests/qa_contract/public_workflows.rs",
    ];
    let files = paths
        .iter()
        .filter_map(|relative| {
            let bytes = fs::read(root.join(relative)).ok()?;
            Some(SourceFileIdentity {
                path: (*relative).to_string(),
                sha256: sha256_hex(&bytes),
            })
        })
        .collect();
    (commit, files)
}

pub(super) fn record_outcome<F>(
    role: &'static str,
    expected: &str,
    fixture_id: &str,
    expected_input_sha256: &str,
    actual_input_sha256: &str,
    execute: F,
) -> WorkflowOutcome
where
    F: FnOnce() -> Result<ObservedOutcome, String>,
{
    let result = if actual_input_sha256 != expected_input_sha256 {
        Err(format!(
            "fixture identity mismatch: expected {expected_input_sha256}, got {actual_input_sha256}"
        ))
    } else {
        match catch_unwind(AssertUnwindSafe(execute)) {
            Ok(result) => result,
            Err(payload) => Err(format!(
                "workflow runner panicked: {}",
                panic_message(payload)
            )),
        }
    };
    match result {
        Ok(observed) => {
            let artifact_is_valid = observed
                .artifact_sha256
                .as_deref()
                .is_some_and(is_sha256_hex);
            let artifact_required = role == "positive_artifact";
            let passed = observed.label == expected && (!artifact_required || artifact_is_valid);
            let error = if observed.label != expected {
                Some("observed workflow outcome differs from registry".to_string())
            } else if artifact_required && !artifact_is_valid {
                Some(
                    "positive workflow did not produce a valid SHA-256 artifact identity"
                        .to_string(),
                )
            } else {
                None
            };
            WorkflowOutcome {
                role,
                expected_outcome: expected.to_string(),
                observed_outcome: Some(observed.label),
                passed,
                fixture_id: fixture_id.to_string(),
                expected_input_sha256: expected_input_sha256.to_string(),
                actual_input_sha256: actual_input_sha256.to_string(),
                artifact_sha256: observed.artifact_sha256,
                details: observed.details,
                error,
            }
        }
        Err(error) => WorkflowOutcome {
            role,
            expected_outcome: expected.to_string(),
            observed_outcome: None,
            passed: false,
            fixture_id: fixture_id.to_string(),
            expected_input_sha256: expected_input_sha256.to_string(),
            actual_input_sha256: actual_input_sha256.to_string(),
            artifact_sha256: None,
            details: Value::Null,
            error: Some(error),
        },
    }
}

pub(super) fn build_report(registry: Result<ScenarioRegistry, String>) -> WorkflowRunReport {
    let run_id = run_id();
    let (source_commit, source_files) = source_identity();
    let mut errors = Vec::new();
    if source_commit.is_none() {
        errors
            .push("could not resolve the checked-out source commit with git rev-parse".to_string());
    }
    if source_files.len() != 4 {
        errors.push(format!(
            "source identity includes only {} of 4 required files",
            source_files.len()
        ));
    }
    let cases = match registry {
        Ok(registry) => match registry_cases(&registry) {
            Ok(cases) => cases.into_iter().map(execute_case).collect(),
            Err(error) => {
                errors.push(error);
                Vec::new()
            }
        },
        Err(error) => {
            errors.push(format!("load registry: {error}"));
            Vec::new()
        }
    };
    let passed = errors.is_empty()
        && cases.len() == 4
        && cases
            .iter()
            .all(|case| case.positive.passed && case.refusal.passed);
    WorkflowRunReport {
        schema_version: 1,
        runner: "public_workflows",
        invocation: if cfg!(debug_assertions) {
            "cargo test -p autoeq-qa --test qa_contract public_workflows::public_workflow_contract_runner -- --exact --nocapture"
        } else {
            "cargo test --release -p autoeq-qa --test qa_contract public_workflows::public_workflow_contract_runner -- --exact --nocapture"
        },
        run_id,
        status: if passed { "passed" } else { "failed" },
        source_commit,
        source_files,
        cases,
        errors,
    }
}
