
use super::consts::CTC_POSITIVE_OUTCOME;
use super::helpers::clear_previous_evidence;
use super::helpers::evidence_directory;
use super::types::ObservedOutcome;
use super::types::build_report;
use super::types::record_outcome;
use super::write::write_report;
use autoeq_qa::roomeq_qa::registry::load_registry;
use serde_json::Value;

#[test]
fn public_workflow_contract_runner() {
    let directory = evidence_directory();
    if let Err(error) = clear_previous_evidence(&directory) {
        panic!("could not clear stale public workflow evidence before starting: {error}");
    }
    let loaded_registry = load_registry().map_err(|error| error.to_string());
    let report = build_report(loaded_registry);
    let report_status = report.status;
    let (report_path, log_path) = write_report(&directory, &report)
        .unwrap_or_else(|error| panic!("could not persist public workflow result/log: {error}"));
    assert_eq!(
        report_status,
        "passed",
        "public workflow contracts failed; report={} log={} report_body={}",
        report_path.display(),
        log_path.display(),
        serde_json::to_string_pretty(&report)
            .unwrap_or_else(|error| format!("<report serialization failed: {error}>")),
    );
}

#[test]
fn changed_expected_label_is_not_echoed_as_observed() {
    let input_sha256 = "a".repeat(64);
    let artifact_sha256 = "b".repeat(64);
    let outcome = record_outcome(
        "positive_artifact",
        "mistyped_registry_expectation",
        "analytic-ctc-two-ear-impulses-v1",
        &input_sha256,
        &input_sha256,
        || {
            Ok(ObservedOutcome {
                label: CTC_POSITIVE_OUTCOME.to_string(),
                artifact_sha256: Some(artifact_sha256),
                details: Value::Null,
            })
        },
    );

    assert!(!outcome.passed);
    assert_eq!(
        outcome.observed_outcome.as_deref(),
        Some(CTC_POSITIVE_OUTCOME)
    );
    assert_eq!(
        outcome.error.as_deref(),
        Some("observed workflow outcome differs from registry")
    );
}
