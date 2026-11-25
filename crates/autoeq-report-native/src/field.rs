//! Reads a saved commissioning report and rechecks its session files.

// Rust guideline compliant 2026-10-09

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Component, Path};

use autoeq_core::payload_binding::PayloadBinding;
use autoeq_report_wasm::field_verification::{FieldAttachment, graph_binding};
use autoeq_report_wasm::report_dataset::ReportDatasetOptions;
use autoeq_report_wasm::report_document::ReportDocument;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{LoadedReportInput, ReportInputError};

impl LoadedReportInput {
    /// Resolve report-provided protected-seat requests against the saved graph.
    ///
    /// # Errors
    /// Rejects a stale report, missing evidence, or invalid report data.
    pub fn field_retake_requests(
        &self,
        path: &Path,
    ) -> Result<Vec<autoeq_report_wasm::field_verification::FieldRetakeRequest>, ReportInputError>
    {
        let graph = self.raw_graph();
        let attachment = load_field_report(path, graph)?;
        let mut provenance = crate::live::report_provenance(graph);
        provenance["field_graph_sha256"] = graph_binding(
            graph,
            autoeq_report_wasm::field_verification::DISPLAY_GRAPH_CONTEXT,
        )
        .sha256
        .into();
        let prepared = autoeq_report_wasm::PreparedReportData::new(
            self.hydrated_report_json()?,
            Some(provenance),
            self.measurement_index().cloned(),
            self.symmetric_pairs().cloned(),
            crate::live::target_snapshot(graph),
            None,
        )
        .map_err(ReportInputError::Preparation)?;
        autoeq_report_wasm::field_verification::retake_requests(&attachment, &prepared)
            .map_err(ReportInputError::Preparation)
    }
    /// Compose a saved preset and its commissioning report for native or HTML display.
    ///
    /// # Errors
    /// Returns an error for malformed inputs, unreadable reports, or invalid dashboard data.
    pub fn field_report_document(&self, path: &Path) -> Result<ReportDocument, ReportInputError> {
        let graph = self.raw_graph();
        let attachment = load_field_report(path, graph)?;
        let mut provenance = crate::live::report_provenance(graph);
        provenance["field_graph_sha256"] = graph_binding(
            graph,
            autoeq_report_wasm::field_verification::DISPLAY_GRAPH_CONTEXT,
        )
        .sha256
        .into();
        let prepared = autoeq_report_wasm::PreparedReportData::new(
            self.hydrated_report_json()?,
            Some(provenance),
            self.measurement_index().cloned(),
            self.symmetric_pairs().cloned(),
            crate::live::target_snapshot(graph),
            None,
        )
        .map_err(ReportInputError::Preparation)?;
        let options = ReportDatasetOptions {
            field_verification: Some(attachment),
            ..Default::default()
        };
        autoeq_report_wasm::report_dataset_payload::build_report_document(&prepared, &options)
            .map_err(ReportInputError::Preparation)
    }
}

/// Attach a commissioning report to the native graph selected by the user.
///
/// Supply the saved graph before measurement sidecars are hydrated. Session file
/// names are relative to the report's directory. Missing or changed files produce
/// an unavailable comparison in the shared dashboard.
///
/// # Errors
/// Returns an error when the report cannot be read or its envelope is malformed.
pub fn load_field_report(path: &Path, graph: &Value) -> io::Result<FieldAttachment> {
    let path = path.canonicalize()?;
    let root = path
        .parent()
        .ok_or_else(|| io::Error::other("Missing session directory"))?;
    let report: Value = serde_json::from_reader(BufReader::new(File::open(&path)?))?;
    let data = &report["payload"];
    let candidate = data["candidate_graph"].as_str().unwrap_or_default();
    let loaded_graph = graph_binding(graph, candidate);
    let mut files = BTreeMap::new();
    let binding: Option<PayloadBinding> =
        serde_json::from_value(report["payload_binding"].clone()).ok();
    if report["version"] == "roomeq.field-session-report/v1"
        && binding.is_some_and(|binding| binding.matches(data, candidate))
    {
        for item in data["dependencies"].as_array().into_iter().flatten() {
            if let Some(name) = item["path"].as_str() {
                files
                    .entry(name.to_owned())
                    .or_insert_with(|| hash_member(root, name));
            }
        }
    }
    Ok(FieldAttachment {
        report,
        loaded_graph,
        files,
    })
}

fn hash_member(root: &Path, name: &str) -> Option<String> {
    let relative = Path::new(name);
    if !relative
        .components()
        .all(|part| matches!(part, Component::Normal(_) | Component::CurDir))
    {
        return None;
    }
    let path = root.join(relative).canonicalize().ok()?;
    if !path.starts_with(root) || !path.is_file() {
        return None;
    }
    let mut file = File::open(path).ok()?;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 16 * 1024];
    loop {
        let count = file.read(&mut buffer).ok()?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Some(
        hash.finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}
