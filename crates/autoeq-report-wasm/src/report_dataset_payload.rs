//! Composes dataset dashboards through the shared global and channel owners.

// Rust guideline compliant 2026-02-21

use serde::Serialize;
use serde_json::{Value, json};

use crate::PreparedReportData;
use crate::report_dataset::ReportDatasetOptions;
use crate::report_document::ReportDocument;

/// A canonical dashboard payload and explicit preparation diagnostics.
#[derive(Debug, Clone, Serialize)]
pub struct DatasetReport {
    /// Existing renderer-neutral report payload consumed by the shared shell.
    pub payload: Value,
    /// Structured preparation availability; it does not authorize playback.
    pub preparation_status: Value,
}

/// Build a dataset dashboard from captured data without filesystem access.
///
/// Global and channel section selection use the same prepared graph, target,
/// replay, and host evidence. The existing assembly owner controls layout;
/// this entry point does not render HTML shells or repeat DSP calculations.
///
/// # Errors
/// Returns an error for malformed inputs or rejected section preparation.
pub fn build_dataset_report(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
) -> Result<DatasetReport, String> {
    let document = build_report_document(prepared, options)?;
    Ok(DatasetReport {
        payload: document.browser_payload(),
        preparation_status: document.preparation_status,
    })
}

/// Composes the dashboard document for both native and browser views.
///
/// # Errors
/// Returns an error when preparation or section assembly rejects the inputs.
pub fn build_report_document(
    prepared: &PreparedReportData,
    options: &ReportDatasetOptions,
) -> Result<ReportDocument, String> {
    prepared.validate()?;
    options.validate()?;
    let global = crate::report_dataset_global::build_global_document_sections(prepared, options)?;
    let channels = crate::report_dataset_channel::build_document_channel_blocks(prepared, options)?;
    let mut preparation_status = global
        .get("preparation_status")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for item in channels
        .iter()
        .filter_map(|block| block.get("preparation_status"))
        .filter_map(Value::as_array)
        .flatten()
    {
        if !preparation_status.contains(item) {
            preparation_status.push(item.clone());
        }
    }
    let payload = crate::report_assembly::assemble_report(&json!({
        "title":global.get("title").unwrap_or(&Value::Null),
        "status_sections": global.get("status_sections").unwrap_or(&Value::Null),
        "global_groups": global.get("global_groups").unwrap_or(&Value::Null),
        "channel_blocks": channels,
        "provenance": global.get("provenance").unwrap_or(&Value::Null),
        "relative_levels": global.get("relative_levels").unwrap_or(&Value::Null),
        "modes": global.get("modes").unwrap_or(&Value::Null),
    }))?;
    ReportDocument::from_assembled(payload, Value::Array(preparation_status))
}

#[cfg(test)]
mod tests {
    use super::build_report_document;
    use crate::PreparedReportData;
    use crate::report_dataset::ReportDatasetOptions;
    use crate::report_document::ReportSection;
    use serde_json::json;

    #[test]
    fn structured_tables_keep_their_dashboard_order_in_html() {
        let prepared = PreparedReportData::new(
            json!({
                "global_plugins": [{"plugin_type":"gain","parameters":{"gain_db":-2.5}}],
                "channels": {},
                "metadata": {"timing_diagnostics":{"channels":[
                    {"name":"Left","measured_arrival_ms":1.25}
                ]}}
            }),
            None,
            None,
            None,
            json!({"schema_version":1,"state":"not_configured","target":null}),
            None,
        )
        .unwrap();
        let document = build_report_document(&prepared, &ReportDatasetOptions::default()).unwrap();
        let browser = document.browser_payload();
        assert!(
            matches!(document.sections.first(), Some(ReportSection::PlaybackNotices(notices)) if notices.len() == 3)
        );
        assert_eq!(browser["sections"][0]["flat"], true);
        assert!(document.sections.iter().any(|section| matches!(section, ReportSection::Text(text) if text.subhead() == Some("Time domain analysis") && text.paragraphs[0].starts_with("Arrival timing"))));
        let tables: Vec<_> = document
            .sections
            .iter()
            .enumerate()
            .filter_map(|(index, section)| match section {
                ReportSection::Table(table) => Some((index, table)),
                _ => None,
            })
            .collect();
        assert_eq!(tables.len(), 2);
        let (gain_index, gain) = tables[0];
        let (timing_index, timing) = tables[1];
        assert_eq!(gain.subhead(), Some("Summary"));
        assert_eq!(gain.table.rows[0][4], "-2.500 dB");
        assert_eq!(timing.subhead(), Some("Time of Flight"));
        assert_eq!(timing.table.rows[0][1..3], ["1.250", "n/a"]);
        for (index, title) in [
            (gain_index, &gain.table.title),
            (timing_index, &timing.table.title),
        ] {
            let section = &browser["sections"][index];
            assert_eq!(section["kind"], "html");
            assert!(section["html"].as_str().unwrap().contains(title));
            assert!(section.get("table").is_none());
        }
    }
}
