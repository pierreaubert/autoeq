//! Aggregates report provenance values while preserving dataset encounter order.
//!
//! The Python boundary remains responsible for resolving workspace versions and
//! collecting trusted dataset timestamps. This module canonicalizes those
//! prepared values into the report payload shared by native, CLI, and WASM.

// Rust guideline compliant 2026-02-21

use serde_json::{Map, Value};
use std::collections::HashSet;

fn unique_strings(value: &Value) -> Vec<String> {
    let mut values = Vec::new();
    let mut seen = HashSet::new();
    if let Some(entries) = value.as_array() {
        for entry in entries {
            let Some(text) = entry.as_str() else {
                continue;
            };
            let trimmed = text.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                values.push(trimmed.to_string());
            }
        }
    }
    values
}

fn unique_timestamps(value: &Value) -> Vec<String> {
    let mut timestamps = Vec::new();
    let mut seen = HashSet::new();
    if let Some(entries) = value.as_array() {
        for entry in entries {
            let Some(text) = entry.as_str() else {
                continue;
            };
            let trimmed = text.trim();
            // Match the legacy Python check: compare the raw timestamp to
            // previously stored (trimmed) values, then append the trimmed one.
            if !trimmed.is_empty() && !seen.contains(text) {
                timestamps.push(trimmed.to_string());
                seen.insert(trimmed.to_string());
            }
        }
    }
    timestamps
}

/// Builds the final report provenance object from prepared dataset fields.
///
/// Versions are trimmed before deduplication, with first-seen order preserved.
/// Timestamps preserve legacy behavior: each raw value is checked against
/// previously stored trimmed values, then the trimmed value is appended. This
/// can retain a duplicate when a padded value follows its unpadded equivalent.
/// Empty collections are omitted from the result.
/// `generated_at` is copied as supplied by the host so clock ownership remains
/// with the report orchestration boundary.
///
/// # Examples
/// ```
/// use serde_json::json;
/// use autoeq_report_wasm::report_provenance::report_provenance;
///
/// let prepared = json!({
///     "versions": ["1.0", "1.0", "2.0"],
///     "timestamps": ["t1", "t1"],
///     "generated_at": "2026-10-11T12:34:56Z"
/// });
/// let output = report_provenance(&prepared);
/// assert_eq!(output["roomeq_version"], "1.0 / 2.0");
/// assert_eq!(output["data_timestamp"], "t1");
/// ```
///
/// # Panics
/// This function does not panic for JSON values.
pub fn report_provenance(prepared: &Value) -> Value {
    let mut result = Map::new();
    let versions = unique_strings(&prepared["versions"]).join(" / ");
    if !versions.is_empty() {
        result.insert("roomeq_version".to_string(), Value::String(versions));
    }
    let timestamps = unique_timestamps(&prepared["timestamps"]).join(" / ");
    if !timestamps.is_empty() {
        result.insert("data_timestamp".to_string(), Value::String(timestamps));
    }
    if let Some(generated_at) = prepared.get("generated_at").and_then(Value::as_str) {
        result.insert(
            "generated_at".to_string(),
            Value::String(generated_at.to_string()),
        );
    }
    Value::Object(result)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::report_provenance;

    #[test]
    fn extracts_version_and_timestamps_from_prepared_provenance() {
        let out = report_provenance(&json!({
            "versions": ["0.5.0"],
            "timestamps": ["2026-10-01T00:00:00Z"],
            "generated_at": "2026-10-02T00:00:00Z"
        }));
        assert_eq!(out["roomeq_version"], "0.5.0");
        assert_eq!(out["data_timestamp"], "2026-10-01T00:00:00Z");
        assert_eq!(out["generated_at"], "2026-10-02T00:00:00Z");
    }
}
