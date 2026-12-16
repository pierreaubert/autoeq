//! Parses file-backed target-curve CSV data for report consumers.
//!
//! The parser mirrors the legacy Python loader's aliases, permissive row widths,
//! numeric filtering, duplicate-frequency replacement, and sorted output. It
//! limits input to 8 MiB and fields to 131,072 characters before conversion.
//!
//! # Example
//!
//! ```
//! use autoeq_report_wasm::target_csv::parse_target_csv;
//! let target = parse_target_csv("frequency,spl\n100,80\n").unwrap();
//! assert_eq!(target["freq"][0], 100.0);
//! ```
//!
//! # Errors
//!
//! Missing columns, invalid numbers, invalid CSV, and empty usable data return
//! a structured error that the Python boundary maps to legacy warning behavior.
//!
//! # Panics
//!
//! This module does not intentionally panic for caller-provided CSV data.

// Rust guideline compliant 2026-02-21

use std::fmt;

use serde_json::{Value, json};

const FREQUENCY_COLUMNS: [&str; 4] = ["frequency", "freq", "frequency_hz", "freq_hz"];
const SPL_COLUMNS: [&str; 4] = ["spl", "spl_db", "level", "level_db"];
// The parser runs in both native and WASM report processes; bound input size
// before CSV allocation and JSON transport.
pub const MAX_TARGET_CSV_BYTES: usize = 8 * 1024 * 1024;
/// Maximum decoded characters in one CSV field, matching Python's default.
pub const MAX_TARGET_CSV_FIELD_CHARS: usize = 131_072;

/// Describes why target CSV data could not be converted into a target curve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetCsvError {
    /// The header or a row lacks one of the required selected columns.
    MissingColumns,
    /// A selected frequency or SPL cell is not a valid Python-style float.
    InvalidNumber(String),
    /// No finite SPL sample has a positive finite frequency.
    NoFinitePoints,
    /// CSV input exceeds the report parser's memory bound.
    TooLarge,
    /// A decoded header or row field exceeds Python's default field limit.
    FieldTooLarge,
    /// The CSV syntax or encoding is invalid.
    Csv(String),
}

impl TargetCsvError {
    /// Returns the stable error category used by the Python boundary.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Csv(_) | Self::FieldTooLarge => "csv",
            Self::MissingColumns
            | Self::InvalidNumber(_)
            | Self::NoFinitePoints
            | Self::TooLarge => "value",
        }
    }
}

impl fmt::Display for TargetCsvError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingColumns => {
                formatter.write_str("target CSV needs frequency/freq and spl/spl_db columns")
            }
            Self::InvalidNumber(value) => write!(
                formatter,
                "could not convert string to float: {value:?}"
            ),
            Self::NoFinitePoints => {
                formatter.write_str("target CSV has no finite positive-frequency points")
            }
            Self::TooLarge => formatter.write_str("target CSV exceeds the 8 MiB size limit"),
            Self::FieldTooLarge => write!(
                formatter,
                "field larger than field limit ({MAX_TARGET_CSV_FIELD_CHARS})"
            ),
            Self::Csv(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for TargetCsvError {}

/// Parses UTF-8 CSV text into a sorted, finite target curve.
///
/// A leading UTF-8 BOM is ignored. Header matching trims surrounding
/// whitespace and ignores case; aliases are selected in the same order
/// as the legacy loader. Duplicate normalized headers and frequencies keep
/// their final occurrence. Inputs larger than [`MAX_TARGET_CSV_BYTES`] are
/// rejected to bound native/WASM memory and transport use. Each decoded
/// field is also limited to [`MAX_TARGET_CSV_FIELD_CHARS`] characters, matching
/// Python's CSV parser default.
///
/// # Errors
/// Returns [`TargetCsvError`] when CSV syntax is invalid, selected columns or
/// values are missing, numeric conversion fails, or no usable points remain.
///
/// # Panics
/// This function does not panic for caller-provided input.
pub fn parse_target_csv(csv_text: &str) -> Result<Value, TargetCsvError> {
    if csv_text.len() > MAX_TARGET_CSV_BYTES {
        return Err(TargetCsvError::TooLarge);
    }
    // The csv reader itself strips one leading UTF-8 BOM. Use a once-stripped
    // view only for detecting a physical blank first record; the reader must
    // receive the original text so double-BOM inputs keep legacy semantics.
    let blank_record_check = csv_text.strip_prefix('\u{feff}').unwrap_or(csv_text);

    // Python's DictReader consumes the first physical blank record as its
    // header instead of skipping it. Subsequent nonempty rows consequently
    // lack our selected columns; preserve that distinction before the Rust
    // CSV reader's empty-line handling.
    if let Some(rest) = after_initial_blank_record(blank_record_check) {
        let mut reader = csv::ReaderBuilder::new()
            .flexible(true)
            .has_headers(false)
            .from_reader(rest.as_bytes());
        for record in reader.records() {
            let record = record.map_err(|error| TargetCsvError::Csv(error.to_string()))?;
            validate_field_sizes(&record)?;
            if !record.is_empty() {
                return Err(TargetCsvError::MissingColumns);
            }
        }
        return Err(TargetCsvError::NoFinitePoints);
    }

    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(csv_text.as_bytes());
    let headers = reader
        .headers()
        .map_err(|error| TargetCsvError::Csv(error.to_string()))?
        .clone();
    validate_field_sizes(&headers)?;
    let frequency_index = selected_column(&headers, &FREQUENCY_COLUMNS);
    let spl_index = selected_column(&headers, &SPL_COLUMNS);
    let mut points = Vec::<(f64, f64)>::new();

    for record in reader.records() {
        let record = record.map_err(|error| TargetCsvError::Csv(error.to_string()))?;
        validate_field_sizes(&record)?;
        let (Some(frequency_index), Some(spl_index)) = (frequency_index, spl_index) else {
            return Err(TargetCsvError::MissingColumns);
        };
        let (Some(frequency_text), Some(spl_text)) =
            (record.get(frequency_index), record.get(spl_index))
        else {
            return Err(TargetCsvError::MissingColumns);
        };
        let frequency = parse_f64(frequency_text)
            .ok_or_else(|| TargetCsvError::InvalidNumber(frequency_text.to_owned()))?;
        let spl = parse_f64(spl_text)
            .ok_or_else(|| TargetCsvError::InvalidNumber(spl_text.to_owned()))?;
        if frequency.is_finite() && frequency > 0.0 && spl.is_finite() {
            points.push((frequency, spl));
        }
    }

    if points.is_empty() {
        return Err(TargetCsvError::NoFinitePoints);
    }
    // `sort_by` is stable, so the final sample for a repeated frequency stays
    // last and can replace earlier values while making this O(n log n).
    points.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut unique_points = Vec::with_capacity(points.len());
    for (frequency, spl) in points {
        if let Some((last_frequency, last_spl)) = unique_points.last_mut()
            && *last_frequency == frequency
        {
            *last_spl = spl;
        } else {
            unique_points.push((frequency, spl));
        }
    }
    let (frequencies, levels): (Vec<f64>, Vec<f64>) = unique_points.into_iter().unzip();
    Ok(json!({"freq": frequencies, "spl": levels}))
}

fn after_initial_blank_record(csv_text: &str) -> Option<&str> {
    csv_text
        .strip_prefix("\r\n")
        .or_else(|| csv_text.strip_prefix('\n'))
        .or_else(|| csv_text.strip_prefix('\r'))
}

fn validate_field_sizes(record: &csv::StringRecord) -> Result<(), TargetCsvError> {
    if record
        .iter()
        .any(|field| field.chars().count() > MAX_TARGET_CSV_FIELD_CHARS)
    {
        return Err(TargetCsvError::FieldTooLarge);
    }
    Ok(())
}

fn selected_column(headers: &csv::StringRecord, aliases: &[&str]) -> Option<usize> {
    // DictReader builds a mapping in input order, so duplicate normalized
    // headers resolve to the last column. Alias priority then comes from the
    // ordered alias list rather than whichever matching column appears first.
    let normalized: Vec<String> = headers
        .iter()
        .map(|header| header.trim().to_lowercase())
        .collect();
    aliases
        .iter()
        .find_map(|alias| normalized.iter().rposition(|header| header == alias))
}

fn parse_f64(value: &str) -> Option<f64> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<f64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_csv_and_filters_nonfinite_rows() {
        assert_eq!(
            parse_target_csv("freq,spl\n 1000 , 80 \n2000,NaN\n").unwrap(),
            json!({"freq": [1000.0], "spl": [80.0]})
        );
        assert_eq!(
            parse_target_csv("frequency,spl\ninf,80\n").unwrap_err(),
            TargetCsvError::NoFinitePoints
        );
        assert_eq!(
            parse_target_csv("frequency,spl\n100,bad\n").unwrap_err(),
            TargetCsvError::InvalidNumber("bad".to_owned())
        );
    }

    #[test]
    fn rejects_input_above_the_documented_size_limit() {
        let oversized = "x".repeat(MAX_TARGET_CSV_BYTES + 1);
        assert_eq!(parse_target_csv(&oversized), Err(TargetCsvError::TooLarge));
    }

    #[test]
    fn enforces_field_limit_on_headers_and_rows_before_numeric_conversion() {
        let long_field = "é".repeat(MAX_TARGET_CSV_FIELD_CHARS + 1);
        let row_csv = format!("frequency,spl,note\ninvalid,70,{long_field}\n");
        assert_eq!(
            parse_target_csv(&row_csv),
            Err(TargetCsvError::FieldTooLarge)
        );
        let header_csv = format!("frequency,spl,{long_field}\n100,80,note\n");
        assert_eq!(
            parse_target_csv(&header_csv),
            Err(TargetCsvError::FieldTooLarge)
        );
        assert_eq!(
            TargetCsvError::FieldTooLarge.to_string(),
            "field larger than field limit (131072)"
        );
    }
}
