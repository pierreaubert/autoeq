
use super::helpers::is_header_parts;
use super::helpers::measurement_record;
use super::helpers::split_csv_line;
use super::helpers::split_header_columns;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Column assignment of a recognized stereo layout. `freq_right: None`
/// means both ears share the single frequency column.
#[derive(Debug, Clone, Copy)]
pub(super) struct StereoColumns {
    pub(super) freq_left: usize,
    pub(super) spl_left: usize,
    pub(super) freq_right: Option<usize>,
    pub(super) spl_right: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum CsvSchema {
    /// Single-curve driver layout (named header, or headerless 2–3 columns).
    Driver,
    Stereo(StereoColumns),
    /// Headerless with this many columns: the layout cannot be told apart
    /// from driver-plus-phase (or wider positional variants) by schema.
    AmbiguousHeaderless(usize),
}

/// Classify a CSV by its first meaningful line.
///
/// Dispatch is by recognized header/schema only. A headerless file with
/// four or more columns is ambiguous — column three is the right-ear
/// frequency in the stereo layout and phase in the driver layout — so it
/// is reported as such instead of being guessed.
pub(super) fn classify_csv_schema(path: &Path) -> Result<CsvSchema, Box<dyn Error>> {
    let file = File::open(path)
        .map_err(|error| format!("failed to open '{}': {error}", path.display()))?;
    for line in BufReader::new(file).lines() {
        let line = line?;
        let Some(line) = measurement_record(&line) else {
            continue;
        };
        let parts = split_csv_line(line);
        if !is_header_parts(&parts) {
            return Ok(if parts.len() >= 4 {
                CsvSchema::AmbiguousHeaderless(parts.len())
            } else {
                CsvSchema::Driver
            });
        }
        let header_cols = split_header_columns(line);
        let lower_parts: Vec<String> = header_cols
            .iter()
            .map(|part| part.trim_start_matches('\u{feff}').to_lowercase())
            .collect();
        let has_explicit_freq = lower_parts.iter().any(|name| name.contains("freq"));
        let has_explicit_spl = lower_parts.iter().any(|name| {
            !name.contains("noise_floor")
                && !name.contains("phase")
                && name != "coherence"
                && (name.contains("spl")
                    || name.contains("magnitude")
                    || name.contains("amplitude")
                    || name.contains("level")
                    || name.contains("gain")
                    || name.contains("response")
                    || name.contains("dbfs"))
        });
        let freq_cols: Vec<usize> = lower_parts
            .iter()
            .enumerate()
            .filter_map(|(index, name)| {
                (name.contains("freq") || (!has_explicit_freq && name == "hz")).then_some(index)
            })
            .collect();
        let spl_cols: Vec<usize> = lower_parts
            .iter()
            .enumerate()
            .filter_map(|(index, name)| {
                (!name.contains("noise_floor")
                    && !name.contains("phase")
                    && name != "coherence"
                    && (name.contains("spl")
                        || name.contains("magnitude")
                        || name.contains("amplitude")
                        || name.contains("level")
                        || name.contains("gain")
                        || name.contains("response")
                        || name.contains("dbfs")
                        || (!has_explicit_spl && name == "db")))
                    .then_some(index)
            })
            .collect();
        return Ok(match (freq_cols.len(), spl_cols.len()) {
            (2.., 2..) => CsvSchema::Stereo(StereoColumns {
                freq_left: freq_cols[0],
                spl_left: spl_cols[0],
                freq_right: Some(freq_cols[1]),
                spl_right: spl_cols[1],
            }),
            (1, 2..) => CsvSchema::Stereo(StereoColumns {
                freq_left: freq_cols[0],
                spl_left: spl_cols[0],
                freq_right: None,
                spl_right: spl_cols[1],
            }),
            _ => CsvSchema::Driver,
        });
    }
    Ok(CsvSchema::Driver)
}
