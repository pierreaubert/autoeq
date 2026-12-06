
use super::load::load_coherence_sidecar;
use super::load::load_driver_measurement;
use super::helpers::ambiguous_headerless_error;
use super::helpers::sort_curve_by_frequency;
use super::parse::parse_stereo_curves;
use super::stereo_curves::StereoCurves;
use super::types::CsvSchema;
use super::types::StereoColumns;
use super::types::classify_csv_schema;
use crate::{Curve, MeasurementOrigin, MeasurementRecord};
use std::error::Error;
use std::path::{Path, PathBuf};

/// Read both ears of a stereo CSV, each preserved on its own grid.
///
/// Accepts a named stereo header (`freq_left,spl_left,freq_right,spl_right`
/// or a shared-grid `frequency,spl_left,spl_right`) and the headerless
/// 4-column layout — calling this entry point is the disambiguation the
/// generic [`read_curve_from_csv`] requires for headerless data. Use
/// [`StereoCurves::averaged`] for the aligned single-curve aggregation.
pub fn read_stereo_curves_from_csv(path: &Path) -> Result<StereoCurves, Box<dyn Error>> {
    match classify_csv_schema(path)? {
        CsvSchema::Stereo(columns) => parse_stereo_curves(path, columns),
        CsvSchema::AmbiguousHeaderless(4) => parse_stereo_curves(
            path,
            StereoColumns {
                freq_left: 0,
                spl_left: 1,
                freq_right: Some(2),
                spl_right: 3,
            },
        ),
        CsvSchema::AmbiguousHeaderless(columns) => Err(ambiguous_headerless_error(columns)),
        CsvSchema::Driver => Err("not a stereo CSV: no second ear in the recognized schema".into()),
    }
}

/// Read a frequency response curve from a CSV file.
///
/// After loading the raw columns, calls [`crate::Curve::decompose_into_cache`]
/// to populate `min_phase`, `excess_phase`, and `excess_delay_ms` when phase
/// data is present. These derived fields are **not** persisted to CSV — they
/// are always recomputed at load time so the decomposition algorithm can
/// evolve without requiring a re-export (§2.4 and §2.11 Q3 of
/// `docs/gd_opt_v2_plan.md`). When phase is absent the cache fields stay
/// `None`.
///
/// # Arguments
/// * `path` - Path to the CSV file
///
/// # CSV Format
/// The CSV file should have a header row with "frequency" and "spl" columns,
/// followed by rows of frequency (Hz) and SPL (dB) values.
pub fn read_curve_from_csv(path: &PathBuf) -> Result<Curve, Box<dyn Error>> {
    // Dispatch by recognized schema first: a stereo file must never be
    // misread as a driver file (right-ear frequency taken as phase), and an
    // ambiguous headerless layout must be refused rather than guessed.
    // A stereo schema is aggregated only here, at the single-curve entry
    // point; `read_stereo_curves_from_csv` preserves both ears.
    let mut curve = match classify_csv_schema(path)? {
        CsvSchema::Stereo(columns) => {
            let averaged = parse_stereo_curves(path, columns)?.averaged();
            if averaged.freq.is_empty() {
                return Err("stereo CSV ears do not overlap in frequency".into());
            }
            averaged
        }
        CsvSchema::AmbiguousHeaderless(columns) => {
            return Err(ambiguous_headerless_error(columns));
        }
        CsvSchema::Driver => {
            let (freq, spl, phase, coherence, noise_floor_db) = load_driver_measurement(path)?;
            crate::Curve {
                freq,
                spl,
                phase,
                coherence,
                noise_floor_db,
                ..Default::default()
            }
        }
    };
    sort_curve_by_frequency(&mut curve)?;
    // Capture coherence sidecar: join only when no explicit coherence
    // column was parsed, so GD-Opt extended CSVs keep their own values.
    if curve.coherence.is_none() {
        curve.coherence = load_coherence_sidecar(path, &curve.freq)?;
    }
    curve.validate("CSV measurement")?;
    // GD-1d: populate min-phase / excess-phase cache at the disk-load boundary.
    // No-op when phase is absent or arrays disagree in length.
    curve.decompose_into_cache();
    Ok(curve)
}

/// Read a CSV into a tracked measurement record. The curve-only
/// [`read_curve_from_csv`] adapter remains available for legacy callers.
pub fn read_record_from_csv(path: &PathBuf) -> Result<MeasurementRecord, Box<dyn Error>> {
    let curve = read_curve_from_csv(path)?;
    MeasurementRecord::from_source_path(curve, MeasurementOrigin::Csv, path)
        .map_err(|error| error.into())
}
