use super::helpers::ambiguous_headerless_error;
use super::helpers::coherence_sidecar_path;
use super::helpers::interpolate_coherence;
use super::helpers::is_header_parts;
use super::helpers::measurement_record;
use super::helpers::sort_curve_by_frequency;
use super::helpers::split_csv_line;
use super::helpers::split_header_columns;
use super::parse::parse_coherence_sidecar;
use super::read::read_stereo_curves_from_csv;
use super::types::CsvSchema;
use super::types::classify_csv_schema;
use ndarray::Array1;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// Load frequency response data from a CSV or text file
/// Expected formats:
/// - 2 columns: frequency, spl
/// - Stereo (named header, or headerless 4 columns
///   `freq_left, spl_left, freq_right, spl_right`): the two ears are aligned
///   on their actual frequency grids and averaged — see
///   [`read_stereo_curves_from_csv`] to keep both ears instead. Choosing
///   this entry point is the disambiguation for the headerless layout; the
///   generic [`read_curve_from_csv`] refuses it.
pub fn load_frequency_response(
    path: &PathBuf,
) -> Result<(Array1<f64>, Array1<f64>), Box<dyn std::error::Error>> {
    if let Ok(schema) = classify_csv_schema(path)
        && matches!(
            schema,
            CsvSchema::Stereo(_) | CsvSchema::AmbiguousHeaderless(4)
        )
    {
        let averaged = read_stereo_curves_from_csv(path)?.averaged();
        if averaged.freq.is_empty() {
            return Err("stereo CSV ears do not overlap in frequency".into());
        }
        averaged.validate("stereo frequency response")?;
        return Ok((averaged.freq, averaged.spl));
    }
    let file = File::open(path)
        .map_err(|error| format!("failed to open '{}': {error}", path.display()))?;
    let reader = BufReader::new(file);

    let mut frequencies = Vec::new();
    let mut spl_values = Vec::new();
    let mut freq_col: Option<usize> = None;
    let mut spl_col: Option<usize> = None;
    let mut header_parsed = false;

    for line in reader.lines() {
        let line = line?;
        let Some(line) = measurement_record(&line) else {
            continue;
        };

        let parts = split_csv_line(line);

        if !header_parsed {
            if is_header_parts(&parts) {
                let header_cols = split_header_columns(line);
                for (idx, col_name) in header_cols.iter().enumerate() {
                    let lower = col_name.trim_start_matches('\u{feff}').to_lowercase();
                    if lower.contains("noise_floor")
                        || lower == "coherence"
                        || lower.contains("phase")
                    {
                        continue;
                    }
                    if freq_col.is_none()
                        && (lower.contains("freq") || lower == "hz" || lower == "frequency_hz")
                    {
                        freq_col = Some(idx);
                    } else if spl_col.is_none()
                        && (lower.contains("spl")
                            || lower.contains("magnitude")
                            || lower.contains("mag")
                            || lower.contains("amplitude")
                            || lower.contains("level")
                            || lower.contains("gain")
                            || lower.contains("response")
                            || lower.contains("dbfs")
                            || lower == "db"
                            || lower.ends_with("_db"))
                    {
                        spl_col = Some(idx);
                    }
                }
                if spl_col.is_none() || freq_col == spl_col {
                    return Err(
                        "CSV header missing recognizable SPL/magnitude column or colliding with frequency column"
                            .into(),
                    );
                }
                header_parsed = true;
                continue;
            }
            if parts.len() < 2 && parts.first().is_some_and(|p| p.parse::<f64>().is_ok()) {
                return Err("missing SPL in measurement row".into());
            }
            if parts.len() >= 2 && parts.len() <= 3 {
                freq_col = Some(0);
                spl_col = Some(1);
            }
            header_parsed = true;
        }

        let freq_idx = freq_col.unwrap_or(0);
        let spl_idx = spl_col.unwrap_or(1);

        if parts.len() > freq_idx
            && let Ok(freq) = parts[freq_idx].parse::<f64>()
        {
            let spl = parts
                .get(spl_idx)
                .ok_or("missing SPL in measurement row")?
                .parse::<f64>()
                .map_err(|_| "invalid SPL in measurement row")?;
            if !freq.is_finite() || freq <= 0.0 || !spl.is_finite() {
                return Err(
                    "measurement frequency must be positive and frequency/SPL finite".into(),
                );
            }
            frequencies.push(freq);
            spl_values.push(spl);
        }
        // Stereo layouts never reach this loop: they are dispatched to the
        // aligned two-ear parser above. Row-wise averaging would mix SPL
        // values measured at different frequencies when the right-ear grid
        // is shifted.
    }

    if frequencies.is_empty() {
        return Err("No valid frequency response data found in file".into());
    }

    let curve = crate::Curve {
        freq: Array1::from_vec(frequencies),
        spl: Array1::from_vec(spl_values),
        ..Default::default()
    };
    curve.validate("frequency response")?;
    Ok((curve.freq, curve.spl))
}

/// Join an optional coherence sidecar onto response bins.
///
/// Returns `None` when no sidecar applies (non-capture filename or file
/// absent), keeping pre-sidecar captures working with `coherence: None`.
/// A present sidecar is interpolated linearly onto `freq` — never zipped
/// by index, the sidecar lives on its own Welch grid — and response bins
/// outside sidecar coverage get γ² = 0. Length match holds by
/// construction (`map` over `freq`).
///
/// # Errors
/// Rejects present-but-malformed sidecars; a corrupt sidecar fails the
/// load rather than silently degrading GD-Opt weighting.
pub(super) fn load_coherence_sidecar(
    path: &Path,
    freq: &Array1<f64>,
) -> Result<Option<Array1<f64>>, Box<dyn Error>> {
    let Some(sidecar) = coherence_sidecar_path(path) else {
        return Ok(None);
    };
    if !sidecar.is_file() {
        return Ok(None);
    }
    let (grid, gamma) = parse_coherence_sidecar(&sidecar)?;
    let joined: Vec<f64> = freq
        .iter()
        .map(|&frequency| interpolate_coherence(&grid, &gamma, frequency))
        .collect();
    Ok(Some(Array1::from(joined)))
}

/// Load driver measurement data from a CSV file.
///
/// # Arguments
/// * `path` - Path to the CSV file
///
/// # Returns
/// * `(frequencies, spl_values, phase?, coherence?, noise_floor_db?)`.
///   The three optional columns are populated when the matching
///   header is present and every row parses cleanly; otherwise `None`.
///
/// # CSV Format
/// Column discovery is header-name driven, so column order doesn't matter.
/// Recognised column names (case-insensitive):
/// - **freq**: `frequency_hz`, `frequency`, `freq`, or `hz`.
/// - **spl**: `spl`, `spl_db`, `magnitude`, or `db`.
/// - **phase**: `phase_deg` or any column name containing `phase`.
/// - **coherence**: `coherence` (γ² from the multi-sweep average,
///   added by GD-Opt v2 — see `docs/gd_opt_v2_plan.md` §2.4).
/// - **noise_floor_db**: `noise_floor_db` (per-bin noise-floor
///   estimate in dB, added by GD-Opt v2 §2.4).
///
/// Headerless CSVs default to positional columns: col 0 = freq,
/// col 1 = spl, col 2 = phase (if present). Coherence and noise-floor
/// columns require explicit headers. Headerless files with four or more
/// columns are refused as ambiguous: column 2 is phase here but the
/// right-ear frequency in a stereo file (see
/// [`read_stereo_curves_from_csv`]).
#[allow(clippy::type_complexity)]
pub fn load_driver_measurement(
    path: &PathBuf,
) -> Result<
    (
        Array1<f64>,
        Array1<f64>,
        Option<Array1<f64>>,
        Option<Array1<f64>>,
        Option<Array1<f64>>,
    ),
    Box<dyn std::error::Error>,
> {
    let curve = load_driver_measurement_curve(path)?;
    Ok((
        curve.freq,
        curve.spl,
        curve.phase,
        curve.coherence,
        curve.noise_floor_db,
    ))
}

/// Load a driver measurement CSV directly into a [`crate::Curve`], including
/// optional `thd_db` (or `thd_percent` converted to dB) and `compression_db`
/// columns alongside `phase`, `coherence`, and `noise_floor_db`.
pub fn load_driver_measurement_curve(
    path: &PathBuf,
) -> Result<crate::Curve, Box<dyn std::error::Error>> {
    let file = File::open(path)
        .map_err(|error| format!("failed to open '{}': {error}", path.display()))?;
    let reader = BufReader::new(file);

    let mut frequencies = Vec::new();
    let mut spl_values = Vec::new();
    let mut phase_values = Vec::new();
    let mut coherence_values = Vec::new();
    let mut noise_floor_values = Vec::new();
    let mut thd_db_values = Vec::new();
    let mut thd_percent_values = Vec::new();
    let mut compression_db_values = Vec::new();

    // Column indices (default to first 2-3 columns)
    let mut freq_col: Option<usize> = None;
    let mut spl_col: Option<usize> = None;
    let mut phase_col: Option<usize> = None;
    let mut phase_in_radians = false;
    let mut coherence_col: Option<usize> = None;
    let mut noise_floor_col: Option<usize> = None;
    let mut thd_db_col: Option<usize> = None;
    let mut thd_percent_col: Option<usize> = None;
    let mut compression_db_col: Option<usize> = None;
    let mut header_parsed = false;

    for line in reader.lines() {
        let line = line?;
        let Some(line) = measurement_record(&line) else {
            continue;
        };

        // Parse line (handle comma, tab, semicolon, and whitespace separation)
        let parts = split_csv_line(line);

        // Try to parse a header on the first meaningful record. Comments and
        // blank lines before it are deliberately ignored above.
        if !header_parsed {
            let is_header = is_header_parts(&parts);

            if is_header {
                // Parse header to find column indices
                let header_cols = split_header_columns(line);
                for (idx, col_name) in header_cols.iter().enumerate() {
                    let lower = col_name.trim_start_matches('\u{feff}').to_lowercase();
                    // Order matters — check the most specific names first.
                    // `noise_floor_db` contains `db`, so it must be checked
                    // before `spl_col`'s `db` fallback, otherwise `spl`
                    // would hijack it. Same for `coherence` vs any
                    // generic check.
                    if noise_floor_col.is_none() && lower.contains("noise_floor") {
                        noise_floor_col = Some(idx);
                    } else if thd_db_col.is_none() && lower == "thd_db" {
                        thd_db_col = Some(idx);
                    } else if thd_percent_col.is_none()
                        && (lower == "thd_percent" || lower == "thd_pct")
                    {
                        thd_percent_col = Some(idx);
                    } else if compression_db_col.is_none()
                        && (lower == "compression_db" || lower.contains("compression"))
                    {
                        compression_db_col = Some(idx);
                    } else if lower.starts_with("rt60")
                        || lower.starts_with("c50")
                        || lower.starts_with("c80")
                        || lower.contains("group_delay")
                    {
                        // Ignore auxiliary acoustic CSV columns so trailing `_db`
                        // names like `c50_db` or `c80_db` never hijack `spl_col`.
                    } else if coherence_col.is_none() && lower == "coherence" {
                        coherence_col = Some(idx);
                    } else if freq_col.is_none()
                        && (lower.contains("freq") || lower == "hz" || lower == "frequency_hz")
                    {
                        freq_col = Some(idx);
                    } else if phase_col.is_none()
                        && (lower.contains("phase") || lower == "phase_deg")
                    {
                        phase_col = Some(idx);
                        phase_in_radians = lower.contains("(rad")
                            || lower.ends_with("_rad")
                            || lower.ends_with(" rad")
                            || lower.contains("radian");
                    } else if spl_col.is_none()
                        && (lower.contains("spl")
                            || lower.contains("magnitude")
                            || lower.contains("mag")
                            || lower.contains("amplitude")
                            || lower.contains("level")
                            || lower.contains("gain")
                            || lower.contains("response")
                            || lower.contains("dbfs")
                            || lower == "db"
                            || lower == "spl_db"
                            || lower.ends_with("_db"))
                    {
                        spl_col = Some(idx);
                    }
                }
                if spl_col.is_none() || freq_col == spl_col {
                    return Err(
                        "CSV header missing recognizable SPL/magnitude column or colliding with frequency column"
                            .into(),
                    );
                }
                header_parsed = true;
                continue; // Skip header line
            }

            // No header found: four or more positional columns cannot be
            // distinguished from the stereo layout, so refuse instead of
            // fabricating phase from a right-ear frequency column.
            if parts.len() >= 4 {
                return Err(ambiguous_headerless_error(parts.len()));
            }
            if parts.len() >= 2 {
                freq_col = Some(0);
                spl_col = Some(1);
                if parts.len() >= 3 {
                    phase_col = Some(2);
                }
            }
            header_parsed = true;
        }

        // Use default columns if not set
        let freq_idx = freq_col.unwrap_or(0);
        let spl_idx = spl_col.unwrap_or(1);

        // Parse data
        if parts.len() > freq_idx
            && let Ok(freq) = parts[freq_idx].parse::<f64>()
        {
            let spl = parts
                .get(spl_idx)
                .ok_or("missing SPL in measurement row")?
                .parse::<f64>()
                .map_err(|_| "invalid SPL in measurement row")?;
            if !freq.is_finite() || freq <= 0.0 || !spl.is_finite() {
                return Err(
                    "measurement frequency must be positive and frequency/SPL finite".into(),
                );
            }
            frequencies.push(freq);
            spl_values.push(spl);

            // Parse phase if available
            if let Some(phase_idx) = phase_col {
                let phase = parts
                    .get(phase_idx)
                    .ok_or("missing phase in measurement row")?
                    .parse::<f64>()
                    .map_err(|_| "invalid phase in measurement row")?;
                if !phase.is_finite() {
                    return Err("measurement phase must be finite".into());
                }
                phase_values.push(if phase_in_radians {
                    phase.to_degrees()
                } else {
                    phase
                });
            }
            // Parse coherence if available
            if let Some(coh_idx) = coherence_col {
                let coherence = parts
                    .get(coh_idx)
                    .ok_or("missing coherence in measurement row")?
                    .parse::<f64>()
                    .map_err(|_| "invalid coherence in measurement row")?;
                if !coherence.is_finite() || !(0.0..=1.0).contains(&coherence) {
                    return Err("measurement coherence must be between zero and one".into());
                }
                coherence_values.push(coherence);
            }
            // Parse noise_floor_db if available
            if let Some(nf_idx) = noise_floor_col
                && parts.len() > nf_idx
                && let Ok(nf) = parts[nf_idx].parse::<f64>()
            {
                if !nf.is_finite() {
                    return Err("measurement noise floor must be finite".into());
                }
                noise_floor_values.push(nf);
            }
            if let Some(thd_idx) = thd_db_col
                && parts.len() > thd_idx
                && let Ok(val) = parts[thd_idx].parse::<f64>()
                && val.is_finite()
            {
                thd_db_values.push(val);
            }
            if let Some(pct_idx) = thd_percent_col
                && parts.len() > pct_idx
                && let Ok(pct) = parts[pct_idx].parse::<f64>()
                && pct.is_finite()
                && pct >= 0.0
            {
                let ratio = (pct / 100.0).max(1e-6);
                thd_percent_values.push(20.0 * ratio.log10());
            }
            if let Some(comp_idx) = compression_db_col
                && parts.len() > comp_idx
                && let Ok(comp) = parts[comp_idx].parse::<f64>()
                && comp.is_finite()
            {
                compression_db_values.push(comp);
            }
        }
    }

    if frequencies.is_empty() {
        return Err("No valid driver measurement data found in file".into());
    }

    let phase = if !phase_values.is_empty() && phase_values.len() == frequencies.len() {
        Some(Array1::from_vec(phase_values))
    } else {
        None
    };
    let coherence = if !coherence_values.is_empty() && coherence_values.len() == frequencies.len() {
        Some(Array1::from_vec(coherence_values))
    } else {
        None
    };
    let noise_floor_db =
        if !noise_floor_values.is_empty() && noise_floor_values.len() == frequencies.len() {
            Some(Array1::from_vec(noise_floor_values))
        } else {
            None
        };
    let thd_db = if !thd_db_values.is_empty() && thd_db_values.len() == frequencies.len() {
        Some(Array1::from_vec(thd_db_values))
    } else if !thd_percent_values.is_empty() && thd_percent_values.len() == frequencies.len() {
        Some(Array1::from_vec(thd_percent_values))
    } else {
        None
    };
    let compression_db =
        if !compression_db_values.is_empty() && compression_db_values.len() == frequencies.len() {
            Some(Array1::from_vec(compression_db_values))
        } else {
            None
        };

    let mut curve = crate::Curve {
        freq: Array1::from_vec(frequencies),
        spl: Array1::from_vec(spl_values),
        phase,
        coherence,
        noise_floor_db,
        thd_db,
        compression_db,
        ..Default::default()
    };
    sort_curve_by_frequency(&mut curve)?;
    curve.validate("driver measurement")?;
    Ok(curve)
}
