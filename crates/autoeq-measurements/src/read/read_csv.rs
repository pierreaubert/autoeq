use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::{Curve, MeasurementOrigin, MeasurementRecord};
use ndarray::Array1;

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
        return Ok((averaged.freq, averaged.spl));
    }
    let file = File::open(path)
        .map_err(|error| format!("failed to open '{}': {error}", path.display()))?;
    let reader = BufReader::new(file);

    let mut frequencies = Vec::new();
    let mut spl_values = Vec::new();
    let mut detected_columns = 0;

    for (line_num, line) in reader.lines().enumerate() {
        let line = line?;
        let line = line.trim();

        // Skip empty lines and comments
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }

        // Skip header if it contains text
        if line_num == 0 && (line.contains("freq") || line.contains("Freq") || line.contains("Hz"))
        {
            continue;
        }

        // Parse line (handle both comma and whitespace separation)
        let parts: Vec<&str> = if line.contains(',') {
            line.split(',').map(|s| s.trim()).collect()
        } else {
            line.split_whitespace().collect()
        };

        // Detect number of columns on first data line
        if detected_columns == 0 && parts.len() >= 2 {
            detected_columns = parts.len();
        }

        if detected_columns == 2
            && parts.len() >= 2
            && let (Ok(freq), Ok(spl)) = (parts[0].parse::<f64>(), parts[1].parse::<f64>())
        {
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

    Ok((Array1::from_vec(frequencies), Array1::from_vec(spl_values)))
}

/// Both ears of a stereo measurement, each on its own measured grid.
#[derive(Debug, Clone)]
pub struct StereoCurves {
    pub left: Curve,
    pub right: Curve,
}

impl StereoCurves {
    /// Average the two ears in dB on the left grid, restricted to the
    /// frequency overlap of both ears. The right ear is resampled onto the
    /// left grid in log-frequency space from its actual grid — never zipped
    /// by row — so a shifted right-ear grid cannot mix SPL values measured
    /// at different frequencies. Returns an empty curve when the ears do
    /// not overlap. Phase is never fabricated: the average carries none.
    pub fn averaged(&self) -> Curve {
        let (Some(&right_min), Some(&right_max)) =
            (self.right.freq.first(), self.right.freq.last())
        else {
            return Curve::default();
        };
        let kept: Vec<usize> = self
            .left
            .freq
            .iter()
            .enumerate()
            .filter_map(|(index, &frequency)| {
                (frequency >= right_min && frequency <= right_max).then_some(index)
            })
            .collect();
        if kept.is_empty() {
            return Curve::default();
        }
        let frequencies = Array1::from_iter(kept.iter().map(|&index| self.left.freq[index]));
        let right_on_left = super::interpolate::interpolate_log_space(&frequencies, &self.right);
        let spl = Array1::from_iter(
            kept.iter()
                .zip(right_on_left.spl.iter())
                .map(|(&index, &right_spl)| (self.left.spl[index] + right_spl) / 2.0),
        );
        Curve {
            freq: frequencies,
            spl,
            resolution: Some(self.left.retained_resolution()),
            ..Default::default()
        }
    }
}

/// Column assignment of a recognized stereo layout. `freq_right: None`
/// means both ears share the single frequency column.
#[derive(Debug, Clone, Copy)]
struct StereoColumns {
    freq_left: usize,
    spl_left: usize,
    freq_right: Option<usize>,
    spl_right: usize,
}

#[derive(Debug, Clone, Copy)]
enum CsvSchema {
    /// Single-curve driver layout (named header, or headerless 2–3 columns).
    Driver,
    Stereo(StereoColumns),
    /// Headerless with this many columns: the layout cannot be told apart
    /// from driver-plus-phase (or wider positional variants) by schema.
    AmbiguousHeaderless(usize),
}

fn split_csv_line(line: &str) -> Vec<&str> {
    if line.contains(',') {
        line.split(',').map(str::trim).collect()
    } else {
        line.split_whitespace().collect()
    }
}

fn measurement_record(line: &str) -> Option<&str> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
        return None;
    }
    if let Some(comment) = line.strip_prefix('*') {
        let comment = comment.trim();
        let parts = split_csv_line(comment);
        return (parts.len() >= 2
            && parts[0].eq_ignore_ascii_case("freq(hz)")
            && parts[1].eq_ignore_ascii_case("spl(db)"))
        .then_some(comment);
    }
    Some(line)
}

fn is_header_parts(parts: &[&str]) -> bool {
    parts.iter().any(|part| {
        let lower = part.trim_start_matches('\u{feff}').to_lowercase();
        lower.contains("freq")
            || lower.contains("hz")
            || lower.contains("spl")
            || lower.contains("phase")
            || lower.contains("db")
            || lower.contains("coherence")
            || lower.contains("noise_floor")
    })
}

/// Classify a CSV by its first meaningful line.
///
/// Dispatch is by recognized header/schema only. A headerless file with
/// four or more columns is ambiguous — column three is the right-ear
/// frequency in the stereo layout and phase in the driver layout — so it
/// is reported as such instead of being guessed.
fn classify_csv_schema(path: &Path) -> Result<CsvSchema, Box<dyn Error>> {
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
        let columns = |kind: fn(&str) -> bool| -> Vec<usize> {
            parts
                .iter()
                .enumerate()
                .filter_map(|(index, part)| {
                    kind(&part.trim_start_matches('\u{feff}').to_lowercase()).then_some(index)
                })
                .collect()
        };
        let freq_cols = columns(|name| name.contains("freq") || name == "hz");
        let spl_cols = columns(|name| {
            !name.contains("noise_floor")
                && (name.contains("spl") || name.contains("magnitude") || name == "db")
        });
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

fn ambiguous_headerless_error(columns: usize) -> Box<dyn Error> {
    format!(
        "ambiguous headerless {columns}-column CSV: column 3 is phase in a driver \
         file and the right-ear frequency in a stereo file; add a header \
         (frequency,spl,phase or freq_left,spl_left,freq_right,spl_right) or use \
         read_stereo_curves_from_csv / load_frequency_response for stereo data"
    )
    .into()
}

fn parse_stereo_curves(
    path: &Path,
    columns: StereoColumns,
) -> Result<StereoCurves, Box<dyn Error>> {
    let file = File::open(path)
        .map_err(|error| format!("failed to open '{}': {error}", path.display()))?;
    let (mut left_freq, mut left_spl, mut right_freq, mut right_spl) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut first_meaningful = true;
    for line in BufReader::new(file).lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let parts = split_csv_line(line);
        if first_meaningful {
            first_meaningful = false;
            if is_header_parts(&parts) {
                continue;
            }
        }
        // Each ear is parsed independently: a missing or non-finite cell
        // drops that ear's point only, never the other ear's evidence.
        let point = |freq_col: usize, spl_col: usize| -> Option<(f64, f64)> {
            let frequency: f64 = parts.get(freq_col)?.parse().ok()?;
            let spl: f64 = parts.get(spl_col)?.parse().ok()?;
            (frequency.is_finite() && spl.is_finite()).then_some((frequency, spl))
        };
        if let Some((frequency, spl)) = point(columns.freq_left, columns.spl_left) {
            left_freq.push(frequency);
            left_spl.push(spl);
        }
        if let Some((frequency, spl)) = point(
            columns.freq_right.unwrap_or(columns.freq_left),
            columns.spl_right,
        ) {
            right_freq.push(frequency);
            right_spl.push(spl);
        }
    }
    if left_freq.is_empty() || right_freq.is_empty() {
        return Err("stereo CSV needs at least one valid row per ear".into());
    }
    let mut left = Curve {
        freq: Array1::from_vec(left_freq),
        spl: Array1::from_vec(left_spl),
        ..Default::default()
    };
    let mut right = Curve {
        freq: Array1::from_vec(right_freq),
        spl: Array1::from_vec(right_spl),
        ..Default::default()
    };
    sort_curve_by_frequency(&mut left)?;
    sort_curve_by_frequency(&mut right)?;
    Ok(StereoCurves { left, right })
}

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
        CsvSchema::Driver => match load_driver_measurement(path) {
            Ok((freq, spl, phase, coherence, noise_floor_db)) => crate::Curve {
                freq,
                spl,
                phase,
                coherence,
                noise_floor_db,
                ..Default::default()
            },
            Err(_) => {
                // Fallback to load_frequency_response (legacy 2-column files)
                let result = load_frequency_response(path)?;
                crate::Curve {
                    freq: Array1::from(result.0),
                    spl: Array1::from(result.1),
                    phase: None,
                    ..Default::default()
                }
            }
        },
    };
    sort_curve_by_frequency(&mut curve)?;
    // Capture coherence sidecar: join only when no explicit coherence
    // column was parsed, so GD-Opt extended CSVs keep their own values.
    if curve.coherence.is_none() {
        curve.coherence = load_coherence_sidecar(path, &curve.freq)?;
    }
    // GD-1d: populate min-phase / excess-phase cache at the disk-load boundary.
    // No-op when phase is absent or arrays disagree in length.
    curve.decompose_into_cache();
    Ok(curve)
}

fn sort_curve_by_frequency(curve: &mut crate::Curve) -> Result<(), Box<dyn Error>> {
    if curve.freq.iter().any(|frequency| !frequency.is_finite()) {
        return Err("CSV frequency values must be finite".into());
    }
    let mut order: Vec<usize> = (0..curve.freq.len()).collect();
    order.sort_by(|&left, &right| curve.freq[left].total_cmp(&curve.freq[right]));
    if order
        .windows(2)
        .any(|pair| curve.freq[pair[0]] == curve.freq[pair[1]])
    {
        return Err("CSV frequency values must be strictly monotonic".into());
    }
    let reorder = |values: &ndarray::Array1<f64>| {
        ndarray::Array1::from_iter(order.iter().map(|&index| values[index]))
    };
    curve.freq = reorder(&curve.freq);
    curve.spl = reorder(&curve.spl);
    if let Some(values) = curve.phase.take() {
        curve.phase = (values.len() == order.len()).then(|| reorder(&values));
    }
    if let Some(values) = curve.coherence.take() {
        curve.coherence = (values.len() == order.len()).then(|| reorder(&values));
    }
    if let Some(values) = curve.noise_floor_db.take() {
        curve.noise_floor_db = (values.len() == order.len()).then(|| reorder(&values));
    }
    Ok(())
}

/// Sibling coherence sidecar for a SOTF Capture response file, if the name
/// follows the capture convention.
///
/// Capture emits `take-XXX-phase.csv` (`frequency_hz,spl_db,phase_deg`) and
/// `take-XXX-response.csv` (`frequency_hz,spl_db`) next to
/// `take-XXX-coherence.csv` (`frequency_hz,coherence`, Welch γ² on its own
/// ~1 Hz grid). Only these suffixed stems trigger the lookup; every other
/// filename yields `None` so target curves and third-party CSVs never
/// change behavior.
fn coherence_sidecar_path(path: &Path) -> Option<PathBuf> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".csv")?;
    let base = stem
        .strip_suffix("-phase")
        .or_else(|| stem.strip_suffix("-response"))?;
    let mut sidecar = path.to_path_buf();
    sidecar.set_file_name(format!("{base}-coherence.csv"));
    Some(sidecar)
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
fn load_coherence_sidecar(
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

/// Parse a `frequency_hz,coherence` sidecar into ascending grid/gamma vectors.
///
/// # Errors
/// Rejects header mismatches, non-finite or ragged rows, γ² outside
/// [0, 1], non-ascending frequencies, and fewer than two rows.
fn parse_coherence_sidecar(path: &Path) -> Result<(Vec<f64>, Vec<f64>), Box<dyn Error>> {
    let file = File::open(path)?;
    let mut lines = BufReader::new(file).lines();
    let header = lines.next().transpose()?.unwrap_or_default();
    if header.trim() != "frequency_hz,coherence" {
        return Err("coherence sidecar must start with frequency_hz,coherence".into());
    }
    let mut grid = Vec::new();
    let mut gamma = Vec::new();
    for line in lines {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let mut cells = line.split(',');
        let frequency: f64 = cells
            .next()
            .ok_or("coherence sidecar row needs two columns")?
            .trim()
            .parse()?;
        let value: f64 = cells
            .next()
            .ok_or("coherence sidecar row needs two columns")?
            .trim()
            .parse()?;
        if cells.next().is_some() {
            return Err("coherence sidecar row needs two columns".into());
        }
        if !frequency.is_finite() || !value.is_finite() {
            return Err("coherence sidecar values must be finite".into());
        }
        if !(0.0..=1.0).contains(&value) {
            return Err("coherence sidecar gamma must be within [0, 1]".into());
        }
        if grid.last().is_some_and(|&last| frequency <= last) {
            return Err("coherence sidecar frequencies must ascend".into());
        }
        grid.push(frequency);
        gamma.push(value);
    }
    if grid.len() < 2 {
        return Err("coherence sidecar needs at least two rows".into());
    }
    Ok((grid, gamma))
}

/// Linear γ² interpolation; out-of-coverage frequencies score 0.
fn interpolate_coherence(grid: &[f64], gamma: &[f64], frequency: f64) -> f64 {
    let last = grid.len() - 1;
    if !frequency.is_finite() || frequency < grid[0] || frequency > grid[last] {
        return 0.0;
    }
    if frequency == grid[last] {
        return gamma[last];
    }
    // Invariant: frequency < grid[last], so the partition point is a valid
    // upper index with a lower neighbor.
    let upper = grid.partition_point(|&edge| edge <= frequency);
    let lower = upper - 1;
    let span = grid[upper] - grid[lower];
    let weight = (frequency - grid[lower]) / span;
    gamma[lower] + weight * (gamma[upper] - gamma[lower])
}

/// Read a CSV into a tracked measurement record. The curve-only
/// [`read_curve_from_csv`] adapter remains available for legacy callers.
pub fn read_record_from_csv(path: &PathBuf) -> Result<MeasurementRecord, Box<dyn Error>> {
    let curve = read_curve_from_csv(path)?;
    MeasurementRecord::from_source_path(curve, MeasurementOrigin::Csv, path)
        .map_err(|error| error.into())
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
    let file = File::open(path)
        .map_err(|error| format!("failed to open '{}': {error}", path.display()))?;
    let reader = BufReader::new(file);

    let mut frequencies = Vec::new();
    let mut spl_values = Vec::new();
    let mut phase_values = Vec::new();
    let mut coherence_values = Vec::new();
    let mut noise_floor_values = Vec::new();

    // Column indices (default to first 2-3 columns)
    let mut freq_col: Option<usize> = None;
    let mut spl_col: Option<usize> = None;
    let mut phase_col: Option<usize> = None;
    let mut coherence_col: Option<usize> = None;
    let mut noise_floor_col: Option<usize> = None;
    let mut header_parsed = false;

    for line in reader.lines() {
        let line = line?;
        let Some(line) = measurement_record(&line) else {
            continue;
        };

        // Parse line (handle both comma and whitespace separation)
        let parts: Vec<&str> = if line.contains(',') {
            line.split(',').map(|s| s.trim()).collect()
        } else {
            line.split_whitespace().collect()
        };

        // Try to parse a header on the first meaningful record. Comments and
        // blank lines before it are deliberately ignored above.
        if !header_parsed {
            let is_header = parts.iter().any(|p| {
                let lower = p.trim_start_matches('\u{feff}').to_lowercase();
                lower.contains("freq")
                    || lower.contains("hz")
                    || lower.contains("spl")
                    || lower.contains("phase")
                    || lower.contains("db")
                    || lower.contains("coherence")
                    || lower.contains("noise_floor")
            });

            if is_header {
                // Parse header to find column indices
                for (idx, col_name) in parts.iter().enumerate() {
                    let lower = col_name.trim_start_matches('\u{feff}').to_lowercase();
                    // Order matters — check the most specific names first.
                    // `noise_floor_db` contains `db`, so it must be checked
                    // before `spl_col`'s `db` fallback, otherwise `spl`
                    // would hijack it. Same for `coherence` vs any
                    // generic check.
                    if noise_floor_col.is_none() && lower.contains("noise_floor") {
                        noise_floor_col = Some(idx);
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
                    } else if spl_col.is_none()
                        && (lower.contains("spl")
                            || lower.contains("magnitude")
                            || lower == "db"
                            || lower == "spl_db")
                    {
                        spl_col = Some(idx);
                    }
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
            && parts.len() > spl_idx
            && let (Ok(freq), Ok(spl)) = (
                parts[freq_idx].parse::<f64>(),
                parts[spl_idx].parse::<f64>(),
            )
        {
            frequencies.push(freq);
            spl_values.push(spl);

            // Parse phase if available
            if let Some(phase_idx) = phase_col
                && parts.len() > phase_idx
                && let Ok(phase) = parts[phase_idx].parse::<f64>()
            {
                phase_values.push(phase);
            }
            // Parse coherence if available
            if let Some(coh_idx) = coherence_col
                && parts.len() > coh_idx
                && let Ok(coh) = parts[coh_idx].parse::<f64>()
            {
                coherence_values.push(coh);
            }
            // Parse noise_floor_db if available
            if let Some(nf_idx) = noise_floor_col
                && parts.len() > nf_idx
                && let Ok(nf) = parts[nf_idx].parse::<f64>()
            {
                noise_floor_values.push(nf);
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

    Ok((
        Array1::from_vec(frequencies),
        Array1::from_vec(spl_values),
        phase,
        coherence,
        noise_floor_db,
    ))
}

#[cfg(test)]
mod gd_v2_tests {
    use super::*;
    use std::io::Write;
    use tempfile::{NamedTempFile, tempdir};

    fn write_tmp(csv: &str) -> NamedTempFile {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(csv.as_bytes()).unwrap();
        f.flush().unwrap();
        f
    }

    fn write_named(dir: &std::path::Path, name: &str, csv: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, csv).unwrap();
        path
    }

    #[test]
    fn coherence_sidecar_joins_onto_response_bins() {
        let dir = tempdir().unwrap();
        // Response grid deliberately offset from the ~1 Hz sidecar grid.
        let response = write_named(
            dir.path(),
            "take-004-phase.csv",
            "frequency_hz,spl_db,phase_deg\n10,0.0,0\n15,1.0,5\n30,2.0,10\n",
        );
        write_named(
            dir.path(),
            "take-004-coherence.csv",
            "frequency_hz,coherence\n10,1.0\n20,0.5\n30,0.0\n",
        );
        let curve = read_curve_from_csv(&response).unwrap();
        let coherence = curve.coherence.expect("sidecar joined");
        assert_eq!(coherence.len(), 3);
        assert!((coherence[0] - 1.0).abs() < 1e-12);
        assert!((coherence[1] - 0.75).abs() < 1e-12);
        assert!((coherence[2] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn coherence_sidecar_scores_out_of_coverage_bins_zero() {
        let dir = tempdir().unwrap();
        let response = write_named(
            dir.path(),
            "take-004-response.csv",
            "frequency_hz,spl_db\n5,-1.0\n25,3.0\n",
        );
        write_named(
            dir.path(),
            "take-004-coherence.csv",
            "frequency_hz,coherence\n10,1.0\n20,0.5\n",
        );
        let curve = read_curve_from_csv(&response).unwrap();
        let coherence = curve.coherence.expect("sidecar joined");
        assert_eq!(coherence.len(), 2);
        assert!((coherence[0] - 0.0).abs() < 1e-12);
        assert!((coherence[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn missing_coherence_sidecar_keeps_none() {
        let dir = tempdir().unwrap();
        let response = write_named(
            dir.path(),
            "take-004-phase.csv",
            "frequency_hz,spl_db,phase_deg\n10,0.0,0\n20,1.0,5\n",
        );
        let curve = read_curve_from_csv(&response).unwrap();
        assert!(curve.coherence.is_none());
    }

    #[test]
    fn corrupt_coherence_sidecar_fails_closed() {
        let dir = tempdir().unwrap();
        let response = write_named(
            dir.path(),
            "take-004-phase.csv",
            "frequency_hz,spl_db,phase_deg\n10,0.0,0\n20,1.0,5\n",
        );
        write_named(
            dir.path(),
            "take-004-coherence.csv",
            "frequency_hz,coherence\n10,1.5\n20,0.5\n",
        );
        assert!(read_curve_from_csv(&response).is_err());
    }

    #[test]
    fn explicit_coherence_column_is_not_overridden_by_sidecar() {
        let dir = tempdir().unwrap();
        let response = write_named(
            dir.path(),
            "take-004-phase.csv",
            "frequency_hz,spl_db,phase_deg,coherence\n10,0.0,0,0.9\n20,1.0,5,0.8\n",
        );
        write_named(
            dir.path(),
            "take-004-coherence.csv",
            "frequency_hz,coherence\n10,0.1\n20,0.2\n",
        );
        let curve = read_curve_from_csv(&response).unwrap();
        let coherence = curve.coherence.expect("column coherence kept");
        assert!((coherence[0] - 0.9).abs() < 1e-12);
    }

    #[test]
    fn non_capture_filenames_ignore_sidecars() {
        let dir = tempdir().unwrap();
        let response = write_named(dir.path(), "target.csv", "frequency,spl\n10,0.0\n20,1.0\n");
        write_named(
            dir.path(),
            "target-coherence.csv",
            "frequency_hz,coherence\n10,0.1\n20,0.2\n",
        );
        let curve = read_curve_from_csv(&response).unwrap();
        assert!(curve.coherence.is_none());
    }

    #[test]
    fn legacy_three_column_csv_still_loads() {
        let csv = "frequency,spl,phase\n20,0.0,10\n200,1.0,20\n2000,2.0,30\n";
        let f = write_tmp(csv);
        let curve = read_curve_from_csv(&f.path().to_path_buf()).unwrap();
        assert_eq!(curve.freq.len(), 3);
        assert_eq!(curve.spl.len(), 3);
        assert!(curve.phase.is_some());
        assert_eq!(curve.phase.as_ref().unwrap().len(), 3);
        assert!(curve.coherence.is_none());
        assert!(curve.noise_floor_db.is_none());
    }

    #[test]
    fn gd_v2_extended_csv_populates_coherence_and_noise_floor() {
        let csv = "\
frequency,spl,phase,coherence,noise_floor_db
20,0.0,10,0.95,-45
200,1.0,20,0.98,-50
2000,2.0,30,0.99,-55
";
        let f = write_tmp(csv);
        let curve = read_curve_from_csv(&f.path().to_path_buf()).unwrap();
        assert_eq!(curve.freq.len(), 3);
        assert_eq!(curve.spl.len(), 3);
        assert_eq!(curve.phase.as_ref().unwrap().len(), 3);
        let coh = curve.coherence.expect("coherence populated");
        assert_eq!(coh.len(), 3);
        assert!((coh[0] - 0.95).abs() < 1e-9);
        let nf = curve.noise_floor_db.expect("noise_floor_db populated");
        assert_eq!(nf.len(), 3);
        assert!((nf[2] + 55.0).abs() < 1e-9);
        // GD-1d: derived fields are now populated at load time when phase is present.
        assert!(curve.min_phase.is_some(), "min_phase populated by GD-1d");
        assert!(
            curve.excess_phase.is_some(),
            "excess_phase populated by GD-1d"
        );
        assert!(
            curve.excess_delay_ms.is_some(),
            "excess_delay_ms populated by GD-1d"
        );
    }

    #[test]
    fn column_order_is_header_driven() {
        // Coherence before freq; noise_floor_db before phase. The parser
        // must key off names, not positions.
        let csv = "\
coherence,frequency,noise_floor_db,phase,spl
0.9,20,-45,10,0.0
0.95,200,-50,20,1.0
";
        let f = write_tmp(csv);
        let curve = read_curve_from_csv(&f.path().to_path_buf()).unwrap();
        assert_eq!(curve.freq.len(), 2);
        assert!((curve.freq[0] - 20.0).abs() < 1e-9);
        assert!((curve.freq[1] - 200.0).abs() < 1e-9);
        assert!((curve.spl[0]).abs() < 1e-9);
        assert!((curve.spl[1] - 1.0).abs() < 1e-9);
        let coh = curve.coherence.expect("coherence populated");
        assert!((coh[0] - 0.9).abs() < 1e-9);
        let nf = curve.noise_floor_db.expect("noise_floor_db populated");
        assert!((nf[0] + 45.0).abs() < 1e-9);
    }

    #[test]
    fn utf8_bom_does_not_hide_first_reordered_header_column() {
        let csv = "\u{feff}coherence,phase_deg,spl,frequency_hz,noise_floor_db\n\
                   0.90,10.0,80.0,100.0,-45.0\n\
                   0.95,20.0,81.0,200.0,-50.0\n";
        let f = write_tmp(csv);

        let (_, _, _, coherence, _) = load_driver_measurement(&f.path().to_path_buf()).unwrap();
        assert_eq!(
            coherence.expect("BOM-prefixed coherence header must be recognized"),
            Array1::from_vec(vec![0.90, 0.95])
        );
    }

    #[test]
    fn mismatched_extended_row_count_drops_column() {
        // noise_floor_db column has one unparseable row ("nan-ish"); the
        // parser must keep the other columns but drop noise_floor_db.
        let csv = "\
frequency,spl,noise_floor_db
20,0.0,-45
200,1.0,not-a-number
2000,2.0,-55
";
        let f = write_tmp(csv);
        let curve = read_curve_from_csv(&f.path().to_path_buf()).unwrap();
        assert_eq!(curve.freq.len(), 3);
        assert_eq!(curve.spl.len(), 3);
        assert!(curve.noise_floor_db.is_none());
    }

    #[test]
    fn headerless_two_column_csv_loads() {
        let csv = "20 0.0\n200 1.0\n2000 2.0\n";
        let f = write_tmp(csv);
        let result = load_driver_measurement(&f.path().to_path_buf()).unwrap();
        assert_eq!(result.0.len(), 3);
        assert_eq!(result.1.len(), 3);
        assert!(result.2.is_none());
    }

    #[test]
    fn descending_frequency_rows_are_sorted_with_metadata() {
        let csv = "frequency,spl,phase,coherence,noise_floor_db\n\
                   1000,3,30,0.9,-40\n\
                   100,2,20,0.8,-50\n\
                   10,1,10,0.7,-60\n";
        let file = write_tmp(csv);
        let curve = read_curve_from_csv(&file.path().to_path_buf()).expect("sorted CSV");

        assert_eq!(curve.freq.to_vec(), vec![10.0, 100.0, 1_000.0]);
        assert_eq!(curve.spl.to_vec(), vec![1.0, 2.0, 3.0]);
        assert_eq!(
            curve.phase.as_ref().unwrap().to_vec(),
            vec![10.0, 20.0, 30.0]
        );
        assert_eq!(
            curve.coherence.as_ref().unwrap().to_vec(),
            vec![0.7, 0.8, 0.9]
        );
        assert_eq!(
            curve.noise_floor_db.as_ref().unwrap().to_vec(),
            vec![-60.0, -50.0, -40.0]
        );
    }

    #[test]
    fn duplicate_frequency_rows_are_rejected() {
        let file = write_tmp("frequency,spl\n100,1\n100,2\n");
        let error = read_curve_from_csv(&file.path().to_path_buf())
            .expect_err("duplicate frequencies must fail");
        assert!(error.to_string().contains("strictly monotonic"));
    }

    #[test]
    fn empty_file_errors() {
        let csv = "";
        let f = write_tmp(csv);
        let result = load_driver_measurement(&f.path().to_path_buf());
        assert!(result.is_err());
    }

    #[test]
    fn comments_only_file_errors() {
        let csv = "# comment\n// another comment\n";
        let f = write_tmp(csv);
        let result = load_driver_measurement(&f.path().to_path_buf());
        assert!(result.is_err());
    }

    #[test]
    fn headerless_with_phase_loads() {
        let csv = "20 0.0 10\n200 1.0 20\n2000 2.0 30\n";
        let f = write_tmp(csv);
        let result = load_driver_measurement(&f.path().to_path_buf()).unwrap();
        assert_eq!(result.0.len(), 3);
        assert!(result.2.is_some());
        assert_eq!(result.2.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn comma_separated_headerless_loads() {
        let csv = "20,0.0\n200,1.0\n2000,2.0\n";
        let f = write_tmp(csv);
        let result = load_driver_measurement(&f.path().to_path_buf()).unwrap();
        assert_eq!(result.0.len(), 3);
        assert_eq!(result.1.len(), 3);
    }

    #[test]
    fn header_with_coherence_and_noise_floor() {
        let csv = "\
freq,spl,phase,coherence,noise_floor_db
20,0.0,10,0.95,-45
200,1.0,20,0.98,-50
2000,2.0,30,0.99,-55
";
        let f = write_tmp(csv);
        let result = load_driver_measurement(&f.path().to_path_buf()).unwrap();
        assert_eq!(result.0.len(), 3);
        assert!(result.2.is_some());
        assert!(result.3.is_some());
        assert!(result.4.is_some());
        let coh = result.3.unwrap();
        assert!((coh[0] - 0.95).abs() < 1e-9);
        let nf = result.4.unwrap();
        assert!((nf[1] + 50.0).abs() < 1e-9);
    }

    #[test]
    fn header_after_comments_and_blank_lines_uses_named_columns() {
        let csv = "\
# measurement exported by the acquisition tool

// columns may be reordered
phase_deg,noise_floor_db,frequency_hz,coherence,spl_db
10,-45,20,0.95,0.0
20,-50,200,0.98,1.0
30,-55,2000,0.99,2.0
";
        let f = write_tmp(csv);
        let (freq, spl, phase, coherence, noise_floor_db) =
            load_driver_measurement(&f.path().to_path_buf()).unwrap();

        assert_eq!(freq.to_vec(), vec![20.0, 200.0, 2000.0]);
        assert_eq!(spl.to_vec(), vec![0.0, 1.0, 2.0]);
        assert_eq!(phase.unwrap().to_vec(), vec![10.0, 20.0, 30.0]);
        assert_eq!(coherence.unwrap().to_vec(), vec![0.95, 0.98, 0.99]);
        assert_eq!(noise_floor_db.unwrap().to_vec(), vec![-45.0, -50.0, -55.0]);
    }

    #[test]
    fn load_frequency_response_two_column_csv() {
        let csv = "frequency,spl\n20,80.0\n200,85.0\n# comment\n2000,82.0\n";
        let f = write_tmp(csv);
        let (freq, spl) = load_frequency_response(&f.path().to_path_buf()).unwrap();
        assert_eq!(freq.len(), 3);
        assert!((spl[1] - 85.0).abs() < 1e-9);
    }

    #[test]
    fn load_frequency_response_four_column_averages_spl() {
        let csv = "20,80.0,20,84.0\n200,85.0,200,87.0\n";
        let f = write_tmp(csv);
        let (freq, spl) = load_frequency_response(&f.path().to_path_buf()).unwrap();
        assert_eq!(freq.len(), 2);
        assert!((spl[0] - 82.0).abs() < 1e-9);
        assert!((spl[1] - 86.0).abs() < 1e-9);
    }

    #[test]
    fn load_frequency_response_whitespace_separator() {
        let csv = "20 80.0\n200 85.0\n";
        let f = write_tmp(csv);
        let (freq, _spl) = load_frequency_response(&f.path().to_path_buf()).unwrap();
        assert_eq!(freq.len(), 2);
        assert!((freq[1] - 200.0).abs() < 1e-9);
    }

    #[test]
    fn load_frequency_response_empty_errors() {
        let f = write_tmp("");
        assert!(load_frequency_response(&f.path().to_path_buf()).is_err());
    }

    #[test]
    fn headerless_stereo_is_not_misread_as_driver_phase() {
        // Audit probe: column 3 is the right-ear frequency (100 Hz), not a
        // 100° phase. The generic reader must refuse the ambiguous layout.
        let csv = "100,80,100,60\n200,82,200,62\n400,79,400,59\n";
        let f = write_tmp(csv);
        let error = read_curve_from_csv(&f.path().to_path_buf())
            .expect_err("ambiguous headerless stereo must be refused");
        assert!(error.to_string().contains("ambiguous"), "{error}");
        assert!(load_driver_measurement(&f.path().to_path_buf()).is_err());

        // The explicit stereo entry point is the disambiguation: both ears
        // survive on their own grids, with no fabricated phase.
        let stereo = read_stereo_curves_from_csv(f.path()).unwrap();
        assert_eq!(stereo.left.spl.to_vec(), vec![80.0, 82.0, 79.0]);
        assert_eq!(stereo.right.spl.to_vec(), vec![60.0, 62.0, 59.0]);
        assert!(stereo.left.phase.is_none() && stereo.right.phase.is_none());
        let (freq, spl) = load_frequency_response(&f.path().to_path_buf()).unwrap();
        assert_eq!(freq.to_vec(), vec![100.0, 200.0, 400.0]);
        assert!(
            (spl[0] - 70.0).abs() < 1e-9,
            "aligned average, got {}",
            spl[0]
        );
    }

    #[test]
    fn ascilab_rew_measurements_load_through_room_curve_reader() {
        let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data_tests/roomeq/measured/2.0_ascilab1");
        for name in [
            "L C8C-BX8C-P1_No EQ Aug 12.txt",
            "R C8C-BX8C-P1_No EQ Aug.txt",
        ] {
            let curve = read_curve_from_csv(&directory.join(name)).unwrap();
            assert!(curve.freq.len() > 100, "{name}");
            assert_eq!(curve.freq.len(), curve.spl.len());
            assert_eq!(curve.phase.as_ref().unwrap().len(), curve.freq.len());
            assert!((curve.freq[0] - 20.141602).abs() < 1e-6, "{name}");
        }
    }

    #[test]
    fn rew_metadata_does_not_disambiguate_nine_numeric_columns() {
        let f = write_tmp("* Source: L, volume: 1.000, timing 5 dB\n20,1,2,3,4,5,6,7,8\n");
        for result in [
            read_curve_from_csv(&f.path().to_path_buf()).map(|_| ()),
            load_driver_measurement(&f.path().to_path_buf()).map(|_| ()),
        ] {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("ambiguous headerless 9-column")
            );
        }
    }

    #[test]
    fn named_stereo_header_preserves_both_ears_and_averages_aligned() {
        let csv = "freq_left,spl_left,freq_right,spl_right\n\
                   100,80,100,60\n200,82,200,62\n400,79,400,59\n";
        let f = write_tmp(csv);
        let stereo = read_stereo_curves_from_csv(f.path()).unwrap();
        assert_eq!(stereo.right.freq.to_vec(), vec![100.0, 200.0, 400.0]);
        assert_eq!(stereo.right.spl.to_vec(), vec![60.0, 62.0, 59.0]);

        let curve = read_curve_from_csv(&f.path().to_path_buf()).unwrap();
        assert!(curve.phase.is_none(), "no phase may be fabricated");
        assert!((curve.spl[0] - 70.0).abs() < 1e-9);
        assert!((curve.spl[1] - 72.0).abs() < 1e-9);
    }

    #[test]
    fn shared_grid_stereo_header_keeps_second_spl() {
        let csv = "frequency,spl_left,spl_right\n100,80,60\n200,82,62\n";
        let f = write_tmp(csv);
        let stereo = read_stereo_curves_from_csv(f.path()).unwrap();
        assert_eq!(stereo.right.spl.to_vec(), vec![60.0, 62.0]);
        let curve = read_curve_from_csv(&f.path().to_path_buf()).unwrap();
        assert!((curve.spl[0] - 70.0).abs() < 1e-9);
    }

    #[test]
    fn shifted_right_grid_is_aligned_not_zipped_by_row() {
        // Right ear measured at 150/300 Hz, left at 100/200/400 Hz, plus a
        // row whose right cells are missing. Row-wise averaging would pair
        // 82 dB @200 Hz (left) with 64 dB @300 Hz (right); aligned
        // averaging interpolates the right ear at 200 Hz in log frequency
        // and keeps only the overlapping left bins.
        let csv = "freq_left,spl_left,freq_right,spl_right\n\
                   100,80,150,60\n200,82,300,64\n400,79,,\n";
        let f = write_tmp(csv);
        let stereo = read_stereo_curves_from_csv(f.path()).unwrap();
        assert_eq!(stereo.left.freq.to_vec(), vec![100.0, 200.0, 400.0]);
        assert_eq!(stereo.right.freq.to_vec(), vec![150.0, 300.0]);

        let averaged = stereo.averaged();
        assert_eq!(averaged.freq.to_vec(), vec![200.0]);
        let right_at_200 = 60.0 + 4.0 * (200.0_f64 / 150.0).ln() / (300.0_f64 / 150.0).ln();
        let expected = (82.0 + right_at_200) / 2.0;
        assert!(
            (averaged.spl[0] - expected).abs() < 1e-9,
            "expected {expected}, got {}",
            averaged.spl[0]
        );
    }

    #[test]
    fn read_curve_from_csv_fallback_to_frequency_response() {
        // No recognized driver header, so it falls back to load_frequency_response.
        let csv = "100,80.0\n1000,82.0\n";
        let f = write_tmp(csv);
        let curve = read_curve_from_csv(&f.path().to_path_buf()).unwrap();
        assert_eq!(curve.freq.len(), 2);
        assert!((curve.spl[1] - 82.0).abs() < 1e-9);
    }
}
