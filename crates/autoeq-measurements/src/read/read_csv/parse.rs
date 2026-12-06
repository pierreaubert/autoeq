
use super::helpers::is_header_parts;
use super::helpers::sort_curve_by_frequency;
use super::helpers::split_csv_line;
use super::stereo_curves::StereoCurves;
use super::types::StereoColumns;
use crate::Curve;
use ndarray::Array1;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub(super) fn parse_stereo_curves(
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
    if left_freq
        .iter()
        .chain(&right_freq)
        .any(|frequency| *frequency <= 0.0)
    {
        return Err("stereo CSV frequencies must be positive".into());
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

/// Parse a `frequency_hz,coherence` sidecar into ascending grid/gamma vectors.
///
/// # Errors
/// Rejects header mismatches, non-finite or ragged rows, γ² outside
/// [0, 1], non-ascending frequencies, and fewer than two rows.
pub(super) fn parse_coherence_sidecar(path: &Path) -> Result<(Vec<f64>, Vec<f64>), Box<dyn Error>> {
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
