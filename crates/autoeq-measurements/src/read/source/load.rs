
use super::{MeasurementRef, MeasurementSource};
use crate::Curve;
use crate::read::{interpolate_log_space, read_curve_from_csv};
use ndarray::Array1;
use std::error::Error;
use std::path::PathBuf;

#[path = "load/coherent_average_contract.rs"]
mod coherent_average_contract;
#[path = "load/helpers.rs"]
mod helpers;
#[path = "load/seat_provenance.rs"]
mod seat_provenance;
#[cfg(test)]
#[path = "load/tests.rs"]
mod tests;
#[path = "load/types.rs"]
mod types;

pub use coherent_average_contract::*;
pub use types::*;

use helpers::average_curves_power_domain;
use helpers::common_overlap_grid;
use helpers::grids_match;
use helpers::measurement_identity;
use helpers::overlap_range;
use helpers::source_conditioning_entry;
use seat_provenance::seats_for_aligned;
use types::align_source_curves;

fn load_measurements_strict(measurements: &[MeasurementRef]) -> Result<Vec<Curve>, Box<dyn Error>> {
    let mut curves = Vec::with_capacity(measurements.len());
    let mut failures = Vec::new();
    for measurement in measurements {
        match load_measurement(measurement) {
            Ok(curve) => curves.push(curve),
            Err(error) => failures.push(format!("{}: {error}", measurement_identity(measurement))),
        }
    }
    if failures.is_empty() {
        Ok(curves)
    } else {
        Err(format!(
            "Failed to load {} of {} measurements: {}",
            failures.len(),
            measurements.len(),
            failures.join("; ")
        )
        .into())
    }
}

/// Validate, intersect, and resample a set of curves onto their shared
/// physical support. See [`AlignedCurves`].
fn load_aligned_curves(curves: &[Curve], context: &str) -> Result<AlignedCurves, Box<dyn Error>> {
    let Some(_) = curves.first() else {
        return Err(format!("{context} is empty").into());
    };
    for (index, curve) in curves.iter().enumerate() {
        curve.validate(&format!("{context} {index}"))?;
    }

    let overlap = overlap_range(curves, context)?;
    let grid = common_overlap_grid(curves, overlap, context)?;
    // Every grid point lies inside every curve's support by construction,
    // so `interpolate_log_space` below only interpolates — the endpoint-slope
    // extrapolation in the core transform is never reached via this path.
    let aligned: Vec<Curve> = curves
        .iter()
        .map(|curve| {
            if grids_match(&grid, &curve.freq) {
                curve.clone()
            } else {
                interpolate_log_space(&grid, curve)
            }
        })
        .collect();
    let validity_mask = vec![vec![true; grid.len()]; aligned.len()];
    let support_hz = curves.iter().map(curve_support).collect();
    Ok(AlignedCurves {
        curves: aligned,
        overlap_hz: overlap,
        support_hz,
        validity_mask,
    })
}

/// Load individual measurement curves with their overlap evidence.
///
/// Additive companion to [`load_source_individual`]: same alignment, plus
/// the physical overlap, the original per-curve supports, and the validity
/// mask. Other crates should prefer this when they need to constrain
/// downstream output (e.g. optimiser grids) to real support.
/// Declared usable bands are aligned independently before aggregation. Outer
/// loaded samples remain available but do not establish correction eligibility.
///
/// # Errors
/// Rejects invalid measurements or bands, insufficient usable samples, and
/// disjoint measured or usable support.
pub fn load_source_individual_with_support(
    source: &MeasurementSource,
) -> Result<AlignedCurves, Box<dyn Error>> {
    let curves = load_source_unaligned(source)?;
    align_source_curves(&curves, source.provenance().declared_support_bands()?)
}

/// Load validated individual responses without changing their native grids or levels.
///
/// Unlike [`load_source_individual_with_support`], this does not intersect
/// support, interpolate, average, or normalize the individual responses.
/// Parsed response data does not establish raw recording provenance.
///
/// # Errors
/// Rejects unreadable or malformed measurements and empty measurement sets.
pub fn load_source_unaligned(source: &MeasurementSource) -> Result<Vec<Curve>, Box<dyn Error>> {
    let curves = match source {
        MeasurementSource::Single(s) => {
            let curve = load_measurement(&s.measurement)?;
            vec![curve]
        }
        MeasurementSource::InMemory(curve) => {
            vec![curve.clone()]
        }
        MeasurementSource::InMemoryMultiple(curves) => curves.clone(),
        MeasurementSource::Multiple(m) => {
            if m.measurements.is_empty() {
                return Err("Measurement list is empty".into());
            }
            load_measurements_strict(&m.measurements)?
        }
    };
    if curves.is_empty() {
        return Err("Measurement list is empty".into());
    }
    for (index, curve) in curves.iter().enumerate() {
        curve.validate(&format!("measurement {index}"))?;
    }
    Ok(curves)
}

/// Freeze parsed source responses while preserving original metadata and provenance.
///
/// Numerical loaders use the frozen full curves, not the original paths. This
/// does not freeze associated recording WAVs or authenticate acquisition facts.
/// In-memory sources are already snapshots and retain their unknown provenance.
///
/// # Errors
/// Rejects invalid responses, including malformed inline phase arrays, unreadable
/// source files, and empty sources. No partially frozen source is returned.
pub fn snapshot_source(source: &MeasurementSource) -> Result<MeasurementSource, Box<dyn Error>> {
    let freeze = |reference: &MeasurementRef| -> Result<MeasurementRef, Box<dyn Error>> {
        let loaded_response = load_measurement_strict(reference)?;
        Ok(MeasurementRef::Loaded {
            original: Box::new(reference.original().clone()),
            loaded_response: Box::new(loaded_response),
        })
    };
    let mut snapshot = source.clone();
    match &mut snapshot {
        MeasurementSource::Single(single) => single.measurement = freeze(&single.measurement)?,
        MeasurementSource::Multiple(multiple) => {
            for reference in &mut multiple.measurements {
                *reference = freeze(reference)?;
            }
        }
        MeasurementSource::InMemory(_) | MeasurementSource::InMemoryMultiple(_) => {}
    }
    load_source_unaligned(&snapshot)?;
    Ok(snapshot)
}

/// Load a single measurement from a file or inline data.
///
/// Lenient default: a phase array whose length does not match the frequency
/// grid is dropped with a debug log (historical behavior). Phase-critical
/// workflows should use [`load_measurement_strict`] instead.
pub fn load_measurement(measurement: &MeasurementRef) -> Result<Curve, Box<dyn Error>> {
    load_measurement_with_policy(measurement, false)
}

/// Strict single-measurement loader for phase-critical workflows.
///
/// Unlike [`load_measurement`], a phase array whose length does not match
/// the frequency grid is an error here instead of a warn-and-drop: silently
/// discarding phase evidence is unacceptable when downstream phase handling
/// (delay estimation, coherent averaging) depends on its presence.
pub fn load_measurement_strict(measurement: &MeasurementRef) -> Result<Curve, Box<dyn Error>> {
    load_measurement_with_policy(measurement, true)
}

/// Single-measurement loader with an explicit phase-mismatch policy.
pub fn load_measurement_with_policy(
    measurement: &MeasurementRef,
    strict_phase: bool,
) -> Result<Curve, Box<dyn Error>> {
    let curve = match measurement {
        MeasurementRef::Loaded {
            loaded_response, ..
        } => loaded_response.as_ref().clone(),
        MeasurementRef::Path(path) => {
            read_curve_from_csv(path).map_err(|error| -> Box<dyn Error> {
                format!("Failed to load measurement '{}': {error}", path.display()).into()
            })?
        }
        MeasurementRef::Named { path, .. } => {
            read_curve_from_csv(path).map_err(|error| -> Box<dyn Error> {
                format!("Failed to load measurement '{}': {error}", path.display()).into()
            })?
        }
        MeasurementRef::Inline(inline) => {
            // If inline data is empty but csv_path is provided, load from CSV
            if inline.frequencies.is_empty() || inline.magnitude_db.is_empty() {
                if let Some(ref csv_path) = inline.csv_path {
                    read_curve_from_csv(&PathBuf::from(csv_path)).map_err(
                        |error| -> Box<dyn Error> {
                            format!("Failed to load measurement '{csv_path}': {error}").into()
                        },
                    )?
                } else {
                    return Err(format!(
                        "Inline measurement has empty data and no csv_path to fall back to (name: {:?})",
                        inline.name
                    )
                    .into());
                }
            } else {
                if inline.frequencies.len() != inline.magnitude_db.len() {
                    return Err(format!(
                        "Inline measurement has mismatched lengths: {} frequencies, {} magnitude values",
                        inline.frequencies.len(),
                        inline.magnitude_db.len()
                    )
                    .into());
                }

                let phase = match inline.phase_deg.as_ref() {
                    Some(p) if p.len() != inline.frequencies.len() => {
                        if strict_phase {
                            return Err(format!(
                                "Inline measurement phase array length ({}) doesn't match \
                                 frequencies ({}); strict phase mode refuses to silently drop it \
                                 (name: {:?})",
                                p.len(),
                                inline.frequencies.len(),
                                inline.name
                            )
                            .into());
                        }
                        log::debug!(
                            "Warning: phase array length ({}) doesn't match frequencies ({}), ignoring phase",
                            p.len(),
                            inline.frequencies.len()
                        );
                        None
                    }
                    Some(p) => Some(Array1::from(p.clone())),
                    None => None,
                };

                let mut curve = Curve {
                    freq: Array1::from(inline.frequencies.clone()),
                    spl: Array1::from(inline.magnitude_db.clone()),
                    phase,
                    ..Default::default()
                };
                if curve
                    .freq
                    .as_slice()
                    .is_some_and(|freqs| freqs.windows(2).any(|w| w[0] > w[1]))
                    && curve.freq.iter().all(|f| f.is_finite())
                {
                    let mut order: Vec<usize> = (0..curve.freq.len()).collect();
                    order.sort_by(|&a, &b| curve.freq[a].total_cmp(&curve.freq[b]));
                    curve.freq = Array1::from_iter(order.iter().map(|&i| curve.freq[i]));
                    curve.spl = Array1::from_iter(order.iter().map(|&i| curve.spl[i]));
                    if let Some(ref p) = curve.phase {
                        curve.phase = Some(Array1::from_iter(order.iter().map(|&i| p[i])));
                    }
                }
                curve.validate("measurement")?;
                curve.decompose_into_cache();
                curve
            }
        }
    };
    curve.validate("measurement")?;
    Ok(curve)
}

/// Load individual measurement curves from a source without averaging.
///
/// - `Single` → returns `vec![curve]`
/// - `Multiple` → loads all curves, interpolates to first curve's frequency grid
/// - `InMemory` → returns `vec![curve]`
///
/// Disjoint declared support is refused because this return type has no mask;
/// use [`load_source_individual_with_support`] for those sources.
pub fn load_source_individual(source: &MeasurementSource) -> Result<Vec<Curve>, Box<dyn Error>> {
    if source
        .provenance()
        .declared_support_bands()?
        .is_some_and(|bands| bands.len() > 1)
    {
        return Err("curve-only loading cannot preserve disjoint measurement support; use load_source_individual_with_support or load_source_detailed".into());
    }
    load_source_individual_with_support(source).map(|aligned| aligned.curves)
}

/// Load a source with full seat attribution.
///
/// Additive companion to [`load_source_with_individual`]: the same
/// overlap-aligned individuals and spatial-RMS representative, plus the
/// separately identified primary-seat curve, per-seat provenance
/// (seat ids, source paths, phase confidence), and — only when
/// `coherent_contract` is `Some` and every seat satisfies it — a coherent
/// complex average. Other crates doing phase-sensitive work should consume
/// `primary_seat` or `coherent`, never `spatial_rms.phase` (always `None`
/// for multi-seat loads).
pub fn load_source_detailed(
    source: &MeasurementSource,
    coherent_contract: Option<&CoherentAverageContract>,
) -> Result<DetailedLoad, Box<dyn Error>> {
    let native = load_source_unaligned(source)?;
    let bands = source.provenance().declared_support_bands()?;
    let aligned = align_source_curves(&native, bands.clone())?;
    let native_hashes = native
        .iter()
        .map(Curve::content_hash)
        .collect::<Result<Vec<_>, _>>()?;
    let mut conditioning = Vec::new();
    for (index, curve) in aligned.curves.iter().enumerate() {
        let output_hash = curve.content_hash()?;
        if output_hash != native_hashes[index] {
            conditioning.push(source_conditioning_entry(
                "source_overlap_alignment",
                native_hashes.clone(),
                output_hash,
                serde_json::json!({
                    "source_index": index,
                    "declared_valid_bands_hz": bands,
                    "grid_policy": "sorted_union_inside_common_support",
                    "declared_band_policy": "align_retained_native_samples_independently_then_merge_outer_response",
                    "interpolation": "autoeq_core::interpolate_log_space",
                    "input_bins": native[index].freq.len(),
                    "output_bins": curve.freq.len(),
                    "acquisition_validated": false
                }),
            )?);
        }
    }
    let seats = seats_for_aligned(source, &aligned.curves);
    let spatial_rms = if aligned.curves.len() == 1 {
        aligned.curves[0].clone()
    } else {
        average_curves_power_domain(&aligned.curves)
    };
    let primary_seat = aligned.curves[0].clone();
    let coherent = coherent_contract
        .map(|contract| coherent_average_measurement(&aligned.curves, contract))
        .transpose()?;
    let aligned_hashes = aligned
        .curves
        .iter()
        .map(Curve::content_hash)
        .collect::<Result<Vec<_>, _>>()?;
    if aligned.curves.len() > 1 {
        conditioning.push(source_conditioning_entry(
            "source_spatial_power_rms",
            aligned_hashes.clone(),
            spatial_rms.content_hash()?,
            serde_json::json!({"weights": "equal", "phase": "absent", "normalization": "none"}),
        )?);
    }
    if let (Some(curve), Some(contract)) = (&coherent, coherent_contract) {
        conditioning.push(source_conditioning_entry(
            "source_coherent_pressure_mean",
            aligned_hashes,
            curve.content_hash()?,
            serde_json::json!({
                "weights": "equal",
                "normalization": "none",
                "min_phase_confidence": contract.min_phase_confidence,
                "require_calibration": contract.require_calibration,
                "contract_seats": contract.seats.iter().map(|seat| serde_json::json!({
                    "seat_id": seat.seat_id,
                    "calibration_id": seat.calibration_id,
                    "delay_ms": seat.delay_ms,
                    "phase_confidence": seat.phase_confidence
                })).collect::<Vec<_>>(),
                "contract_claims_authenticated": false
            }),
        )?);
    }
    let validity_mask = aligned.validity_mask.first().cloned().unwrap_or_default();
    Ok(DetailedLoad {
        native_identities: native_hashes,
        conditioning,
        spatial_rms,
        primary_seat,
        coherent,
        individual: aligned.curves,
        seats,
        overlap_hz: aligned.overlap_hz,
        support_hz: aligned.support_hz,
        validity_mask,
    })
}

/// Load measurement(s) once and return both the representative response and
/// the aligned individual responses.
///
/// The representative is the spatial (power-domain RMS) magnitude on the
/// physical overlap grid; for multi-seat loads its `phase` is always `None`
/// (see [`load_source_detailed`] for the separately identified primary-seat
/// curve and the contracted coherent average).
pub fn load_source_with_individual(
    source: &MeasurementSource,
) -> Result<(Curve, Vec<Curve>), Box<dyn Error>> {
    let curves = load_source_individual(source)?;
    let representative = if curves.len() == 1 {
        curves[0].clone()
    } else {
        average_curves_power_domain(&curves)
    };
    Ok((representative, curves))
}

/// Load measurement(s) from a source and average if necessary.
pub fn load_source(source: &MeasurementSource) -> Result<Curve, Box<dyn Error>> {
    load_source_with_individual(source).map(|(representative, _)| representative)
}
