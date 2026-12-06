
use super::cap::cap_measurement_curve;
use super::cap::cap_source_curve;
use super::cap::cap_source_curve_bands;
use super::consts::DEFAULT_FREQUENCY_SAMPLES;
use super::helpers::require_contiguous_source_support;
use super::types::ConditionedSource;
use super::types::align_conditioned_positions;
use anyhow::{Context, Result, anyhow};
use roomeq_model::{Curve, MeasurementRef, MeasurementSource};
use std::path::Path;

/// Load one CSV measurement curve with a workflow-level diagnostic.
pub fn load_curve_from_csv(path: &Path) -> Result<Curve> {
    load_curve_from_csv_with_frequency_samples(path, DEFAULT_FREQUENCY_SAMPLES)
}

/// Load one CSV measurement curve using a configurable RoomEQ frequency grid.
pub fn load_curve_from_csv_with_frequency_samples(
    path: &Path,
    frequency_samples: usize,
) -> Result<Curve> {
    autoeq_measurements::read::read_curve_from_csv(&path.to_path_buf())
        .map(|curve| cap_measurement_curve(curve, frequency_samples))
        .map_err(|error| anyhow!(error.to_string()))
        .with_context(|| format!("failed to load measurement curve {}", path.display()))
}

/// Load one measurement descriptor with a workflow-level diagnostic.
pub fn load_measurement(measurement: &MeasurementRef) -> Result<Curve> {
    load_measurement_with_frequency_samples(measurement, DEFAULT_FREQUENCY_SAMPLES)
}

/// Load one measurement descriptor using a configurable RoomEQ frequency grid.
pub fn load_measurement_with_frequency_samples(
    measurement: &MeasurementRef,
    frequency_samples: usize,
) -> Result<Curve> {
    autoeq_measurements::read::load_measurement(measurement)
        .map(|curve| cap_measurement_curve(curve, frequency_samples))
        .map_err(|error| anyhow!(error.to_string()))
        .context("failed to load measurement")
}

/// Load individual measurements from a RoomEQ source, applying the RoomEQ
/// dense-curve cap to every measurement before aggregation.
pub fn load_source_individual(source: &MeasurementSource) -> Result<Vec<Curve>> {
    load_source_individual_with_frequency_samples(source, DEFAULT_FREQUENCY_SAMPLES)
}

/// Load individual measurements using a configurable RoomEQ frequency grid.
pub fn load_source_individual_with_frequency_samples(
    source: &MeasurementSource,
    frequency_samples: usize,
) -> Result<Vec<Curve>> {
    let band = require_contiguous_source_support(source)?;
    autoeq_measurements::read::load_source_individual(source)
        .map_err(|error| anyhow!(error.to_string()))
        .and_then(|curves| {
            curves
                .into_iter()
                .map(|curve| cap_source_curve(curve, frequency_samples, band))
                .collect()
        })
        .context("failed to load individual measurement source")
}

/// Load a source's representative and individual curves through the RoomEQ
/// dense-curve cap.
pub fn load_source_with_individual(source: &MeasurementSource) -> Result<(Curve, Vec<Curve>)> {
    load_source_with_individual_with_frequency_samples(source, DEFAULT_FREQUENCY_SAMPLES)
}

/// Load representative and individual curves using a configurable RoomEQ
/// frequency grid.
pub fn load_source_with_individual_with_frequency_samples(
    source: &MeasurementSource,
    frequency_samples: usize,
) -> Result<(Curve, Vec<Curve>)> {
    load_source_with_conditioning(source, frequency_samples)
        .map(|loaded| (loaded.representative, loaded.individual))
}

pub(crate) fn load_primary_source_with_conditioning(
    source: &MeasurementSource,
    primary_seat: usize,
    frequency_samples: usize,
) -> Result<roomeq_engine::PreparedChannelMeasurements> {
    // Keep the routing loader's refusal of disjoint support.
    require_contiguous_source_support(source)?;
    let mut loaded = load_source_with_conditioning(source, frequency_samples)?;
    let index = if loaded.individual.len() == 1 {
        0
    } else {
        primary_seat
    };
    let selected = loaded
        .individual
        .get(index)
        .cloned()
        .with_context(|| format!("primary seat {primary_seat} is unavailable"))?;
    let identity = selected.content_hash()?;
    loaded.conditioning.push(autoeq_measurements::LedgerEntry {
        operation: "source_primary_seat_selection".into(),
        version: 1,
        parameters: serde_json::from_value(serde_json::json!({
            "source_index": index,
            "requested_primary_seat": primary_seat,
            "acquisition_validated": false
        }))?,
        input_hashes: vec![identity.clone()],
        output_hash: identity,
        lossy: false,
        executed_at: None,
        tool: None,
        determinism: Some(autoeq_measurements::Determinism::PlatformSensitive),
    });
    Ok(roomeq_engine::PreparedChannelMeasurements::new(
        selected,
        loaded.individual,
        matches!(
            source,
            MeasurementSource::Multiple(_) | MeasurementSource::InMemoryMultiple(_)
        ),
    )
    .with_conditioning(loaded.conditioning)
    .with_native_identities(loaded.native_identities))
}

pub(crate) fn load_source_with_conditioning(
    source: &MeasurementSource,
    frequency_samples: usize,
) -> Result<ConditionedSource> {
    // The channel path is support-aware: each declared segment is
    // conditioned independently and internal gaps are retained as display
    // samples. Curve-only single-curve loaders keep refusing disjoint
    // support (see `require_contiguous_source_support`).
    let bands: Vec<[f64; 2]> = source
        .provenance()
        .declared_support_bands()
        .map_err(|error| anyhow!(error))?
        .unwrap_or_default();
    let loaded = autoeq_measurements::read::load_source_detailed(source, None)
        .map_err(|error| anyhow!(error.to_string()))
        .context("failed to load measurement source with conditioning")?;
    let mut conditioning = loaded.conditioning;
    let mut condition = |curve: Curve, source_index: Option<usize>| -> Result<Curve> {
        let input_hash = curve
            .content_hash()
            .map_err(|error| anyhow!(error.to_string()))?;
        let input_bins = curve.freq.len();
        let result = cap_source_curve_bands(curve, frequency_samples, &bands)?;
        let output_hash = result
            .content_hash()
            .map_err(|error| anyhow!(error.to_string()))?;
        if input_hash != output_hash {
            // Legacy receipts stay byte-identical: the multi-band field is
            // recorded only when disjoint support was actually conditioned.
            let mut parameters = serde_json::json!({
                "source_index": source_index,
                "role": if source_index.is_some() { "individual" } else { "representative" },
                "frequency_samples": frequency_samples,
                "declared_valid_band_hz": bands.first(),
                "implementation": "cap_source_curve/v1",
                "input_bins": input_bins,
                "output_bins": result.freq.len(),
                "acquisition_validated": false
            });
            if bands.len() > 1 {
                parameters["declared_valid_bands_hz"] = serde_json::json!(bands);
            }
            conditioning.push(autoeq_measurements::LedgerEntry {
                operation: "roomeq_dense_grid_conditioning".into(),
                version: 1,
                parameters: serde_json::from_value(parameters)?,
                input_hashes: vec![input_hash],
                output_hash,
                lossy: true,
                executed_at: None,
                tool: Some(autoeq_measurements::ToolIdentity {
                    application: Some("roomeq-workflow".into()),
                    version: Some(env!("CARGO_PKG_VERSION").into()),
                    ..Default::default()
                }),
                determinism: Some(autoeq_measurements::Determinism::PlatformSensitive),
            });
        }
        Ok(result)
    };
    let representative = condition(loaded.spatial_rms, None)?;
    let individual = loaded
        .individual
        .into_iter()
        .enumerate()
        .map(|(index, curve)| condition(curve, Some(index)))
        .collect::<Result<_>>()?;
    let mut conditioned = ConditionedSource {
        representative,
        individual,
        conditioning,
        native_identities: loaded.native_identities,
    };
    // Per-position peak preservation can break the common input grid. Its
    // sorted union retains every conditioned extremum without extrapolation.
    // Declared gaps remain display-only and are selected out by engine callers.
    align_conditioned_positions(&mut conditioned)?;
    Ok(conditioned)
}

/// Load and combine a RoomEQ measurement source.
pub fn load_source(source: &MeasurementSource) -> Result<Curve> {
    load_source_with_frequency_samples(source, DEFAULT_FREQUENCY_SAMPLES)
}

/// Load and combine a source using a configurable RoomEQ frequency grid.
pub fn load_source_with_frequency_samples(
    source: &MeasurementSource,
    frequency_samples: usize,
) -> Result<Curve> {
    let band = require_contiguous_source_support(source)?;
    autoeq_measurements::read::load_source(source)
        .map_err(|error| anyhow!(error.to_string()))
        .and_then(|curve| cap_source_curve(curve, frequency_samples, band))
        .context("failed to load measurement source")
}
