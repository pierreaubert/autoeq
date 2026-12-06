
use super::capture::capture_invalid;
use super::capture::capture_training;
use super::helpers::assess_direct_capture;
use super::source::source_measurement_id;
use autoeq_core::{MeasurementSource, ProvenanceCaptureKind};
use roomeq_model::RoomConfig;

/// Validate declared capture timing for every source in a main/sub alignment.
///
/// Physical sub outputs use their speaker mapping, not their output ID.
/// Grouped sources must all carry stationary, matching references. Derived
/// curves and apparent phase coherence cannot supply missing provenance.
///
/// # Errors
///
/// Returns a refusal for missing sources, nonstationary or mismatched capture
/// references, or declared frequency support that excludes the overlap band.
pub(crate) fn crossover_timing_reference(
    config: &roomeq_model::RoomConfig,
    main_roles: &[String],
    band_hz: [f64; 2],
) -> Result<String, String> {
    use roomeq_model::SpeakerConfig;

    if main_roles.is_empty()
        || !band_hz[0].is_finite()
        || !band_hz[1].is_finite()
        || band_hz[0] <= 0.0
        || band_hz[1] <= band_hz[0]
    {
        return Err("missing mains or invalid crossover support".into());
    }
    let system = config
        .system
        .as_ref()
        .ok_or("missing system source mapping")?;
    let subs = system
        .subwoofers
        .as_ref()
        .ok_or("missing subwoofer source mapping")?;
    if subs.outputs.is_empty() {
        return Err("no declared physical subwoofer sources".into());
    }
    let mut keys = Vec::new();
    for role in main_roles {
        let key = system
            .speakers
            .get(role)
            .map(String::as_str)
            .unwrap_or(role.as_str());
        keys.push(key);
    }
    keys.extend(subs.outputs.iter().map(|output| output.speaker.as_str()));
    let mut reference: Option<String> = None;
    for key in keys {
        let speaker = config
            .speakers
            .get(key)
            .ok_or_else(|| format!("missing source '{key}'"))?;
        let sources: Vec<&MeasurementSource> = match speaker {
            SpeakerConfig::Single(source) => vec![source],
            SpeakerConfig::Group(group) => group.measurements.iter().collect(),
            SpeakerConfig::Topology(topology) => topology
                .drivers
                .iter()
                .map(|driver| &driver.measurement)
                .collect(),
            SpeakerConfig::MultiSub(group) => group.subwoofers.iter().collect(),
            SpeakerConfig::Dba(group) => group.front.iter().chain(&group.rear).collect(),
            SpeakerConfig::Cardioid(group) => vec![&group.front, &group.rear],
            SpeakerConfig::SupportingSource(group) => vec![&group.primary, &group.support],
        };
        if sources.is_empty() {
            return Err(format!("source '{key}' has no captures"));
        }
        for source in sources {
            let provenance = source.provenance();
            if !matches!(
                provenance.capture_kind,
                ProvenanceCaptureKind::StationaryIr | ProvenanceCaptureKind::DirectSound
            ) {
                return Err(format!("source '{key}' lacks stationary timing evidence"));
            }
            let capture_reference = provenance
                .capture
                .as_ref()
                .map(|capture| {
                    capture.coherent_reference_at_frequency(capture.takes.len(), band_hz[1])
                })
                .transpose()?;
            let declared = provenance
                .timing_reference_id
                .as_deref()
                .filter(|id| !id.trim().is_empty())
                .ok_or_else(|| format!("source '{key}' lacks a timing reference"))?;
            if capture_reference.is_some_and(|captured| captured != declared) {
                return Err(format!(
                    "source '{key}' capture timing reference contradicts its declaration"
                ));
            }
            if reference
                .as_ref()
                .is_some_and(|expected| expected != declared)
            {
                return Err(format!(
                    "source '{key}' has an incompatible timing reference"
                ));
            }
            if let Some(bands) = provenance.declared_support_bands()?
                && !bands
                    .iter()
                    .any(|valid| valid[0] <= band_hz[0] && valid[1] >= band_hz[1])
            {
                return Err(format!(
                    "source '{key}' does not support the crossover overlap band"
                ));
            }
            if provenance.capture_kind == ProvenanceCaptureKind::DirectSound
                || provenance.direct_sound.is_some()
            {
                let report =
                    assess_direct_capture(&provenance, band_hz, &source_measurement_id(source))?;
                if report.phase_source
                    != roomeq_engine::analysis::quasi_anechoic::PhaseSourceVerdict::Supported
                    || report.valid_lower_hz.is_none_or(|lo| lo > band_hz[0])
                    || report.valid_upper_hz.is_none_or(|hi| hi < band_hz[1])
                {
                    return Err(format!(
                        "source '{key}' lacks quasi-anechoic support across the crossover overlap: {:?}",
                        report.reason_codes
                    ));
                }
            }
            reference = Some(declared.to_string());
        }
    }
    reference.ok_or_else(|| "no capture reference available".into())
}

/// Validate raw quality evidence before crossover optimization or seat replay.
/// Unknown quality is reported separately from explicitly unreliable evidence.
pub(crate) fn crossover_phase_advisories(
    config: &RoomConfig,
    band: (f64, f64),
) -> roomeq_model::Result<Vec<String>> {
    let captures = capture_training(config)?;
    let mut advisories = std::collections::BTreeSet::new();
    let mut seat_order = None;
    for capture in &captures {
        if let Some(labels) = capture
            .seat_labels
            .as_ref()
            .filter(|labels| labels.len() > 1)
        {
            if seat_order.is_some_and(|previous| previous != labels) {
                return Err(capture_invalid(
                    "crossover phase captures must use identical seat order",
                ));
            }
            seat_order = Some(labels);
        }
        for (seat, curve) in capture.curves.iter().enumerate() {
            let evidence = roomeq_engine::bass_phase_confidence::crossover_phase_advisories(
                curve,
                band,
                config.recording_config.as_ref(),
            )
            .map_err(|error| {
                capture_invalid(format!(
                    "channel '{}' seat {seat}: {error}",
                    capture.channel
                ))
            })?;
            advisories.extend(evidence.into_iter().map(str::to_owned));
        }
    }
    Ok(advisories.into_iter().collect())
}
