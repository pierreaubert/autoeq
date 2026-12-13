use super::helpers::phase_on_grid;
use super::helpers::read_bounded;
use super::helpers::regular_local_file;
use super::helpers::stimulus_artifact;
use super::helpers::sweep_capture_declared;
use anyhow::{Context, Result, bail};
use autoeq_core::capture_handoff::{CaptureArtifactRole, CaptureHandoff};
use roomeq_model::{MeasurementRef, MeasurementSource, RoomConfig, SpeakerConfig};
use std::io::Write;
use std::path::Path;

pub(super) const MAX_METADATA_BYTES: u64 = 4 * 1024 * 1024;

pub(super) const MAX_RESPONSE_BYTES: u64 = 16 * 1024 * 1024;

pub(super) const MAX_ARTIFACT_BYTES: u64 = 256 * 1024 * 1024;

/// Decode a hash-bound audio artifact from a private snapshot.
pub(crate) fn verified_audio_samples(
    root: &Path,
    handoff: &CaptureHandoff,
    file: &str,
) -> Option<Vec<f32>> {
    let asset = handoff.artifacts.iter().find(|artifact| {
        artifact.file == file
            && matches!(
                artifact.role,
                CaptureArtifactRole::RawAudio
                    | CaptureArtifactRole::ProcessedAudio
                    | CaptureArtifactRole::SupportingEvidence
            )
    })?;
    let bytes = read_bounded(&regular_local_file(root, file).ok()?, MAX_ARTIFACT_BYTES).ok()?;
    if bytes.len() as u64 != asset.bytes || crate::artifacts::sha256_hex(&bytes) != asset.sha256 {
        log::warn!("Capture audio changed before phase extraction: {file}");
        return None;
    }
    let mut snapshot = tempfile::NamedTempFile::new().ok()?;
    snapshot.write_all(&bytes).ok()?;
    snapshot.flush().ok()?;
    let decoded = crate::wav::decode_first_channel(snapshot.path()).ok()?;
    if decoded.sample_rate != handoff.sample_rate_hz {
        return None;
    }
    Some(decoded.samples)
}

/// Recover the journaled `[sweep_offset .. end_chirp_offset]` window from
/// verified `capture-clock.json` or `capture-raw.json`, when present, so phase
/// extraction never deconvolves timing chirps emitted by a different speaker.
fn verified_sweep_window(root: &Path, handoff: &CaptureHandoff) -> Option<std::ops::Range<usize>> {
    for name in ["capture-clock.json", "capture-raw.json"] {
        let Some(asset) = handoff.artifacts.iter().find(|asset| asset.file == name) else {
            continue;
        };
        let path = regular_local_file(root, name).ok()?;
        let bytes = read_bounded(&path, MAX_RESPONSE_BYTES).ok()?;
        if bytes.len() as u64 != asset.bytes || crate::artifacts::sha256_hex(&bytes) != asset.sha256
        {
            return None;
        }
        let parsed: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        let stimulus = parsed.get("stimulus")?;
        let start = usize::try_from(stimulus.get("sweep_offset")?.as_u64()?).ok()?;
        let end = usize::try_from(stimulus.get("end_chirp_offset")?.as_u64()?).ok()?;
        if end > start {
            return Some(start..end);
        }
    }
    None
}

/// Recover measured phase for one take from its processed sweep recording.
///
/// Deconvolution against the retained stimulus preserves the acoustic delay
/// already present in the aligned processed audio. When the journal records
/// timing-chirp offsets, both signals are sliced to `[sweep_offset .. end_chirp_offset]`
/// so chirps emitted on another channel cannot contaminate phase. Any gap —
/// missing or changed audio, unsupported stimulus, failed deconvolution —
/// returns `None` and the take stays magnitude-only instead of inventing phase.
pub(super) fn extract_take_phase(
    root: &Path,
    handoff: &CaptureHandoff,
    processed_audio_file: &str,
    stimulus: &[f32],
    sweep_window: Option<&std::ops::Range<usize>>,
    curve_frequencies: &[f64],
) -> Option<Vec<f64>> {
    let recording = verified_audio_samples(root, handoff, processed_audio_file)?;
    let (rec_slice, stim_slice) = match sweep_window {
        Some(window) => (
            recording.get(window.clone())?,
            stimulus.get(window.clone())?,
        ),
        None => (recording.as_slice(), stimulus),
    };
    let spectrum =
        math_audio_dsp::analysis::deconvolve_sweep(rec_slice, stim_slice, handoff.sample_rate_hz)
            .inspect_err(|error| {
                log::debug!("Sweep deconvolution unavailable for {processed_audio_file}: {error}");
            })
            .ok()?;
    phase_on_grid(&spectrum, handoff.sample_rate_hz, curve_frequencies)
}

/// Freeze verified responses and validate their ordered acquisition provenance.
///
/// Call before resolving relative paths. Later numerical loading consumes the
/// frozen native samples instead of reopening external capture CSV files.
/// Calibration is already applied by the producer and is not applied again.
///
/// # Errors
/// Rejects changed responses, inconsistent source/microphone order, unsupported
/// repeat projections, calibration/provenance mismatches, and invalid CSV data.
pub fn freeze_capture_responses(
    config: &mut RoomConfig,
    configuration: impl AsRef<Path>,
    handoff: &CaptureHandoff,
) -> Result<()> {
    handoff.validate().map_err(anyhow::Error::msg)?;
    let root = configuration.as_ref().parent().unwrap_or(Path::new("."));
    // Handoff validation requires an explicit complete matrix for repeated or
    // partial parents. Legacy complete one-repeat handoffs remain readable.
    if config.speakers.len() != handoff.source_ids.len()
        || config
            .recording_config
            .as_ref()
            .and_then(|recording| recording.recording_sample_rate)
            != Some(handoff.sample_rate_hz)
    {
        bail!("capture configuration source count or sample rate disagrees with handoff");
    }
    // Magnitude-only sweep responses can recover measured phase from the
    // retained processed audio. The stimulus is decoded once, from its
    // hash-bound snapshot, at the handoff's own sample rate.
    let stimulus = sweep_capture_declared(config).then(|| {
        stimulus_artifact(handoff)
            .and_then(|artifact| verified_audio_samples(root, handoff, &artifact.file))
    });
    let stimulus = stimulus.flatten();
    let sweep_window = verified_sweep_window(root, handoff);
    for source_id in &handoff.source_ids {
        let Some(SpeakerConfig::Single(MeasurementSource::Multiple(source))) =
            config.speakers.get_mut(source_id)
        else {
            bail!("capture projection needs ordered multiple measurements for source {source_id}");
        };
        let capture = source
            .provenance
            .capture
            .as_ref()
            .context("capture projection has no take provenance")?;
        if source.measurements.len() != handoff.microphone_ids.len()
            || capture.takes.len() != source.measurements.len()
        {
            bail!("capture projection measurement/provenance count mismatch for {source_id}");
        }
        let mut phase_extracted = false;
        for (index, microphone_id) in handoff.microphone_ids.iter().enumerate() {
            let take = handoff
                .takes
                .iter()
                .find(|take| {
                    take.source_id == *source_id
                        && take.provenance.microphone_id == *microphone_id
                        && handoff
                            .selected_take_ids
                            .as_ref()
                            .map_or(take.repeat_index == 0, |selected| {
                                selected.iter().any(|id| id == &take.take_id)
                            })
                })
                .context("capture projection take is missing")?;
            let response_file = take
                .response_file
                .as_deref()
                .context("selected capture take has no analyzed response")?;
            let reference = &source.measurements[index];
            if reference.path().and_then(|path| path.to_str()) != Some(response_file)
                || reference.name() != Some(microphone_id.as_str())
                || capture.takes[index] != take.provenance
            {
                bail!(
                    "capture projection reference/order/provenance mismatch for {source_id}/{microphone_id}"
                );
            }
            let expected = handoff
                .artifacts
                .iter()
                .find(|asset| asset.file == response_file)
                .context("capture response is unbound")?;
            let bytes = read_bounded(
                &regular_local_file(root, response_file)?,
                MAX_RESPONSE_BYTES,
            )?;
            if bytes.len() as u64 != expected.bytes
                || crate::artifacts::sha256_hex(&bytes) != expected.sha256
            {
                bail!("capture response changed before parsing: {}", response_file);
            }
            // Stage the verified response bytes (plus its verified coherence
            // sidecar when present) under their original filenames in a private
            // temp directory so `read_curve_from_csv` resolves `<stem>-coherence.csv`
            // without ever reading unverified files from `root`.
            let stage = tempfile::tempdir()?;
            let staged_response = stage.path().join(response_file);
            std::fs::write(&staged_response, &bytes)?;
            if let Some(stem) = response_file.strip_suffix("-phase.csv") {
                let coherence_name = format!("{stem}-coherence.csv");
                if let Some(coherence_asset) = handoff
                    .artifacts
                    .iter()
                    .find(|asset| asset.file == coherence_name)
                {
                    let coherence_bytes = read_bounded(
                        &regular_local_file(root, &coherence_name)?,
                        MAX_RESPONSE_BYTES,
                    )?;
                    if coherence_bytes.len() as u64 != coherence_asset.bytes
                        || crate::artifacts::sha256_hex(&coherence_bytes) != coherence_asset.sha256
                    {
                        bail!(
                            "capture coherence sidecar changed before parsing: {}",
                            coherence_name
                        );
                    }
                    std::fs::write(stage.path().join(&coherence_name), &coherence_bytes)?;
                }
            }
            let curve = autoeq_measurements::read::read_curve_from_csv(&staged_response).map_err(
                |error| anyhow::anyhow!("invalid captured response {}: {error}", response_file),
            )?;
            curve
                .validate("verified capture response")
                .map_err(anyhow::Error::msg)?;
            match expected.role {
                CaptureArtifactRole::MagnitudeResponse => {
                    if curve.phase.is_some() {
                        bail!("magnitude-only capture response unexpectedly contains phase");
                    }
                }
                CaptureArtifactRole::ComplexResponse => {
                    if curve.phase.is_none() {
                        bail!("complex capture response is missing phase");
                    }
                }
                _ => bail!("capture response role is invalid"),
            }
            let mut curve = curve;
            if curve.phase.is_none()
                && let Some(stimulus) = stimulus.as_deref()
            {
                let frequencies: Vec<f64> = curve.freq.iter().copied().collect();
                if let Some(phase) = extract_take_phase(
                    root,
                    handoff,
                    &take.processed_audio_file,
                    stimulus,
                    sweep_window.as_ref(),
                    &frequencies,
                ) {
                    curve.phase = Some(phase.into());
                    if curve.validate("phase-augmented capture response").is_ok() {
                        phase_extracted = true;
                        log::debug!(
                            "Extracted measured phase for {source_id}/{microphone_id} from {}",
                            take.processed_audio_file
                        );
                    } else {
                        curve.phase = None;
                    }
                }
            }
            source.measurements[index] = MeasurementRef::Loaded {
                original: Box::new(reference.clone()),
                loaded_response: Box::new(curve),
            };
        }
        // Derived phase is not part of the verified response bytes, so the
        // fixed-bytes projection receipt cannot cover augmented sources.
        source.provenance.verified_fixed_projection = if phase_extracted {
            None
        } else {
            match autoeq_core::capture_handoff::verify_fixed_capture_projection(
                root, source, source_id, handoff,
            ) {
                Ok(receipt) => Some(receipt),
                Err(reason) if reason == "unsupported_fixed_capture_response_format" => None,
                Err(reason) => return Err(anyhow::Error::msg(reason)),
            }
        };
    }
    Ok(())
}
