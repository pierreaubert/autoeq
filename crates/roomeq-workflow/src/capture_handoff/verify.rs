
use super::consts::MAX_ARTIFACT_BYTES;
use super::consts::MAX_METADATA_BYTES;
use super::helpers::read_bounded;
use super::helpers::regular_local_file;
use anyhow::{Context, Result, bail};
use autoeq_core::capture_handoff::{
    CAPTURE_HANDOFF_FILENAME, CaptureArtifactIdentity, CaptureArtifactRole, CaptureCompletion,
    CaptureHandoff,
};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, Write};
use std::path::Path;

pub(super) fn verify_file(
    path: &Path,
    expected: &CaptureArtifactIdentity,
) -> Result<Option<tempfile::NamedTempFile>> {
    if expected.bytes > MAX_ARTIFACT_BYTES {
        bail!(
            "capture artifact exceeds its streaming size budget: {}",
            expected.file
        );
    }
    let mut input = std::fs::File::open(path)?;
    if input.metadata()?.len() != expected.bytes {
        bail!("capture artifact byte count changed: {}", expected.file);
    }
    // WAV validation consumes these exact hashed bytes. A private disk snapshot
    // keeps bounded-memory streaming without reopening a mutable source file.
    let mut audio_snapshot = matches!(
        expected.role,
        CaptureArtifactRole::RawAudio | CaptureArtifactRole::ProcessedAudio
    )
    .then(tempfile::NamedTempFile::new)
    .transpose()?;
    let mut hash = Sha256::new();
    let mut count = 0_u64;
    let mut buffer = [0_u8; 65536];
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        count += read as u64;
        if count > expected.bytes {
            bail!(
                "capture artifact grew during verification: {}",
                expected.file
            );
        }
        hash.update(&buffer[..read]);
        if let Some(snapshot) = audio_snapshot.as_mut() {
            snapshot.write_all(&buffer[..read])?;
        }
    }
    if count != expected.bytes
        || hash
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
            != expected.sha256
    {
        bail!("capture artifact SHA-256 changed: {}", expected.file);
    }
    if let Some(snapshot) = audio_snapshot.as_mut() {
        snapshot.flush()?;
        snapshot.as_file_mut().rewind()?;
    }
    Ok(audio_snapshot)
}

pub(super) fn verify_audio_metadata(input: &mut std::fs::File, rate: u32) -> Result<()> {
    let mut reader = hound::WavReader::new(input).context("invalid capture audio WAV")?;
    let spec = reader.spec();
    if spec.sample_rate != rate
        || spec.channels != 1
        || spec.bits_per_sample != 32
        || spec.sample_format != hound::SampleFormat::Float
        || reader.duration() == 0
        || reader.duration() > 16_000_000
    {
        bail!("capture audio format/rate/length disagrees with handoff");
    }
    for sample in reader.samples::<f32>() {
        if !sample?.is_finite() {
            bail!("capture audio contains nonfinite samples");
        }
    }
    Ok(())
}

/// Verify an acquisition sidecar associated with a configuration, when present.
///
/// Legacy configurations without a sidecar remain supported without an inventory
/// claim. The supplied configuration bytes are checked directly before overrides.
///
/// # Errors
/// Rejects invalid/partial handoffs, changed assets, wrong configuration identity,
/// symbolic links, invalid portable paths, and unsupported metadata sizes.
pub fn verify_capture_handoff(
    configuration: impl AsRef<Path>,
    configuration_bytes: &[u8],
) -> Result<Option<CaptureHandoff>> {
    let configuration = configuration.as_ref();
    let root = configuration.parent().unwrap_or(Path::new("."));
    let sidecar = root.join(CAPTURE_HANDOFF_FILENAME);
    match std::fs::symlink_metadata(&sidecar) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
        Ok(metadata) if !metadata.file_type().is_file() => {
            bail!("capture handoff must be a regular file")
        }
        Ok(_) => {}
    }
    let bytes = read_bounded(&sidecar, MAX_METADATA_BYTES)?;
    let handoff: CaptureHandoff =
        serde_json::from_slice(&bytes).context("invalid capture handoff JSON")?;
    handoff.validate().map_err(anyhow::Error::msg)?;
    if handoff.completion != CaptureCompletion::Complete && handoff.selected_take_ids.is_none() {
        bail!(
            "capture acquisition is partial ({:?}) and has no explicit complete take matrix",
            handoff.completion
        );
    }
    if configuration.file_name().and_then(|name| name.to_str()) != Some(&handoff.configuration_file)
    {
        bail!("capture handoff belongs to a different configuration");
    }
    let config_identity = handoff
        .artifacts
        .iter()
        .find(|asset| asset.file == handoff.configuration_file)
        .context("capture configuration is unbound")?;
    if configuration_bytes.len() as u64 != config_identity.bytes
        || crate::artifacts::sha256_hex(configuration_bytes) != config_identity.sha256
    {
        bail!("capture configuration SHA-256 changed");
    }
    for artifact in &handoff.artifacts {
        let path = regular_local_file(root, &artifact.file)?;
        if let Some(mut snapshot) = verify_file(&path, artifact)? {
            verify_audio_metadata(snapshot.as_file_mut(), handoff.sample_rate_hz)?;
        }
    }
    Ok(Some(handoff))
}
