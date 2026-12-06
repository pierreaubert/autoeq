//! Workflow-owned reservation and persistence of convolution sidecars.

use std::path::Path;

use crate::artifacts::roomeq::{
    ConvolutionArtifactKind, ReservedConvolutionArtifact, reserve_convolution_artifact,
};
use roomeq_engine::channel_result::{ConvolutionSidecarReference, GeneratedConvolutionSidecar};
use roomeq_model::ProcessingMode;

/// A logical engine reference paired with its owned, atomically claimed
/// destination. The reservation token owns the path from claim to persist:
/// two outstanding reservations can never share a destination, and
/// dropping this value without a successful persist removes the
/// placeholder (or a partially written WAV) instead of leaking it.
pub struct ReservedConvolutionSidecar {
    reference: ConvolutionSidecarReference,
    artifact: ReservedConvolutionArtifact,
}

impl ReservedConvolutionSidecar {
    pub fn reference(&self) -> &ConvolutionSidecarReference {
        &self.reference
    }

    pub fn path(&self) -> &Path {
        self.artifact.path()
    }
}

/// Reserve the single sidecar kind used by a generic channel-processing mode.
pub fn reserve_channel_convolution_sidecar(
    output_dir: &Path,
    channel_name: &str,
    mode: ProcessingMode,
    sample_rate: f64,
) -> Result<Option<ReservedConvolutionSidecar>, Box<dyn std::error::Error>> {
    let kind = match mode {
        ProcessingMode::PhaseLinear => ConvolutionArtifactKind::Fir,
        ProcessingMode::Hybrid => ConvolutionArtifactKind::ResidualFir,
        ProcessingMode::MixedPhase => ConvolutionArtifactKind::ExcessPhaseFir,
        ProcessingMode::LowLatency | ProcessingMode::WarpedIir | ProcessingMode::KautzModal => {
            return Ok(None);
        }
    };
    Ok(Some(reserve_sidecar_kind(
        output_dir,
        channel_name,
        kind,
        sample_rate,
    )?))
}

/// Reserve the Band-FIR sidecar used by the frequency-split Hybrid topology.
pub fn reserve_mixed_crossover_sidecar(
    output_dir: &Path,
    channel_name: &str,
    sample_rate: f64,
) -> Result<ReservedConvolutionSidecar, Box<dyn std::error::Error>> {
    reserve_sidecar_kind(
        output_dir,
        channel_name,
        ConvolutionArtifactKind::BandFir,
        sample_rate,
    )
}

fn reserve_sidecar_kind(
    output_dir: &Path,
    channel_name: &str,
    kind: ConvolutionArtifactKind,
    sample_rate: f64,
) -> Result<ReservedConvolutionSidecar, Box<dyn std::error::Error>> {
    let artifact = reserve_convolution_artifact(output_dir, channel_name, kind, sample_rate)?;
    let reference = ConvolutionSidecarReference::new(artifact.filename().to_string())?;
    Ok(ReservedConvolutionSidecar {
        reference,
        artifact,
    })
}

/// Persist coefficients returned by the engine to the matching reservation.
/// Only a successful write marks the reservation persisted; on failure the
/// caller's eventual drop of the reservation removes the file.
pub fn persist_convolution_sidecar(
    reservation: &mut ReservedConvolutionSidecar,
    generated: &GeneratedConvolutionSidecar,
    coefficients: &[f64],
    sample_rate: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    if generated.reference != reservation.reference {
        return Err(std::io::Error::other(format!(
            "generated convolution sidecar '{}' does not match reservation '{}'",
            generated.reference.filename(),
            reservation.reference.filename()
        ))
        .into());
    }
    math_audio_iir_fir::save_fir_to_wav(coefficients, sample_rate, reservation.artifact.path())?;
    reservation.artifact.mark_persisted();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservation_keeps_paths_out_of_engine_reference_and_avoids_collisions() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("left_fir_48000hz.wav"), b"existing").unwrap();
        let reserved = reserve_channel_convolution_sidecar(
            directory.path(),
            "left",
            ProcessingMode::PhaseLinear,
            48_000.0,
        )
        .unwrap()
        .unwrap();

        assert_eq!(reserved.reference().filename(), "left_fir_48000hz_002.wav");
        assert_eq!(
            reserved.path(),
            directory.path().join("left_fir_48000hz_002.wav")
        );
    }

    #[test]
    fn persistence_writes_matching_float_wav_and_rejects_mismatch() {
        let directory = tempfile::tempdir().unwrap();
        let mut reserved = reserve_channel_convolution_sidecar(
            directory.path(),
            "left",
            ProcessingMode::Hybrid,
            48_000.0,
        )
        .unwrap()
        .unwrap();
        let generated = GeneratedConvolutionSidecar {
            reference: reserved.reference().clone(),
            required: true,
        };
        persist_convolution_sidecar(&mut reserved, &generated, &[0.25, -0.5], 48_000).unwrap();
        let reader = hound::WavReader::open(reserved.path()).unwrap();
        assert_eq!(reader.spec().sample_rate, 48_000);
        assert_eq!(reader.spec().sample_format, hound::SampleFormat::Float);

        let mismatched = GeneratedConvolutionSidecar {
            reference: ConvolutionSidecarReference::new("other.wav").unwrap(),
            required: true,
        };
        assert!(persist_convolution_sidecar(&mut reserved, &mismatched, &[1.0], 48_000).is_err());
    }

    #[test]
    fn colliding_channel_names_keep_independent_wavs_while_both_pending() {
        // Audit regression: "A!" and "A?" sanitize to the same stem. Both
        // reservations are taken before either WAV is written; each must
        // still own a distinct destination and reload its own samples.
        let directory = tempfile::tempdir().unwrap();
        let mut first = reserve_channel_convolution_sidecar(
            directory.path(),
            "A!",
            ProcessingMode::PhaseLinear,
            48_000.0,
        )
        .unwrap()
        .unwrap();
        let mut second = reserve_channel_convolution_sidecar(
            directory.path(),
            "A?",
            ProcessingMode::PhaseLinear,
            48_000.0,
        )
        .unwrap()
        .unwrap();
        assert_ne!(first.path(), second.path());

        for (reservation, samples) in [(&mut first, [0.5_f32, -0.25]), (&mut second, [-1.0, 0.75])]
        {
            let generated = GeneratedConvolutionSidecar {
                reference: reservation.reference().clone(),
                required: true,
            };
            let coefficients: Vec<f64> = samples.iter().map(|&s| f64::from(s)).collect();
            persist_convolution_sidecar(reservation, &generated, &coefficients, 48_000).unwrap();
        }
        let first_path = first.path().to_path_buf();
        let second_path = second.path().to_path_buf();
        drop(first);
        drop(second);

        let reload = |path: &Path| -> Vec<f32> {
            hound::WavReader::open(path)
                .unwrap()
                .into_samples::<f32>()
                .collect::<Result<Vec<_>, _>>()
                .unwrap()
        };
        assert_eq!(reload(&first_path), vec![0.5, -0.25]);
        assert_eq!(reload(&second_path), vec![-1.0, 0.75]);
    }

    #[test]
    fn unpersisted_reservation_removes_placeholder_on_drop() {
        let directory = tempfile::tempdir().unwrap();
        let reserved = reserve_channel_convolution_sidecar(
            directory.path(),
            "left",
            ProcessingMode::PhaseLinear,
            48_000.0,
        )
        .unwrap()
        .unwrap();
        let path = reserved.path().to_path_buf();
        assert!(path.exists(), "reservation claims its destination");
        drop(reserved);
        assert!(!path.exists(), "abandoned reservation must not leak a file");
    }

    #[test]
    fn retry_skips_crash_placeholder_and_returns_a_valid_sidecar() {
        let directory = tempfile::tempdir().unwrap();
        let abandoned = directory.path().join("left_fir_48000hz.wav");
        std::fs::write(&abandoned, []).unwrap();
        let mut reservation = reserve_channel_convolution_sidecar(
            directory.path(),
            "left",
            ProcessingMode::PhaseLinear,
            48_000.0,
        )
        .unwrap()
        .unwrap();
        let generated = GeneratedConvolutionSidecar {
            reference: reservation.reference().clone(),
            required: true,
        };
        persist_convolution_sidecar(&mut reservation, &generated, &[0.25, -0.5], 48_000).unwrap();
        assert_ne!(reservation.path(), abandoned);
        assert_eq!(
            generated.reference.filename(),
            reservation.path().file_name().unwrap().to_str().unwrap()
        );
        assert_eq!(std::fs::metadata(&abandoned).unwrap().len(), 0);
        let mut wav = hound::WavReader::open(reservation.path()).unwrap();
        assert_eq!(wav.spec().sample_rate, 48_000);
        assert_eq!(
            wav.samples::<f32>().collect::<Result<Vec<_>, _>>().unwrap(),
            vec![0.25, -0.5]
        );
    }

    #[test]
    fn artifact_free_modes_do_not_reserve_sidecars() {
        let directory = tempfile::tempdir().unwrap();
        for mode in [
            ProcessingMode::LowLatency,
            ProcessingMode::WarpedIir,
            ProcessingMode::KautzModal,
        ] {
            assert!(
                reserve_channel_convolution_sidecar(directory.path(), "left", mode, 48_000.0)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn mixed_crossover_reserves_band_fir_sidecar() {
        let directory = tempfile::tempdir().unwrap();
        let reserved = reserve_mixed_crossover_sidecar(directory.path(), "left", 48_000.0).unwrap();

        assert_eq!(reserved.reference().filename(), "left_band_fir_48000hz.wav");
        assert_eq!(
            reserved.path(),
            directory.path().join("left_band_fir_48000hz.wav")
        );
    }
}
