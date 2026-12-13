//! Shared result and artifact-reference types for single-channel processing.

use autoeq_core::{AutoeqError, Curve, Result};
use autoeq_optim::optim::OptimizerRunEvidence;
use math_audio_iir_fir::Biquad;
use roomeq_model::ChannelDspChain;

use crate::channel_target::TargetContext;
pub use crate::segment_support::SegmentSupportReport;

pub(crate) fn subtract_target_tilt(curve: &Curve, target: &TargetContext) -> Curve {
    if let Some(tilt_curve) = &target.target_tilt_curve {
        Curve {
            freq: curve.freq.clone(),
            spl: &curve.spl - &autoeq_core::interpolate_log_space(&curve.freq, tilt_curve).spl,
            phase: curve.phase.clone(),
            coherence: curve.coherence.clone(),
            noise_floor_db: curve.noise_floor_db.clone(),
            thd_db: curve.thd_db.clone(),
            compression_db: curve.compression_db.clone(),
            resolution: Some(curve.retained_resolution()),
            ..Curve::default()
        }
    } else {
        curve.clone()
    }
}

/// Logical filename for a workflow-owned convolution sidecar.
///
/// This type deliberately cannot carry a directory or filesystem path.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConvolutionSidecarReference {
    filename: String,
}

impl ConvolutionSidecarReference {
    pub fn new(filename: impl Into<String>) -> Result<Self> {
        let filename = filename.into();
        if filename.is_empty()
            || filename == "."
            || filename == ".."
            || filename.contains('/')
            || filename.contains('\\')
        {
            return Err(AutoeqError::InvalidConfiguration {
                message: format!(
                    "convolution sidecar reference must be a logical filename, got '{filename}'"
                ),
            });
        }
        Ok(Self { filename })
    }

    pub fn filename(&self) -> &str {
        &self.filename
    }
}

/// Metadata for coefficients that the workflow must persist after execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedConvolutionSidecar {
    pub reference: ConvolutionSidecarReference,
    /// Whether a write failure invalidates the channel result.
    pub required: bool,
}

/// Complete in-memory result for one processed channel.
pub struct ChannelProcessingResult {
    pub channel: ChannelDspChain,
    pub pre_score: f64,
    pub post_score: f64,
    pub raw_pre_eq_curve: Curve,
    pub raw_post_eq_curve: Curve,
    /// PEQ parameter summaries, not a complete serialized playback transfer.
    ///
    /// Kautz mode leaves this empty: its linear bank weights live in `channel`
    /// and cannot be represented as PEQ dB gains. Use the serialized topology
    /// for section counts, gain constraints, response replay, and export.
    pub filters: Vec<Biquad>,
    pub mean_spl: f64,
    pub arrival_time_ms: Option<f64>,
    pub fir_coeffs: Option<Vec<f64>>,
    pub convolution_sidecar: Option<GeneratedConvolutionSidecar>,
    pub optimizer_evidence: Vec<OptimizerRunEvidence>,
    /// Per-filter audibility decisions, retained through export/reporting.
    pub audibility_veto: Vec<roomeq_model::FilterVetoVerdict>,
    /// Frozen-chain adjudication summary, when the veto post-pass ran.
    pub veto_adjudication: Option<roomeq_model::VetoAdjudicationReport>,
    /// Multi-segment authorization report, present only when the channel
    /// declares two or more usable bands. `None` preserves legacy behavior.
    pub segment_support: Option<SegmentSupportReport>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_tilt_keeps_original_measurement_support() {
        let measured = Curve {
            freq: ndarray::arr1(&[100.0, 1000.0, 10_000.0]),
            spl: ndarray::arr1(&[80.0, 80.0, 80.0]),
            ..Default::default()
        };
        let expanded = autoeq_core::interpolate_log_space(
            &ndarray::arr1(&[20.0, 100.0, 1000.0, 10_000.0, 20_000.0]),
            &measured,
        );
        let target = TargetContext {
            target_tilt_curve: Some(measured.clone()),
            min_freq: 20.0,
            max_freq: 20_000.0,
            pre_score: 0.0,
            mean_spl: 80.0,
            cea2034_active: false,
        };
        let corrected = subtract_target_tilt(&expanded, &target);
        assert_eq!(
            corrected.retained_resolution().support_band_hz(),
            Some([100.0, 10_000.0])
        );
    }

    #[test]
    fn sidecar_reference_accepts_filename_but_rejects_paths() {
        assert_eq!(
            ConvolutionSidecarReference::new("left_fir_48000hz.wav")
                .unwrap()
                .filename(),
            "left_fir_48000hz.wav"
        );
        for invalid in [
            "",
            ".",
            "..",
            "/tmp/filter.wav",
            "nested/filter.wav",
            "C:\\filter.wav",
        ] {
            assert!(ConvolutionSidecarReference::new(invalid).is_err());
        }
    }
}
