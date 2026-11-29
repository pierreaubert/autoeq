//! Declared impulse-response analysis settings, capture handoffs, and WAV decoding.
//!
//! This accepts already acquired/deconvolved, calibrated IRs, not arbitrary sweep
//! recordings. The full imported IR is evaluated with the existing DTFT kernel;
//! no window, recentering, normalization, resampling, or fitted alignment is added.

use anyhow::{Context, Result, bail};
use roomeq_engine::quality::{CaptureTolerances, DeclaredAlignment};
use serde::{Deserialize, Serialize};

/// Analysis convention for a full imported discrete-time impulse response.
pub const IR_ANALYSIS_METHOD: &str = "full_ir_dtft_v1";
// Computational limits for the direct DTFT path, not acoustic validity thresholds.
// Larger records need a future FFT implementation; they must not be truncated.
const MAX_IR_SAMPLES: usize = 1_048_576;
pub(super) const MAX_DTFT_WORK: usize = 16_777_216;

/// Acquisition/analysis settings that must match the predeclared plan exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IrAnalysisSettings {
    /// Must equal `full_ir_dtft_v1`; a WAV extension does not identify an IR.
    pub method: String,
    /// Calibration artifact identity used by prediction and capture.
    pub calibration_id: String,
    /// Common timing reference retained at sample zero; never individually recentered.
    pub timing_reference_id: String,
    /// Calibrated offset added to `20 log10(|DTFT(IR)|)`; never fitted.
    pub magnitude_offset_db: f64,
}

/// Separately acquired silent-playback recording and pressure calibration resource.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmbientNoiseCapture {
    /// Absolute path or path relative to the candidate capture directory.
    pub path: String,
    /// SHA-256 of exact noise WAV bytes.
    pub file_sha256: String,
    /// Calibration JSON path, resolved relative to the candidate capture directory.
    pub calibration_path: String,
    /// SHA-256 of exact calibration JSON bytes.
    pub calibration_sha256: String,
    /// Candidate graph installed during the declared silent-playback recording.
    pub graph_id: String,
    /// Source/path identity matching the associated comparison.
    pub source: String,
    /// Seat identity matching the associated comparison.
    pub seat: String,
    /// Acquisition gain/path identity matching the calibration resource.
    pub acquisition_gain_id: String,
    /// Must be `silent`: stimulus off with the declared playback path retained.
    pub playback_state: String,
    /// Room/equipment state, gain, stationary microphone, and operating conditions.
    pub conditions: String,
    /// Synthetic data cannot establish recorded ambient conditions.
    pub synthetic: bool,
    /// Explicit spectral analysis settings and acquisition-supported band.
    pub settings: roomeq_engine::quality::CapturedNoiseSettings,
}

/// A separately captured baseline under the same source, seat, and stimulus.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaselineIrCapture {
    /// Absolute path or path relative to the candidate WAV's directory.
    pub path: String,
    pub file_sha256: String,
    pub graph_id: String,
    pub source: String,
    pub seat: String,
    pub stimulus_hash: String,
    pub settings: IrAnalysisSettings,
    pub valid_band_hz: [f64; 2],
    pub synthetic: bool,
}

/// Operator-declared IR handoff accompanying a capture file.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IrCaptureAnalysis {
    /// Separate silent-playback recording with numeric, hash-bound pressure calibration.
    #[serde(default)]
    pub ambient_noise: Option<AmbientNoiseCapture>,
    /// Optional matched decay diagnostic with explicitly declared noise and fit budgets.
    #[serde(default)]
    pub decay: Option<roomeq_engine::quality::MatchedDecaySettings>,
    /// Optional separately captured baseline for matched raw IR/step diagnostics.
    #[serde(default)]
    pub baseline: Option<BaselineIrCapture>,
    /// SHA-256 of the exact imported WAV bytes.
    pub file_sha256: String,
    pub settings: IrAnalysisSettings,
    /// Acquisition-supported band, including usable SNR/window support.
    pub valid_band_hz: [f64; 2],
}

/// Predeclared source/seat prediction and budgets carried by a coverage plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IrComparisonPlan {
    pub source: String,
    pub seat: String,
    pub prediction: roomeq_model::CurveData,
    pub settings: IrAnalysisSettings,
    pub band_hz: [f64; 2],
    pub alignment: DeclaredAlignment,
    pub tolerances: CaptureTolerances,
    /// Synthetic plant inputs cannot establish recorded-playback agreement.
    #[serde(default)]
    pub synthetic_prediction: bool,
    /// Declared observation length used to guard generated timing grids.
    #[serde(default)]
    pub max_capture_samples: Option<usize>,
}

pub(super) fn known(value: &str) -> bool {
    !value.trim().is_empty()
        && !["unknown", "uncalibrated", "unavailable"]
            .iter()
            .any(|sentinel| value.trim().eq_ignore_ascii_case(sentinel))
}

pub(super) fn decode_ir(bytes: &[u8], rate: f64) -> Result<Vec<f64>> {
    decode_mono_wav(bytes, rate, "IR")
}

pub(super) fn decode_mono_wav(bytes: &[u8], rate: f64, kind: &str) -> Result<Vec<f64>> {
    let reader = hound::WavReader::new(std::io::Cursor::new(bytes))
        .with_context(|| format!("Cannot decode declared {kind}"))?;
    let spec = reader.spec();
    if spec.channels != 1 || f64::from(spec.sample_rate) != rate {
        bail!("{kind} comparison requires a mono WAV at the planned sample rate");
    }
    if reader.duration() as usize > MAX_IR_SAMPLES {
        bail!("{kind} exceeds the supported comparison length; no truncation was performed");
    }
    let samples: Vec<f64> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .map(|value| value.map(f64::from))
            .collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 2.0_f64.powi(i32::from(spec.bits_per_sample) - 1);
            reader
                .into_samples::<i32>()
                .map(|value| value.map(|value| f64::from(value) / scale))
                .collect::<Result<_, _>>()?
        }
    };
    if samples.is_empty() || samples.iter().any(|sample| !sample.is_finite()) {
        bail!("{kind} comparison needs nonempty finite samples");
    }
    Ok(samples)
}
