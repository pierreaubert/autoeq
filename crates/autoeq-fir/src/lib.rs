//! FIR filter design and optimization
//!
//! Provides functionality to generate FIR filters matching a target frequency response,
//! with support for linear and minimum phase.
//!
//! This module wraps the core FIR design functions from `math_audio_iir_fir` and adds
//! convenience wrappers that work with the `Curve` type.

use autoeq_core::Curve;
use std::path::Path;

mod validate;
pub use validate::{CheckedKirkebyCorrection, TargetSupport};
use validate::{
    check_band, check_curve, check_excess_phase, check_sample_rate, check_support, check_taps,
};

mod cost;
pub use cost::{FirIirCostReport, RealizationCost, compare_fir_iir_cost};

// Re-export core types from math-iir-fir
pub use math_audio_iir_fir::{
    FirDesignConfig, FirPhase, WindowType,
    generate_kirkeby_correction as generate_kirkeby_correction_raw, save_fir_to_wav,
};

/// Minimum accepted tap count for the checked design API.
///
/// Below this a frequency-sampling design is degenerate (fewer degrees of
/// freedom than control points in any realistic curve); use the unchecked
/// wrappers if a trivial filter is really intended.
pub const MIN_CHECKED_TAPS: usize = 4;
/// Maximum accepted tap count for the checked design API (2^20).
pub const MAX_CHECKED_TAPS: usize = 1_048_576;
/// Maximum accepted sample rate for the checked design API (8 MHz).
pub const MAX_CHECKED_SAMPLE_RATE: f64 = 8_000_000.0;

/// Error type for the checked FIR design API.
///
/// The legacy wrappers below return bare `Vec<f64>` and forward their inputs
/// unchecked; the `*_checked` variants validate first and return this error
/// instead of propagating NaNs, panics, or meaningless coefficients.
#[derive(Debug, Clone, PartialEq)]
pub enum FirDesignError {
    /// Sample rate is non-finite, non-positive, or implausibly large.
    InvalidSampleRate { value: f64 },
    /// Tap count outside `[MIN_CHECKED_TAPS, MAX_CHECKED_TAPS]`.
    InvalidTapCount { n_taps: usize },
    /// Curve has fewer than two points.
    EmptyCurve { which: &'static str },
    /// `freq`/`spl` (or phase) array lengths disagree.
    LengthMismatch {
        which: &'static str,
        freq_len: usize,
        other_len: usize,
        other: &'static str,
    },
    /// Non-finite magnitude or frequency value.
    NonFiniteValue { which: &'static str, index: usize },
    /// Frequency grid is not strictly increasing or not positive.
    InvalidFrequencyGrid { which: &'static str, index: usize },
    /// Correction band is empty, inverted, or outside `(0, Nyquist]`.
    UnsupportedFrequencySpan {
        min_freq: f64,
        max_freq: f64,
        nyquist: f64,
    },
    /// The requested correction band does not intersect a curve's
    /// measured support, so no correction can be designed from knots.
    DisjointSupport {
        which: &'static str,
        band: [f64; 2],
        support: [f64; 2],
    },
    /// Excess-phase correction requested without measurement phase data.
    MissingPhase,
    /// Measurement phase contains a non-finite value.
    NonFinitePhase { index: usize },
}

impl std::fmt::Display for FirDesignError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidSampleRate { value } => {
                write!(f, "invalid sample rate: {value}")
            }
            Self::InvalidTapCount { n_taps } => write!(
                f,
                "invalid tap count {n_taps}: expected [{MIN_CHECKED_TAPS}, {MAX_CHECKED_TAPS}]"
            ),
            Self::EmptyCurve { which } => write!(f, "{which} curve has fewer than two points"),
            Self::LengthMismatch {
                which,
                freq_len,
                other_len,
                other,
            } => write!(
                f,
                "{which} curve length mismatch: freq has {freq_len} points but {other} has {other_len}"
            ),
            Self::NonFiniteValue { which, index } => {
                write!(f, "{which} curve has a non-finite value at index {index}")
            }
            Self::InvalidFrequencyGrid { which, index } => write!(
                f,
                "{which} curve frequency grid is not strictly increasing and positive at index {index}"
            ),
            Self::UnsupportedFrequencySpan {
                min_freq,
                max_freq,
                nyquist,
            } => write!(
                f,
                "unsupported frequency span [{min_freq}, {max_freq}] with Nyquist {nyquist}"
            ),
            Self::DisjointSupport {
                which,
                band,
                support,
            } => write!(
                f,
                "correction band [{}, {}] does not intersect {which} support [{}, {}]",
                band[0], band[1], support[0], support[1]
            ),
            Self::MissingPhase => write!(
                f,
                "excess-phase correction requested but measurement has no phase data"
            ),
            Self::NonFinitePhase { index } => {
                write!(
                    f,
                    "measurement phase has a non-finite value at index {index}"
                )
            }
        }
    }
}

impl std::error::Error for FirDesignError {}

/// Generate an FIR filter to match a target frequency response
///
/// This helper supports generic target matching for `FirPhase::Linear` and
/// `FirPhase::Minimum`. Use `generate_kirkeby_correction*` for Kirkeby
/// regularized inversion, which requires both a measurement and a target.
///
/// # Arguments
/// * `target_curve` - The target frequency response (magnitude only needed)
/// * `sample_rate` - Sample rate in Hz
/// * `n_taps` - Number of taps (coefficients) for the FIR filter
/// * `phase_type` - Desired phase characteristic
///
/// # Returns
/// * Vector of FIR coefficients
pub fn generate_fir_from_response(
    target_curve: &Curve,
    sample_rate: f64,
    n_taps: usize,
    phase_type: FirPhase,
) -> Vec<f64> {
    let config = FirDesignConfig {
        n_taps,
        sample_rate,
        phase: phase_type,
        // A causal minimum-phase impulse begins at tap zero. Symmetric windows
        // also begin at zero, which erases that leading energy and destroys
        // the minimum-phase result. Truncation is sufficient here.
        window: if phase_type == FirPhase::Minimum {
            WindowType::Rectangular
        } else {
            FirDesignConfig::default().window
        },
        ..Default::default()
    };

    // Convert Curve to raw arrays
    let freqs: Vec<f64> = target_curve.freq.to_vec();
    let magnitude_db: Vec<f64> = target_curve.spl.to_vec();

    math_audio_iir_fir::generate_fir_from_response(&freqs, &magnitude_db, &config)
}

/// Checked variant of [`generate_fir_from_response`].
///
/// Validates the sample rate, tap count, and target curve before designing.
/// The unchecked wrapper above is unchanged for backward compatibility.
///
/// # Errors
/// * [`FirDesignError::InvalidSampleRate`] for non-finite, non-positive, or
///   implausibly large sample rates.
/// * [`FirDesignError::InvalidTapCount`] for tap counts outside
///   `[MIN_CHECKED_TAPS, MAX_CHECKED_TAPS]`.
/// * [`FirDesignError::EmptyCurve`]/[`FirDesignError::LengthMismatch`]/
///   [`FirDesignError::NonFiniteValue`]/[`FirDesignError::InvalidFrequencyGrid`]
///   for malformed target curves.
pub fn generate_fir_from_response_checked(
    target_curve: &Curve,
    sample_rate: f64,
    n_taps: usize,
    phase_type: FirPhase,
) -> Result<Vec<f64>, FirDesignError> {
    check_sample_rate(sample_rate)?;
    check_taps(n_taps)?;
    check_curve(target_curve, "target")?;
    Ok(generate_fir_from_response(
        target_curve,
        sample_rate,
        n_taps,
        phase_type,
    ))
}

/// Generate Kirkeby regularized FIR correction filter from Curve
///
/// # Arguments
/// * `measurement` - Measurement curve (SPL and optionally phase)
/// * `target` - Target curve (SPL)
/// * `sample_rate` - Sample rate in Hz
/// * `n_taps` - Number of taps
/// * `min_freq` - Minimum frequency for in-band regularization
/// * `max_freq` - Maximum frequency for in-band regularization
///
/// # Returns
/// * Vector of FIR coefficients
pub fn generate_kirkeby_correction(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
) -> Vec<f64> {
    generate_kirkeby_correction_with_phase(
        measurement,
        target,
        sample_rate,
        n_taps,
        min_freq,
        max_freq,
        false, // Default: magnitude-only correction
    )
}

/// Generate Kirkeby regularized FIR correction filter with optional excess phase correction
///
/// # Arguments
/// * `measurement` - Measurement curve (SPL and optionally phase)
/// * `target` - Target curve (SPL)
/// * `sample_rate` - Sample rate in Hz
/// * `n_taps` - Number of taps
/// * `min_freq` - Minimum frequency for in-band regularization
/// * `max_freq` - Maximum frequency for in-band regularization
/// * `correct_excess_phase` - Whether to correct excess phase (requires phase data in measurement)
///
/// # Returns
/// * Vector of FIR coefficients
pub fn generate_kirkeby_correction_with_phase(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
    correct_excess_phase: bool,
) -> Vec<f64> {
    generate_kirkeby_correction_with_smoothing(
        measurement,
        target,
        sample_rate,
        n_taps,
        min_freq,
        max_freq,
        correct_excess_phase,
        0.167, // Default 1/6 octave smoothing
    )
}

/// Generate Kirkeby regularized FIR correction filter with optional excess phase correction and smoothing
///
/// # Arguments
/// * `measurement` - Measurement curve (SPL and optionally phase)
/// * `target` - Target curve (SPL)
/// * `sample_rate` - Sample rate in Hz
/// * `n_taps` - Number of taps
/// * `min_freq` - Minimum frequency for in-band regularization
/// * `max_freq` - Maximum frequency for in-band regularization
/// * `correct_excess_phase` - Whether to correct excess phase (requires phase data in measurement)
/// * `phase_smoothing_octaves` - Phase smoothing width in octaves (0.0 to disable)
///
/// # Returns
/// * Vector of FIR coefficients
#[allow(clippy::too_many_arguments)]
pub fn generate_kirkeby_correction_with_smoothing(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
    correct_excess_phase: bool,
    phase_smoothing_octaves: f64,
) -> Vec<f64> {
    generate_kirkeby_correction_with_smoothing_and_pre_ringing(
        measurement,
        target,
        sample_rate,
        n_taps,
        min_freq,
        max_freq,
        correct_excess_phase,
        phase_smoothing_octaves,
        None,
    )
}

/// Kirkeby correction variant that preserves the caller's pre-ringing policy.
#[allow(clippy::too_many_arguments)]
pub fn generate_kirkeby_correction_with_smoothing_and_pre_ringing(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
    correct_excess_phase: bool,
    phase_smoothing_octaves: f64,
    pre_ringing: Option<math_audio_iir_fir::PreRingingConfig>,
) -> Vec<f64> {
    let config = FirDesignConfig {
        n_taps,
        sample_rate,
        phase: FirPhase::Kirkeby,
        min_freq,
        max_freq,
        correct_excess_phase,
        phase_smoothing_octaves,
        pre_ringing,
        ..Default::default()
    };

    let meas_freqs: Vec<f64> = measurement.freq.to_vec();
    let meas_db: Vec<f64> = measurement.spl.to_vec();
    let meas_phase: Option<Vec<f64>> = measurement.phase.as_ref().map(|p| p.to_vec());

    // Interpolate target onto the measurement grid when needed
    let target_db = resolve_target_db_on_measurement_grid(measurement.freq.clone(), target);

    generate_kirkeby_correction_raw(
        &meas_freqs,
        &meas_db,
        meas_phase.as_deref(),
        &target_db,
        &config,
    )
}

/// Checked variant of
/// [`generate_kirkeby_correction_with_smoothing_and_pre_ringing`].
///
/// Additionally validates the correction band against the Nyquist frequency
/// and requires finite measurement phase data when `correct_excess_phase` is
/// set. All legacy `generate_kirkeby_*` wrappers above are unchanged.
///
/// # Errors
/// Same as [`generate_fir_from_response_checked`], plus
/// [`FirDesignError::UnsupportedFrequencySpan`] when the `[min_freq,
/// max_freq]` band is empty, inverted, or outside `(0, Nyquist]`, and
/// [`FirDesignError::MissingPhase`]/[`FirDesignError::NonFinitePhase`] when
/// excess-phase correction is requested without usable phase data, and
/// [`FirDesignError::DisjointSupport`] when the band intersects neither
/// the measurement support nor (for measured-knot targets) the target
/// support.
#[allow(clippy::too_many_arguments)]
pub fn generate_kirkeby_correction_with_smoothing_and_pre_ringing_checked(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
    correct_excess_phase: bool,
    phase_smoothing_octaves: f64,
    pre_ringing: Option<math_audio_iir_fir::PreRingingConfig>,
) -> Result<Vec<f64>, FirDesignError> {
    let nyquist = check_sample_rate(sample_rate)?;
    check_taps(n_taps)?;
    check_curve(measurement, "measurement")?;
    check_curve(target, "target")?;
    check_band(min_freq, max_freq, nyquist)?;
    check_excess_phase(measurement, correct_excess_phase)?;
    if !phase_smoothing_octaves.is_finite() || phase_smoothing_octaves < 0.0 {
        return Err(FirDesignError::NonFiniteValue {
            which: "phase smoothing",
            index: 0,
        });
    }
    check_support(
        measurement,
        target,
        min_freq,
        max_freq,
        TargetSupport::MeasuredKnots,
    )?;
    Ok(generate_kirkeby_correction_with_smoothing_and_pre_ringing(
        measurement,
        target,
        sample_rate,
        n_taps,
        min_freq,
        max_freq,
        correct_excess_phase,
        phase_smoothing_octaves,
        pre_ringing,
    ))
}

/// Detailed checked Kirkeby design reporting the effective band.
///
/// Like
/// [`generate_kirkeby_correction_with_smoothing_and_pre_ringing_checked`],
/// but the caller declares how target support is treated
/// ([`TargetSupport`]) and receives the band actually supported by the
/// measurement (and target knots, when measured) alongside the
/// coefficients. The design itself still uses the requested band;
/// `effective_band_hz` reports where measured knots back it.
///
/// # Errors
/// As the checked variant, plus [`FirDesignError::DisjointSupport`]
/// when the band does not intersect measurement support, or target
/// support for measured-knot targets.
#[allow(clippy::too_many_arguments)]
pub fn generate_kirkeby_correction_detailed_checked(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
    correct_excess_phase: bool,
    phase_smoothing_octaves: f64,
    pre_ringing: Option<math_audio_iir_fir::PreRingingConfig>,
    target_support: TargetSupport,
) -> Result<CheckedKirkebyCorrection, FirDesignError> {
    let nyquist = check_sample_rate(sample_rate)?;
    check_taps(n_taps)?;
    check_curve(measurement, "measurement")?;
    check_curve(target, "target")?;
    check_band(min_freq, max_freq, nyquist)?;
    check_excess_phase(measurement, correct_excess_phase)?;
    if !phase_smoothing_octaves.is_finite() || phase_smoothing_octaves < 0.0 {
        return Err(FirDesignError::NonFiniteValue {
            which: "phase smoothing",
            index: 0,
        });
    }
    let effective_band_hz = check_support(measurement, target, min_freq, max_freq, target_support)?;
    Ok(CheckedKirkebyCorrection {
        coefficients: generate_kirkeby_correction_with_smoothing_and_pre_ringing(
            measurement,
            target,
            sample_rate,
            n_taps,
            min_freq,
            max_freq,
            correct_excess_phase,
            phase_smoothing_octaves,
            pre_ringing,
        ),
        effective_band_hz,
    })
}

/// Checked variant of [`generate_kirkeby_correction`].
#[allow(clippy::too_many_arguments)]
pub fn generate_kirkeby_correction_checked(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
) -> Result<Vec<f64>, FirDesignError> {
    generate_kirkeby_correction_with_phase_checked(
        measurement,
        target,
        sample_rate,
        n_taps,
        min_freq,
        max_freq,
        false,
    )
}

/// Checked variant of [`generate_kirkeby_correction_with_phase`].
#[allow(clippy::too_many_arguments)]
pub fn generate_kirkeby_correction_with_phase_checked(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
    correct_excess_phase: bool,
) -> Result<Vec<f64>, FirDesignError> {
    generate_kirkeby_correction_with_smoothing_checked(
        measurement,
        target,
        sample_rate,
        n_taps,
        min_freq,
        max_freq,
        correct_excess_phase,
        0.167,
    )
}

/// Checked variant of [`generate_kirkeby_correction_with_smoothing`].
#[allow(clippy::too_many_arguments)]
pub fn generate_kirkeby_correction_with_smoothing_checked(
    measurement: &Curve,
    target: &Curve,
    sample_rate: f64,
    n_taps: usize,
    min_freq: f64,
    max_freq: f64,
    correct_excess_phase: bool,
    phase_smoothing_octaves: f64,
) -> Result<Vec<f64>, FirDesignError> {
    generate_kirkeby_correction_with_smoothing_and_pre_ringing_checked(
        measurement,
        target,
        sample_rate,
        n_taps,
        min_freq,
        max_freq,
        correct_excess_phase,
        phase_smoothing_octaves,
        None,
    )
}

/// Resolve target SPL values onto the measurement frequency grid.
///
/// Grids are compared element-wise (with tolerance): equal lengths alone do
/// not imply the same grid, and index-aligned copying of a mismatched target
/// would place corrections at the wrong frequencies.
pub fn resolve_target_db_on_measurement_grid(
    measurement_freq: ndarray::Array1<f64>,
    target: &Curve,
) -> Vec<f64> {
    const GRID_TOLERANCE_HZ: f64 = 1e-6;
    let same_grid = target.freq.len() == measurement_freq.len()
        && target.freq.iter().zip(measurement_freq.iter()).all(
            |(&target_frequency, &measurement_frequency)| {
                (target_frequency - measurement_frequency).abs()
                    <= GRID_TOLERANCE_HZ * measurement_frequency.max(1.0)
            },
        );
    if same_grid {
        return target.spl.to_vec();
    }
    autoeq_core::interpolate(&measurement_freq, target)
        .spl
        .to_vec()
}

/// Save FIR coefficients to a WAV file (32-bit float mono)
///
/// Convenience wrapper that takes a Path reference.
pub fn save_fir_wav(
    coeffs: &[f64],
    sample_rate: u32,
    path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    save_fir_to_wav(coeffs, sample_rate, path)
}
