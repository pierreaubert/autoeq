//! Input validation for the checked FIR design API.

use super::{Curve, FirDesignError, MAX_CHECKED_SAMPLE_RATE, MAX_CHECKED_TAPS, MIN_CHECKED_TAPS};

pub(super) fn check_sample_rate(sample_rate: f64) -> Result<f64, FirDesignError> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 || sample_rate > MAX_CHECKED_SAMPLE_RATE {
        return Err(FirDesignError::InvalidSampleRate { value: sample_rate });
    }
    Ok(sample_rate / 2.0)
}

pub(super) fn check_taps(n_taps: usize) -> Result<(), FirDesignError> {
    if !(MIN_CHECKED_TAPS..=MAX_CHECKED_TAPS).contains(&n_taps) {
        return Err(FirDesignError::InvalidTapCount { n_taps });
    }
    Ok(())
}

pub(super) fn check_curve(curve: &Curve, which: &'static str) -> Result<(), FirDesignError> {
    if curve.freq.len() < 2 || curve.spl.len() < 2 {
        return Err(FirDesignError::EmptyCurve { which });
    }
    if curve.freq.len() != curve.spl.len() {
        return Err(FirDesignError::LengthMismatch {
            which,
            freq_len: curve.freq.len(),
            other_len: curve.spl.len(),
            other: "spl",
        });
    }
    if let Some(phase) = curve.phase.as_ref()
        && phase.len() != curve.freq.len()
    {
        return Err(FirDesignError::LengthMismatch {
            which,
            freq_len: curve.freq.len(),
            other_len: phase.len(),
            other: "phase",
        });
    }
    for (index, (&freq, &spl)) in curve.freq.iter().zip(curve.spl.iter()).enumerate() {
        if !freq.is_finite() || !spl.is_finite() {
            return Err(FirDesignError::NonFiniteValue { which, index });
        }
        if freq <= 0.0 || (index > 0 && freq <= curve.freq[index - 1]) {
            return Err(FirDesignError::InvalidFrequencyGrid { which, index });
        }
    }
    Ok(())
}

pub(super) fn check_band(min_freq: f64, max_freq: f64, nyquist: f64) -> Result<(), FirDesignError> {
    if !min_freq.is_finite()
        || !max_freq.is_finite()
        || min_freq <= 0.0
        || max_freq <= min_freq
        || min_freq >= nyquist
        || max_freq > nyquist
    {
        return Err(FirDesignError::UnsupportedFrequencySpan {
            min_freq,
            max_freq,
            nyquist,
        });
    }
    Ok(())
}

/// How the checked Kirkeby design treats target support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetSupport {
    /// The target is defined by measured knots: the correction band
    /// must intersect the target support.
    MeasuredKnots,
    /// The target is deliberately analytic/extended: edge-held values
    /// outside its knots are the caller's declared definition.
    AnalyticExtended,
}

/// Result of the detailed checked Kirkeby design.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckedKirkebyCorrection {
    /// FIR coefficients (length = requested tap count).
    pub coefficients: Vec<f64>,
    /// Band actually supported by measurement (and target knots,
    /// unless analytic): requested band intersected with support.
    pub effective_band_hz: [f64; 2],
}

fn support_of(curve: &Curve) -> [f64; 2] {
    [curve.freq[0], curve.freq[curve.freq.len() - 1]]
}

/// Intersect the requested band with measurement support (always
/// required: correction cannot be designed from unmeasured knots) and,
/// for measured-knot targets, with target support.
pub(super) fn check_support(
    measurement: &Curve,
    target: &Curve,
    min_freq: f64,
    max_freq: f64,
    target_support: TargetSupport,
) -> Result<[f64; 2], FirDesignError> {
    let measurement_support = support_of(measurement);
    let mut lo = min_freq.max(measurement_support[0]);
    let mut hi = max_freq.min(measurement_support[1]);
    if lo >= hi {
        return Err(FirDesignError::DisjointSupport {
            which: "measurement",
            band: [min_freq, max_freq],
            support: measurement_support,
        });
    }
    if target_support == TargetSupport::MeasuredKnots {
        let support = support_of(target);
        lo = lo.max(support[0]);
        hi = hi.min(support[1]);
        if lo >= hi {
            return Err(FirDesignError::DisjointSupport {
                which: "target",
                band: [min_freq, max_freq],
                support,
            });
        }
    }
    Ok([lo, hi])
}

pub(super) fn check_excess_phase(
    measurement: &Curve,
    correct_excess_phase: bool,
) -> Result<Option<Vec<f64>>, FirDesignError> {
    if !correct_excess_phase {
        return Ok(None);
    }
    let Some(phase) = measurement.phase.as_ref() else {
        return Err(FirDesignError::MissingPhase);
    };
    if phase.len() != measurement.freq.len() {
        return Err(FirDesignError::LengthMismatch {
            which: "measurement",
            freq_len: measurement.freq.len(),
            other_len: phase.len(),
            other: "phase",
        });
    }
    for (index, &value) in phase.iter().enumerate() {
        if !value.is_finite() {
            return Err(FirDesignError::NonFinitePhase { index });
        }
    }
    Ok(Some(phase.to_vec()))
}
