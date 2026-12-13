use super::helpers::smooth_phase_log_freq;
use super::types::PhaseDecomposition;
use crate::Curve;
use autoeq_core::phase_utils;
use log::info;

/// Configuration for mixed-phase correction.
#[derive(Debug, Clone)]
pub struct MixedPhaseConfig {
    /// Maximum FIR length in milliseconds for excess phase correction.
    /// Shorter = less latency, but less correction.
    /// Default: 10.0 ms (480 taps at 48 kHz)
    pub max_fir_length_ms: f64,

    /// Pre-ringing threshold in dB relative to main tap.
    /// Default: -30.0 dB
    pub pre_ringing_threshold_db: f64,

    /// Minimum correction depth from spatial robustness analysis.
    /// Excess phase correction is only applied at frequencies where
    /// the correction depth exceeds this value.
    /// Default: 0.5 (only correct where spatially consistent)
    pub min_spatial_depth: f64,

    /// Smoothing width in octaves for excess phase before FIR generation.
    /// Reduces noise in phase measurements. Default: 1/6 octave.
    pub phase_smoothing_octaves: f64,
}

impl Default for MixedPhaseConfig {
    fn default() -> Self {
        Self {
            max_fir_length_ms: 10.0,
            pre_ringing_threshold_db: -30.0,
            min_spatial_depth: 0.5,
            phase_smoothing_octaves: 1.0 / 6.0,
        }
    }
}

/// Decompose a room measurement into minimum-phase and excess phase components.
///
/// The minimum phase is reconstructed from the magnitude response via Hilbert transform.
/// The excess phase is the difference between measured phase and minimum phase.
/// The excess phase is further decomposed into a linear delay component and a residual.
///
/// # Arguments
/// * `measurement` - Room measurement with phase data
/// * `config` - Mixed-phase configuration
///
/// # Returns
/// * `(minimum_phase_deg, excess_phase_deg, delay_ms, residual_phase_deg)` or error
pub fn decompose_phase(
    measurement: &Curve,
    config: &MixedPhaseConfig,
) -> Result<PhaseDecomposition, String> {
    let measured_phase = measurement
        .phase
        .as_ref()
        .ok_or("Mixed-phase correction requires phase data in measurements")?;
    if measurement.freq.is_empty()
        || measurement.freq.len() != measurement.spl.len()
        || measured_phase.len() != measurement.freq.len()
        || measurement
            .freq
            .iter()
            .any(|frequency| !frequency.is_finite() || *frequency <= 0.0)
        || measurement
            .freq
            .iter()
            .zip(measurement.freq.iter().skip(1))
            .any(|(left, right)| right <= left)
    {
        return Err(
            "Mixed-phase correction requires non-empty, aligned positive frequency, SPL, and phase arrays"
                .to_string(),
        );
    }

    // Unwrap measured phase only if wrapped (avoid corrupting already-unwrapped
    // room-delay phase on sparse log grids).
    let unwrapped_phase = phase_utils::ensure_unwrapped_phase_degrees(measured_phase);

    // Reconstruct minimum phase from magnitude
    let min_phase = phase_utils::reconstruct_minimum_phase(&measurement.freq, &measurement.spl);

    // Compute excess phase
    let excess_phase = phase_utils::compute_excess_phase(&unwrapped_phase, &min_phase);

    // Decompose excess phase into linear delay + residual
    let (delay_ms, residual) =
        phase_utils::estimate_delay_from_excess_phase(&measurement.freq, &excess_phase);

    info!(
        "  Mixed-phase decomposition: delay={:.2} ms, residual phase range={:.1}°",
        delay_ms,
        residual.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - residual.iter().cloned().fold(f64::INFINITY, f64::min),
    );

    // Apply phase smoothing to residual if configured
    let smoothed_residual = if config.phase_smoothing_octaves > 0.0 {
        smooth_phase_log_freq(&residual, &measurement.freq, config.phase_smoothing_octaves)
    } else {
        residual.clone()
    };

    Ok((min_phase, excess_phase, delay_ms, smoothed_residual))
}
