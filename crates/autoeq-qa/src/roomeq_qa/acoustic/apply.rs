
use super::helpers::level_error_sign;
use roomeq_model::Curve;
use roomeq_model::quality::HeadPositionPerturbationConfig;

pub(super) fn apply_deterministic_measurement_noise(
    curve: &mut Curve,
    seed: u64,
    peak_db: f64,
    coherence_floor: f64,
) {
    let mut state = seed.max(1);
    for value in &mut curve.spl {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let unit = state as f64 / u64::MAX as f64;
        *value += (2.0 * unit - 1.0) * peak_db;
    }
    curve.coherence = Some(ndarray::Array1::from_elem(
        curve.freq.len(),
        coherence_floor,
    ));
}

/// Apply a bounded, deterministic head-position sensitivity proxy.
///
/// The level perturbation is intentionally concentrated above the transition
/// region, where small listener/microphone moves most often change directivity
/// and interference.  A timing perturbation is applied only when a measured
/// phase vector exists; returning `false` keeps that evidence gap explicit.
pub(super) fn apply_head_position_perturbation(
    curve: &mut Curve,
    seed: u64,
    config: &HeadPositionPerturbationConfig,
    schroeder_hz: Option<f64>,
) -> bool {
    let transition_hz = schroeder_hz.unwrap_or(300.0).max(100.0);
    let sign = if level_error_sign(seed, 0) { 1.0 } else { -1.0 };
    for (index, (frequency, level)) in curve.freq.iter().zip(curve.spl.iter_mut()).enumerate() {
        if !frequency.is_finite() || *frequency <= 0.0 {
            continue;
        }
        let upper_weight = ((*frequency / transition_hz).log2() / 2.0).clamp(0.0, 1.0);
        let ripple = ((*frequency).log2() * 3.17 + seed as f64 * 0.000_001 + index as f64).sin();
        *level += sign * config.level_db * upper_weight * (0.5 + 0.5 * ripple);
    }
    if config.timing_ms == 0.0 {
        return true;
    }
    let Some(phase) = curve.phase.as_mut() else {
        return false;
    };
    for (frequency, phase_deg) in curve.freq.iter().zip(phase.iter_mut()) {
        *phase_deg += sign * 360.0 * frequency * config.timing_ms / 1_000.0;
    }
    curve.min_phase = None;
    curve.excess_phase = None;
    curve.excess_delay_ms = None;
    true
}
