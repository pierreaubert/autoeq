
use super::helpers::grids_match;
use super::types::SeatProvenance;
use crate::Curve;
use ndarray::Array1;
use std::error::Error;

/// Explicit measurement contract for a coherent (complex-mean) average.
///
/// A coherent average is only meaningful for calibrated, time-aligned seats
/// with trustworthy phase. The loader enforces that here instead of
/// exposing an always-on hybrid: `seats` must identify every input curve in
/// order, each seat's `phase_confidence` must clear `min_phase_confidence`,
/// and — unless the caller opts out — every seat must carry a
/// `calibration_id`.
#[derive(Debug, Clone)]
pub struct CoherentAverageContract {
    /// One entry per input curve, in input order.
    pub seats: Vec<SeatProvenance>,
    /// Minimum accepted `phase_confidence` per seat (missing counts as 0).
    pub min_phase_confidence: f64,
    /// When true (default), every seat must carry a `calibration_id`.
    pub require_calibration: bool,
}

impl Default for CoherentAverageContract {
    fn default() -> Self {
        Self {
            seats: Vec::new(),
            min_phase_confidence: 0.8,
            require_calibration: true,
        }
    }
}

/// Coherent (complex-pressure mean) average under an explicit contract.
///
/// Magnitude **and** angle both come from the mean complex pressure, so the
/// result is a genuine single complex response — never an RMS magnitude
/// with a grafted-on angle. Fails when any curve lacks phase, when the
/// contract's seat list does not cover every curve, when a seat's phase
/// confidence is below the contract minimum, when calibration is required
/// but missing, or when seats cancel completely (non-finite magnitude).
pub fn coherent_average_measurement(
    curves: &[Curve],
    contract: &CoherentAverageContract,
) -> Result<Curve, Box<dyn Error>> {
    coherent_average_measurement_weighted(curves, &vec![1.0; curves.len()], contract)
}

/// Compute a coherent pressure average using positive per-curve weights.
///
/// # Errors
/// Returns an error for invalid weights or an unsatisfied coherent contract.
pub fn coherent_average_measurement_weighted(
    curves: &[Curve],
    weights: &[f64],
    contract: &CoherentAverageContract,
) -> Result<Curve, Box<dyn Error>> {
    if !contract.min_phase_confidence.is_finite()
        || !(0.0..=1.0).contains(&contract.min_phase_confidence)
    {
        return Err(
            "coherent average minimum phase confidence must be finite and in [0, 1]".into(),
        );
    }
    if curves.is_empty() {
        return Err("coherent average needs at least one curve".into());
    }
    if weights.len() != curves.len() || weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
        return Err("coherent average requires one finite positive weight per curve".into());
    }
    let max_weight = weights.iter().copied().fold(0.0_f64, f64::max);
    let weights: Vec<_> = weights.iter().map(|weight| weight / max_weight).collect();
    let total_weight: f64 = weights.iter().sum();
    if contract.seats.len() != curves.len() {
        return Err(format!(
            "coherent average needs one contracted seat per curve ({} seats, {} curves)",
            contract.seats.len(),
            curves.len()
        )
        .into());
    }
    let freqs = curves[0].freq.clone();
    if !curves.iter().all(|curve| grids_match(&freqs, &curve.freq)) {
        return Err("coherent average needs overlap-aligned curves".into());
    }
    for (index, curve) in curves.iter().enumerate() {
        curve.validate("coherent average input")?;
        if curve
            .phase
            .as_ref()
            .is_none_or(|phase| phase.len() != curve.freq.len())
        {
            return Err(format!(
                "coherent average requires measured phase on every seat (seat {} has none)",
                contract.seats[index].seat_id
            )
            .into());
        }
    }
    for seat in &contract.seats {
        if contract.require_calibration
            && seat
                .calibration_id
                .as_ref()
                .is_none_or(|id| id.trim().is_empty())
        {
            return Err(format!(
                "coherent average requires a calibration identity for seat '{}'",
                seat.seat_id
            )
            .into());
        }
        if seat
            .phase_confidence
            .is_some_and(|confidence| !confidence.is_finite() || !(0.0..=1.0).contains(&confidence))
        {
            return Err(format!("seat '{}' has invalid phase confidence", seat.seat_id).into());
        }
        if seat.phase_confidence.unwrap_or(0.0) < contract.min_phase_confidence {
            return Err(format!(
                "seat '{}' phase confidence ({:?}) is below the coherent-average minimum {}",
                seat.seat_id, seat.phase_confidence, contract.min_phase_confidence
            )
            .into());
        }
    }

    let mut real_sum = Array1::<f64>::zeros(freqs.len());
    let mut imag_sum = Array1::<f64>::zeros(freqs.len());
    let mut coherence_sum = curves
        .iter()
        .all(|curve| curve.coherence.is_some())
        .then(|| Array1::<f64>::zeros(freqs.len()));
    for (curve, weight) in curves.iter().zip(&weights) {
        let phase = curve.phase.as_ref().expect("phase checked above");
        for (bin, (&spl, &phase_deg)) in curve.spl.iter().zip(phase.iter()).enumerate() {
            let amplitude = 10.0_f64.powf(spl / 20.0);
            let phase_rad = phase_deg.to_radians();
            real_sum[bin] += weight * amplitude * phase_rad.cos();
            imag_sum[bin] += weight * amplitude * phase_rad.sin();
        }
        if let (Some(sum), Some(coherence)) = (coherence_sum.as_mut(), curve.coherence.as_ref()) {
            *sum = sum.clone() + coherence * *weight;
        }
    }
    let mut spl = Array1::<f64>::zeros(freqs.len());
    let mut phase = Array1::<f64>::zeros(freqs.len());
    for bin in 0..freqs.len() {
        let magnitude = (real_sum[bin] / total_weight).hypot(imag_sum[bin] / total_weight);
        if !magnitude.is_finite() || magnitude <= 0.0 {
            return Err(format!(
                "coherent average has non-finite magnitude at {} Hz (seats cancel)",
                freqs[bin]
            )
            .into());
        }
        spl[bin] = 20.0 * magnitude.log10();
        phase[bin] = (imag_sum[bin]).atan2(real_sum[bin]).to_degrees();
    }
    let coherence = coherence_sum.map(|sum| sum / total_weight);
    let averaged = Curve {
        freq: freqs,
        spl,
        phase: Some(phase),
        coherence,
        resolution: autoeq_core::resolution::MeasurementResolution::combine(
            curves.iter().map(|c| c.retained_resolution()),
        ),
        ..Default::default()
    };
    averaged.validate("coherent average")?;
    Ok(averaged)
}
