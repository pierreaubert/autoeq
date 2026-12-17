//! Realized composite gain-envelope verification at engine emission.

/// Recheck of the realized composite correction response against its gain
/// envelope over the full measured span.
#[derive(Debug, Clone, PartialEq)]
pub struct CompositeEnvelopeReport {
    /// Peak realized gain inside the requested correction band in dB.
    pub band_peak_gain_db: f64,
    /// Peak realized gain over the whole measured span in dB.
    pub full_span_peak_gain_db: f64,
    /// Frequency of the full-span peak in Hz.
    pub full_span_peak_freq_hz: f64,
    /// Measured bins checked.
    pub bins_checked: usize,
    /// Whether the full-span peak stays within `max_gain_db`.
    pub within_envelope: bool,
}

/// Recheck extrema and the realized response after filter extraction/refinement.
pub fn check_realized_composite(
    freqs: &[f64],
    realized_db: &[f64],
    band: [f64; 2],
    max_gain_db: f64,
) -> Result<CompositeEnvelopeReport, String> {
    if freqs.len() != realized_db.len() || freqs.is_empty() {
        return Err(String::from(
            "realized composite needs matching nonempty frequency and gain arrays",
        ));
    }
    if freqs
        .windows(2)
        .any(|pair| !pair[1].is_finite() || pair[1] <= pair[0])
        || !freqs[0].is_finite()
    {
        return Err(String::from(
            "frequency grid must be finite and strictly ascending",
        ));
    }
    if realized_db.iter().any(|value| !value.is_finite()) {
        return Err(String::from("realized gains must be finite"));
    }
    let [lo, hi] = band;
    if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || hi <= lo {
        return Err(String::from("correction band must satisfy 0 < lo < hi"));
    }
    if !max_gain_db.is_finite() {
        return Err(String::from("gain cap must be finite"));
    }
    let mut band_peak = f64::NEG_INFINITY;
    let mut span_peak = f64::NEG_INFINITY;
    let mut span_peak_freq = f64::NAN;
    let mut in_band = 0_usize;
    for (&frequency, &gain) in freqs.iter().zip(realized_db.iter()) {
        if gain > span_peak {
            span_peak = gain;
            span_peak_freq = frequency;
        }
        if frequency >= lo && frequency <= hi {
            in_band += 1;
            if gain > band_peak {
                band_peak = gain;
            }
        }
    }
    if in_band == 0 {
        return Err(String::from(
            "no measured bins fall inside the correction band",
        ));
    }
    Ok(CompositeEnvelopeReport {
        band_peak_gain_db: band_peak,
        full_span_peak_gain_db: span_peak,
        full_span_peak_freq_hz: span_peak_freq,
        bins_checked: freqs.len(),
        within_envelope: span_peak <= max_gain_db,
    })
}

/// Re-verify one emitted optimizer winner against the shared envelope rules.
pub fn verify_emission_candidate(
    candidate_id: &str,
    x: &[f64],
    data: &autoeq_optim::optim::ObjectiveData,
    params: &autoeq_optim::OptimParams,
    evidence: &mut autoeq_optim::optim::OptimizerRunEvidence,
) -> Result<(), String> {
    let owned = autoeq_optim::optim::OwnedConstraintSpec::from_params(params)?;
    let constrained =
        autoeq_optim::optim::constrain_candidate(candidate_id, x, data, &owned.as_spec())?;
    if !constrained.feasible {
        let detail = constrained
            .composite_breaches
            .first()
            .map(|breach| {
                format!(
                    ", first at {:.1} Hz ({:.2} dB vs {:.2} dB)",
                    breach.frequency_hz, breach.observed_db, breach.bound_db
                )
            })
            .unwrap_or_default();
        return Err(format!(
            "candidate '{candidate_id}' refused at emission: {} composite breach(es){detail}",
            constrained.composite_breaches.len(),
        ));
    }
    evidence.constraint_report = Some(constrained);
    Ok(())
}
