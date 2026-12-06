
use super::super::ObjectiveData;
use super::constrained_candidate::constrain_candidate;
use super::helpers::VALIDATED_SUBDIVISIONS_PER_BIN;
use super::helpers::validate_envelope_knots;
use super::types::FinalizedCandidate;
use std::cmp::Ordering;

/// Caller-supplied constraint envelope configuration.
///
/// Knots follow the `(frequency_hz, bound)` convention; composite checks
/// fall back to the objective's own gain envelopes when unset here, so an
/// absent envelope everywhere keeps legacy results. Borrows its knots: it
/// carries no rival envelope value type.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConstraintSpec<'a> {
    /// Global Q cap applied with the local envelope (`+inf` disables).
    pub global_max_q: f64,
    /// Local Q caps as `(frequency_hz, max_q)` knots.
    pub local_q_knots: Option<&'a [(f64, f64)]>,
    /// Composite boost limit knots (defaults to the objective envelope).
    pub boost_knots: Option<&'a [(f64, f64)]>,
    /// Composite cut limit knots (defaults to the objective envelope).
    pub cut_knots: Option<&'a [(f64, f64)]>,
    /// Dense-grid subdivisions per coarse bin.
    pub subdivisions_per_bin: usize,
}

impl<'a> ConstraintSpec<'a> {
    /// Unconstrained spec: absent envelopes keep legacy results.
    pub fn unconstrained() -> Self {
        Self {
            global_max_q: f64::INFINITY,
            local_q_knots: None,
            boost_knots: None,
            cut_knots: None,
            subdivisions_per_bin: VALIDATED_SUBDIVISIONS_PER_BIN,
        }
    }

    /// Check knot shapes, the Q cap, and the subdivision count.
    ///
    /// # Errors
    ///
    /// Returns a description when any configured envelope is invalid.
    pub fn validate(&self) -> Result<(), String> {
        let capped = matches!(self.global_max_q.partial_cmp(&0.0), Some(Ordering::Greater))
            || self.global_max_q == f64::INFINITY;
        if !capped {
            return Err(String::from(
                "constraint spec needs a positive global_max_q or +inf",
            ));
        }
        if let Some(knots) = self.local_q_knots {
            validate_envelope_knots(knots, "local_q", true)?;
        }
        if let Some(knots) = self.boost_knots {
            validate_envelope_knots(knots, "spec_boost", false)?;
        }
        if let Some(knots) = self.cut_knots {
            validate_envelope_knots(knots, "spec_cut", false)?;
        }
        if self.subdivisions_per_bin == 0 {
            return Err(String::from(
                "constraint spec needs at least one subdivision per bin",
            ));
        }
        Ok(())
    }
}

/// Finalize one optimizer winner through the shared envelope choke-point.
///
/// Gains project onto their envelopes, Q projects onto the global and
/// local caps, and the composite response is checked on the validated
/// grid. Repairs re-verify the scalar fitness at the repaired parameters;
/// composite breaches refuse with the breach evidence instead of emitting
/// a violating candidate under a stale loss.
///
/// # Errors
///
/// Returns the refusal reason when envelopes are incoherent or the
/// repaired response still breaches the composite envelope.
pub fn finalize_candidate(
    candidate_id: &str,
    x: &[f64],
    data: &ObjectiveData,
    spec: &ConstraintSpec<'_>,
) -> Result<FinalizedCandidate, String> {
    let constrained = constrain_candidate(candidate_id, x, data, spec)?;
    if !constrained.feasible {
        let mut breaches: Vec<String> = constrained
            .composite_breaches
            .iter()
            .take(4)
            .map(|breach| {
                format!(
                    "{:.1} Hz: {:.2} dB vs {:.2} dB {}",
                    breach.frequency_hz,
                    breach.observed_db,
                    breach.bound_db,
                    if breach.boost { "boost" } else { "cut" }
                )
            })
            .collect();
        if constrained.composite_breaches.len() > breaches.len() {
            breaches.push(format!(
                "and {} more",
                constrained.composite_breaches.len() - breaches.len()
            ));
        }
        return Err(format!(
            "candidate '{candidate_id}' refused: composite gain envelope breached at {}",
            breaches.join("; ")
        ));
    }
    let loss = super::super::compute::compute_fitness_penalties_ref(&constrained.params, data);
    Ok(FinalizedCandidate {
        candidate_id: String::from(candidate_id),
        params: constrained.params.clone(),
        loss,
        constrained,
    })
}
