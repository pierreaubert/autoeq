use super::super::helpers::interpolate_boost_envelope;
use crate::PeqModel;
use crate::iir::BiquadFilterType;
use crate::param_utils;

/// Subdivisions per coarse optimization bin for the validated composite grid.
///
/// Eight sub-intervals resolve peaks far narrower than a coarse bin (a Q=12
/// filter is about 0.12 octaves wide at -3 dB) while keeping the post-hoc
/// check cheap. This grid is evaluation-only; it never steers the optimizer.
pub const VALIDATED_SUBDIVISIONS_PER_BIN: usize = 8;

/// Tolerance for the composite comparison in dB.
///
/// Covers floating-point realization noise around an exactly-at-bound
/// response. Genuine breaches in the fixtures exceed their bound by whole
/// decibels, so this tolerance cannot mask a real violation.
pub const COMPOSITE_COMPARISON_EPS_DB: f64 = 1e-9;

/// Validate envelope knots against the K3 shape rules.
///
/// Knots must be non-empty with finite positive strictly increasing Hz
/// frequencies and finite bounds. Q envelopes additionally require positive
/// bounds; gain envelopes allow any finite bound (cuts are negative).
///
/// # Errors
///
/// Returns a description when the knots are empty, non-finite, non-positive
/// in frequency, unordered, or (for Q) non-positive in bound.
pub fn validate_envelope_knots(
    knots: &[(f64, f64)],
    name: &str,
    bounds_must_be_positive: bool,
) -> Result<(), String> {
    if knots.is_empty() {
        return Err(format!("{name}: envelope needs at least one knot"));
    }
    let mut previous_hz = 0.0;
    for (index, &(freq_hz, bound)) in knots.iter().enumerate() {
        if !freq_hz.is_finite() || freq_hz <= 0.0 {
            return Err(format!(
                "{name}: knot {index} has a non-positive or non-finite frequency ({freq_hz})"
            ));
        }
        if freq_hz <= previous_hz {
            return Err(format!(
                "{name}: knot frequencies must be strictly increasing ({freq_hz} after {previous_hz})"
            ));
        }
        previous_hz = freq_hz;
        if !bound.is_finite() {
            return Err(format!("{name}: knot {index} has a non-finite bound"));
        }
        if bounds_must_be_positive && bound <= 0.0 {
            return Err(format!(
                "{name}: knot {index} has a non-positive Q cap ({bound})"
            ));
        }
    }
    Ok(())
}

/// Bound at a frequency in Hz.
///
/// Linear interpolation in log frequency with endpoint hold, shared with the
/// legacy per-filter gain clamps. An empty knot list means unbounded
/// (`+inf`), preserving the legacy convention.
pub fn envelope_bound_at(knots: &[(f64, f64)], freq_hz: f64) -> f64 {
    interpolate_boost_envelope(knots, freq_hz)
}

/// Decode the filter type without panicking on out-of-range free parameters.
///
/// `decode_filter_type` asserts its input range; an optimized free-filter
/// type value outside `[0, 12)` is already invalid input, so it is treated
/// conservatively as a peak (Q enforcement applies) instead of aborting.
pub(super) fn peak_or_decoded(
    i: usize,
    n: usize,
    peq_model: PeqModel,
    type_param: Option<f64>,
) -> BiquadFilterType {
    if let Some(t) = type_param
        && (!t.is_finite() || !(0.0..12.0).contains(&t))
    {
        return BiquadFilterType::Peak;
    }
    param_utils::determine_filter_type(i, n, peq_model, type_param)
}

/// Build the validated composite grid for one correction band.
///
/// Each coarse interval inside `[min_freq, max_freq]` gains
/// `subdivisions_per_bin - 1` geometric interior points, so response extrema
/// between coarse optimization bins are evaluated rather than assumed away.
/// Output is strictly increasing.
///
/// # Errors
///
/// Returns a description when the band or subdivision count is invalid, the
/// coarse grid has fewer than two in-band points, or it is not ascending.
pub fn validated_composite_grid(
    coarse_freqs: &[f64],
    min_freq: f64,
    max_freq: f64,
    subdivisions_per_bin: usize,
) -> Result<Vec<f64>, String> {
    if subdivisions_per_bin == 0 {
        return Err(String::from(
            "composite grid needs at least one subdivision per bin",
        ));
    }
    if !(min_freq.is_finite() && max_freq.is_finite() && min_freq > 0.0 && min_freq < max_freq) {
        return Err(format!(
            "composite grid needs a finite positive band (got {min_freq}..{max_freq})"
        ));
    }
    let in_band: Vec<f64> = coarse_freqs
        .iter()
        .copied()
        .filter(|f| f.is_finite() && *f >= min_freq && *f <= max_freq)
        .collect();
    if in_band.len() < 2 {
        return Err(String::from(
            "composite grid needs at least two in-band coarse points",
        ));
    }
    for pair in in_band.windows(2) {
        if pair[1] <= pair[0] {
            return Err(String::from(
                "composite grid needs a strictly ascending coarse grid",
            ));
        }
    }
    let mut dense = Vec::with_capacity(in_band.len() * subdivisions_per_bin);
    for pair in in_band.windows(2) {
        let (low, high) = (pair[0], pair[1]);
        dense.push(low);
        let ratio = high / low;
        for k in 1..subdivisions_per_bin {
            dense.push(low * ratio.powf(k as f64 / subdivisions_per_bin as f64));
        }
    }
    // The length guard above proves the in-band grid is non-empty.
    match in_band.last() {
        Some(&last) => dense.push(last),
        None => {
            return Err(String::from(
                "composite grid needs at least two in-band coarse points",
            ));
        }
    }
    Ok(dense)
}

/// Encode a [`FrequencyQPolicy`](super::params::FrequencyQPolicy) as
/// center-evaluation knots for [`enforce_local_q_at_centers`].
///
/// Bound-time conservatism caps whole frequency intervals; center
/// evaluation caps each filter at its own center. The faithful center
/// rule steps at the lower hinge: centers below it cap low, centers at or
/// above it cap high, because centers at or above the lower hinge can
/// reach the guarded band. Single-sided policies step against the finite
/// global cap. The step is a one-ulp transition: knot validation needs
/// strictly increasing frequencies, and a one-ulp sliver interpolates
/// instead of stepping only for centers inside it.
///
/// Returns `None` when the policy declares nothing (global cap only).
///
/// # Errors
///
/// Returns a description when a declared hinge or cap is incoherent, or
/// when a single-sided policy meets an infinite global cap it cannot step
/// against: dropping a declared cap silently would be worse than refusing.
pub fn policy_local_q_knots(
    policy: &super::super::params::FrequencyQPolicy,
    global_max_q: f64,
) -> Result<Option<Vec<(f64, f64)>>, String> {
    let hinge = |freq: Option<f64>,
                 cap: Option<f64>,
                 name: &str|
     -> Result<Option<(f64, f64)>, String> {
        match (freq, cap) {
            (None, None) => Ok(None),
            (Some(frequency), Some(limit)) => {
                if !frequency.is_finite() || frequency <= 0.0 || !limit.is_finite() || limit <= 0.0
                {
                    return Err(format!(
                        "local-Q policy {name} needs a finite positive hinge and cap"
                    ));
                }
                Ok(Some((frequency, limit)))
            }
            _ => Err(format!(
                "local-Q policy {name} needs both hinge and cap, or neither"
            )),
        }
    };
    let low = hinge(policy.schroeder_hz, policy.low_max_q, "low")?;
    let high = hinge(policy.high_start_hz, policy.high_max_q, "high")?;
    let step = |hinge_hz: f64, below: f64, above: f64| -> Result<Vec<(f64, f64)>, String> {
        let knots = vec![(hinge_hz, below), (hinge_hz.next_up(), above)];
        validate_envelope_knots(&knots, "local_q", true)?;
        Ok(knots)
    };
    match (low, high) {
        (None, None) => Ok(None),
        (Some((schroeder_hz, low_max_q)), Some((high_start_hz, high_max_q))) => {
            step(schroeder_hz.min(high_start_hz), low_max_q, high_max_q).map(Some)
        }
        (Some((schroeder_hz, low_max_q)), None) => {
            if !global_max_q.is_finite() || global_max_q <= 0.0 {
                return Err(String::from(
                    "local-Q policy declares only a low cap under an unbounded global cap: no faithful knots exist",
                ));
            }
            step(schroeder_hz, low_max_q, global_max_q).map(Some)
        }
        (None, Some((high_start_hz, high_max_q))) => {
            if !global_max_q.is_finite() || global_max_q <= 0.0 {
                return Err(String::from(
                    "local-Q policy declares only a high cap under an unbounded global cap: no faithful knots exist",
                ));
            }
            step(high_start_hz, global_max_q, high_max_q).map(Some)
        }
    }
}
