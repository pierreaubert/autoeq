
use super::helpers::envelope_bound_at;
use super::helpers::peak_or_decoded;
use super::helpers::validate_envelope_knots;
use crate::LossType;
use crate::PeqModel;
use crate::iir::BiquadFilterType;
use crate::param_utils;
use crate::param_utils::PeqLayout;
/// Whether a loss uses the PEQ parameter layout.
///
/// Driver and multi-sub layouts carry gains/delays/crossovers rather than
/// frequency/Q/gain triplets, so per-filter and composite PEQ envelope rules
pub use crate::loss::is_peq_layout_loss;
pub use autoeq_core::optim_types::QAdjustment;
use std::cmp::Ordering;

/// Enforce the stricter global/local Q bound at decoded filter centers.
///
/// Each peak filter's Q projects down to `min(global_max_q, local cap at its
/// center)`. Non-peak filters keep their values: shelf Q is unused by the
/// DSP core and HP/LP Q is governed by its own bounds, mirroring the
/// per-filter precedent in `viol_min_gain_from_xs`. Bass filters keep high Q
/// when actually placed in bass; only the center position matters, never the
/// width of the optimizer interval.
///
/// # Errors
///
/// Returns a description when the knots are invalid, `global_max_q` is not
/// finite-or-infinite positive, or the vector is not a whole number of
/// filters.
pub fn enforce_local_q_at_centers(
    x: &[f64],
    peq_model: PeqModel,
    loss: LossType,
    global_max_q: f64,
    local_q_knots: Option<&[(f64, f64)]>,
) -> Result<(Vec<f64>, Vec<QAdjustment>), String> {
    // NaN compares false against everything, so an explicit positive-or-infinite
    // check (rather than a negated comparison) keeps the intent readable.
    let capped = matches!(global_max_q.partial_cmp(&0.0), Some(Ordering::Greater))
        || global_max_q == f64::INFINITY;
    if !capped {
        return Err(format!(
            "global_max_q must be positive (got {global_max_q}); pass +inf for no global cap"
        ));
    }
    if let Some(knots) = local_q_knots {
        validate_envelope_knots(knots, "local_q", true)?;
    }
    if !is_peq_layout_loss(loss) {
        return Ok((x.to_vec(), Vec::new()));
    }
    if global_max_q.is_infinite() && local_q_knots.is_none() {
        return Ok((x.to_vec(), Vec::new()));
    }
    let ppf = param_utils::params_per_filter(peq_model);
    if ppf == 0 || !x.len().is_multiple_of(ppf) {
        return Err(format!(
            "parameter vector length {} is not a whole number of filters",
            x.len()
        ));
    }
    let q_idx = peq_model.layout().q_idx;
    let n = param_utils::num_filters(x, peq_model);
    let mut projected = x.to_vec();
    let mut adjustments = Vec::new();
    for i in 0..n {
        let params = param_utils::get_filter_params(x, i, peq_model);
        if peak_or_decoded(i, n, peq_model, params.filter_type) != BiquadFilterType::Peak {
            continue;
        }
        let center_hz = 10f64.powf(params.freq);
        if !center_hz.is_finite() || center_hz <= 0.0 {
            continue;
        }
        let local_cap =
            local_q_knots.map_or(f64::INFINITY, |knots| envelope_bound_at(knots, center_hz));
        let effective = global_max_q.min(local_cap);
        if params.q > effective {
            projected[i * ppf + q_idx] = effective;
            adjustments.push(QAdjustment {
                filter_index: i,
                center_hz,
                q_before: params.q,
                q_after: effective,
                global_cap: global_max_q,
                local_cap,
            });
        }
    }
    Ok((projected, adjustments))
}

/// Enforce a frozen K3 local-Q envelope at decoded filter centers.
///
/// Thin adapter over [`enforce_local_q_at_centers`] evaluating the canonical
/// G1 K3 envelope instead of raw knot slices. The effective bound is the
/// stricter of `global_max_q` and the envelope value at each peak filter
/// center; non-peak filters keep their values. Unlike
/// `autoeq_core::constraint_envelope::effective_max_q`, an infinite global
/// cap is allowed and means envelope-only enforcement.
///
/// # Errors
///
/// Returns a description for a NaN or non-positive global cap, a malformed
/// parameter vector, or an invalid envelope or query frequency.
pub fn enforce_local_q_envelope_at_centers(
    x: &[f64],
    peq_model: PeqModel,
    loss: LossType,
    global_max_q: f64,
    envelope: Option<&crate::core::constraint_envelope::LocalQEnvelope>,
) -> Result<(Vec<f64>, Vec<QAdjustment>), String> {
    let capped = matches!(global_max_q.partial_cmp(&0.0), Some(Ordering::Greater))
        || global_max_q == f64::INFINITY;
    if !capped {
        return Err(format!(
            "global_max_q must be positive (got {global_max_q}); pass +inf for no global cap"
        ));
    }
    if let Some(envelope) = envelope {
        envelope
            .validate("local-Q envelope")
            .map_err(|error| error.to_string())?;
    }
    if !is_peq_layout_loss(loss) {
        return Ok((x.to_vec(), Vec::new()));
    }
    if global_max_q.is_infinite() && envelope.is_none() {
        return Ok((x.to_vec(), Vec::new()));
    }
    let ppf = param_utils::params_per_filter(peq_model);
    if ppf == 0 || !x.len().is_multiple_of(ppf) {
        return Err(format!(
            "parameter vector length {} is not a whole number of filters",
            x.len()
        ));
    }
    let q_idx = peq_model.layout().q_idx;
    let n = param_utils::num_filters(x, peq_model);
    let mut projected = x.to_vec();
    let mut adjustments = Vec::new();
    for i in 0..n {
        let params = param_utils::get_filter_params(x, i, peq_model);
        if peak_or_decoded(i, n, peq_model, params.filter_type) != BiquadFilterType::Peak {
            continue;
        }
        let center_hz = 10f64.powf(params.freq);
        if !center_hz.is_finite() || center_hz <= 0.0 {
            continue;
        }
        let local_cap = match envelope {
            Some(envelope) => envelope
                .max_q_at_freq(center_hz)
                .map_err(|error| error.to_string())?,
            None => f64::INFINITY,
        };
        let effective = global_max_q.min(local_cap);
        if params.q > effective {
            projected[i * ppf + q_idx] = effective;
            adjustments.push(QAdjustment {
                filter_index: i,
                center_hz,
                q_before: params.q,
                q_after: effective,
                global_cap: global_max_q,
                local_cap,
            });
        }
    }
    Ok((projected, adjustments))
}
