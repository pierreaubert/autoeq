
use super::constraint_diagnostic::ConstraintDiagnostic;
use super::helpers::envelope_bound_at;
use super::types::ConstraintKind;
use crate::LossType;
use crate::PeqModel;
use crate::param_utils;
use crate::param_utils::PeqLayout;
/// Whether a loss uses the PEQ parameter layout.
///
/// Driver and multi-sub layouts carry gains/delays/crossovers rather than
/// frequency/Q/gain triplets, so per-filter and composite PEQ envelope rules
pub use crate::loss::is_peq_layout_loss;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// One per-filter gain projection onto its center-frequency envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GainAdjustment {
    /// Index of the adjusted filter.
    pub filter_index: usize,
    /// Decoded filter center in Hz.
    pub center_hz: f64,
    /// Gain before projection in dB.
    pub gain_before_db: f64,
    /// Gain after projection in dB.
    pub gain_after_db: f64,
    /// Envelope bound applied in dB.
    pub bound_db: f64,
    /// True for a boost clamp, false for a cut clamp.
    pub boost: bool,
}

impl GainAdjustment {
    /// Neutral diagnostic for this adjustment.
    pub fn diagnostic(&self, candidate_id: &str) -> ConstraintDiagnostic {
        ConstraintDiagnostic {
            candidate_id: String::from(candidate_id),
            kind: if self.boost {
                ConstraintKind::BoostEnvelope
            } else {
                ConstraintKind::CutEnvelope
            },
            frequency_hz: Some(self.center_hz),
            band_hz: None,
            observed: self.gain_before_db,
            bound: self.bound_db,
        }
    }
}

/// Project per-filter gains onto center-frequency envelopes.
///
/// Positive gains clamp to the boost envelope, negative gains to the cut
/// envelope, each evaluated at the filter's decoded center. Returns the
/// projected vector with one record per clamped filter. With no envelopes
/// (or a non-PEQ layout) the output is bit-identical to the input.
pub fn project_gains_onto_envelopes(
    x: &[f64],
    peq_model: PeqModel,
    loss: LossType,
    boost_knots: Option<&[(f64, f64)]>,
    cut_knots: Option<&[(f64, f64)]>,
) -> (Vec<f64>, Vec<GainAdjustment>) {
    if !is_peq_layout_loss(loss) || (boost_knots.is_none() && cut_knots.is_none()) {
        return (x.to_vec(), Vec::new());
    }
    let ppf = param_utils::params_per_filter(peq_model);
    if ppf == 0 || !x.len().is_multiple_of(ppf) {
        return (x.to_vec(), Vec::new());
    }
    let gain_idx = peq_model.layout().gain_idx;
    let mut projected = x.to_vec();
    let mut adjustments = Vec::new();
    let n = param_utils::num_filters(x, peq_model);
    for i in 0..n {
        let params = param_utils::get_filter_params(x, i, peq_model);
        let center_hz = 10f64.powf(params.freq);
        if !center_hz.is_finite() || center_hz <= 0.0 {
            continue;
        }
        let gain_offset = i * ppf + gain_idx;
        if params.gain > 0.0
            && let Some(knots) = boost_knots
        {
            let bound = envelope_bound_at(knots, center_hz);
            if params.gain > bound {
                projected[gain_offset] = bound;
                adjustments.push(GainAdjustment {
                    filter_index: i,
                    center_hz,
                    gain_before_db: params.gain,
                    gain_after_db: bound,
                    bound_db: bound,
                    boost: true,
                });
            }
        } else if params.gain < 0.0
            && let Some(knots) = cut_knots
        {
            let bound = envelope_bound_at(knots, center_hz);
            if params.gain < bound {
                projected[gain_offset] = bound;
                adjustments.push(GainAdjustment {
                    filter_index: i,
                    center_hz,
                    gain_before_db: params.gain,
                    gain_after_db: bound,
                    bound_db: bound,
                    boost: false,
                });
            }
        }
    }
    (projected, adjustments)
}
