
use super::super::ObjectiveData;
use super::super::types::ParetoFilter;
use super::composite_breach::CompositeBreach;
use super::constrained_candidate::constrain_candidate;
use super::constraint_spec::ConstraintSpec;
use super::helpers::COMPOSITE_COMPARISON_EPS_DB;
use super::helpers::envelope_bound_at;
use super::helpers::validate_envelope_knots;
use super::helpers::validated_composite_grid;
use super::types::ParetoFeasibility;
use crate::LossType;
use crate::PeqModel;
/// Whether a loss uses the PEQ parameter layout.
///
/// Driver and multi-sub layouts carry gains/delays/crossovers rather than
/// frequency/Q/gain triplets, so per-filter and composite PEQ envelope rules
pub use crate::loss::is_peq_layout_loss;

/// Check the composite correction response against gain envelopes.
///
/// Renders the full realized response on the validated dense grid and
/// records every point outside the envelopes, including extrema between
/// coarse optimization bins that per-filter clamps cannot see (stacked
/// filters sum past any per-filter bound). Non-finite responses breach on
/// the configured side rather than passing silently. With no envelopes (or
/// a non-PEQ layout) the result is empty.
///
/// # Errors
///
/// Returns a description when the knots or grid are invalid.
#[allow(clippy::too_many_arguments)]
pub fn check_composite_gain_envelope(
    x: &[f64],
    coarse_freqs: &[f64],
    srate: f64,
    peq_model: PeqModel,
    loss: LossType,
    min_freq: f64,
    max_freq: f64,
    boost_knots: Option<&[(f64, f64)]>,
    cut_knots: Option<&[(f64, f64)]>,
    subdivisions_per_bin: usize,
) -> Result<Vec<CompositeBreach>, String> {
    if !is_peq_layout_loss(loss) || (boost_knots.is_none() && cut_knots.is_none()) {
        return Ok(Vec::new());
    }
    if let Some(knots) = boost_knots {
        validate_envelope_knots(knots, "composite_boost", false)?;
    }
    if let Some(knots) = cut_knots {
        validate_envelope_knots(knots, "composite_cut", false)?;
    }
    let grid = validated_composite_grid(coarse_freqs, min_freq, max_freq, subdivisions_per_bin)?;
    if !srate.is_finite() || srate <= 0.0 {
        return Err(String::from(
            "composite check needs a finite positive sample rate",
        ));
    }
    let response = crate::x2peq::x2spl(
        &ndarray::Array1::from_vec(grid.clone()),
        x,
        srate,
        peq_model,
    );
    let mut breaches = Vec::new();
    for (freq_hz, observed) in grid.iter().zip(response.iter()) {
        if observed.is_finite() {
            if let Some(knots) = boost_knots {
                let bound = envelope_bound_at(knots, *freq_hz);
                if *observed > bound + COMPOSITE_COMPARISON_EPS_DB {
                    breaches.push(CompositeBreach {
                        frequency_hz: *freq_hz,
                        observed_db: *observed,
                        bound_db: bound,
                        boost: true,
                    });
                    continue;
                }
            }
            if let Some(knots) = cut_knots {
                let bound = envelope_bound_at(knots, *freq_hz);
                if *observed < bound - COMPOSITE_COMPARISON_EPS_DB {
                    breaches.push(CompositeBreach {
                        frequency_hz: *freq_hz,
                        observed_db: *observed,
                        bound_db: bound,
                        boost: false,
                    });
                }
            }
        } else if *observed == f64::INFINITY || observed.is_nan() {
            if let Some(knots) = boost_knots.or(cut_knots) {
                breaches.push(CompositeBreach {
                    frequency_hz: *freq_hz,
                    observed_db: *observed,
                    bound_db: envelope_bound_at(knots, *freq_hz),
                    boost: true,
                });
            }
        } else if let Some(knots) = cut_knots.or(boost_knots) {
            breaches.push(CompositeBreach {
                frequency_hz: *freq_hz,
                observed_db: *observed,
                bound_db: envelope_bound_at(knots, *freq_hz),
                boost: false,
            });
        }
    }
    Ok(breaches)
}

/// Check every Pareto front member with the shared choke-point.
///
/// Members keep their losses and ranking; this only attaches feasibility so
/// selection can prefer feasible members without hiding the front.
///
/// # Errors
///
/// Returns a description when the spec or any member vector is invalid.
pub fn check_pareto_feasibility(
    front: &[ParetoFilter],
    data: &ObjectiveData,
    spec: &ConstraintSpec<'_>,
) -> Result<Vec<ParetoFeasibility>, String> {
    front
        .iter()
        .enumerate()
        .map(|(index, member)| {
            let candidate =
                constrain_candidate(&format!("pareto-{index}"), &member.params, data, spec)?;
            Ok(ParetoFeasibility {
                candidate_id: candidate.candidate_id.clone(),
                num_filters: member.num_filters,
                feasible: candidate.feasible,
                diagnostics: candidate.diagnostics(),
            })
        })
        .collect()
}
