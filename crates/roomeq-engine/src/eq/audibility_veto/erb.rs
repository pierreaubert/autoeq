
use super::consts::level_matched_loudness_delta_sones;
use super::helpers::affected_erb_width;
use super::helpers::filter_db_response;
use super::types::VetoEvaluation;
use autoeq_core::auditory_frequency::{erb_rate, try_erb_rate_cell_widths};
use math_audio_iir_fir::Biquad;
use ndarray::Array1;
use roomeq_model::{AssessmentRecord, FilterVetoVerdict, VetoDecision, VetoReason};

/// ERB-rate cell widths for the grid, or `None` when the axis is invalid
/// (width vetoes are then skipped: unknown width never vetoes).
pub(super) fn erb_weights(freqs: &Array1<f64>) -> Option<Array1<f64>> {
    try_erb_rate_cell_widths(freqs)
}

/// ERB-rate positions of the grid bins.
pub(super) fn erb_positions(freqs: &Array1<f64>) -> Vec<f64> {
    freqs.iter().map(|frequency| erb_rate(*frequency)).collect()
}

/// Evaluate the audibility veto over an emitted filter set, in order.
///
/// Pure computation: no filtering, no logging. See [`apply_audibility_veto`]
/// for the enforcing wrapper.
pub fn evaluate_audibility_veto(evaluation: &VetoEvaluation<'_>) -> Vec<FilterVetoVerdict> {
    let config = evaluation.config;
    let responses: Vec<Array1<f64>> = evaluation
        .filters
        .iter()
        .map(|filter| filter_db_response(filter, evaluation.freqs))
        .collect();
    let weights = erb_weights(evaluation.freqs);
    let erb = erb_positions(evaluation.freqs);
    let weights_ref = weights.as_ref();

    evaluation
        .filters
        .iter()
        .enumerate()
        .map(|(index, filter)| {
            let response = &responses[index];
            let peak_delta_db = response
                .iter()
                .fold(0.0_f64, |max, value| max.max(value.abs()));
            let width_threshold_db = (peak_delta_db / 2.0).max(config.jnd_db / 2.0);
            let width = affected_erb_width(response, &erb, width_threshold_db);
            let loudness_delta = level_matched_loudness_delta_sones(
                &responses,
                index,
                &erb,
                weights_ref,
                evaluation.listening_phon,
            );
            let mode_proximity_boost = filter.db_gain > 0.0
                && config.mode_proximity_ban_erbs > 0.0
                && evaluation.mode_proximity_evidence.iter().any(|mode| {
                    mode.frequency_hz.is_finite()
                        && mode.frequency_hz > 0.0
                        && mode.q.is_finite()
                        && mode.q > 0.0
                        && mode.prominence_db.is_finite()
                        && mode.prominence_db >= config.jnd_db
                        && (erb_rate(filter.freq) - erb_rate(mode.frequency_hz)).abs()
                            <= config.mode_proximity_ban_erbs
                });
            let (decision, reason) = if peak_delta_db < config.jnd_db {
                (VetoDecision::Remove, VetoReason::SubJnd)
            } else if width < config.min_audible_erb_width {
                (VetoDecision::Remove, VetoReason::SubErbWidth)
            } else if config.hf_guard_enabled
                && filter.freq > evaluation.hf_guard_start_hz
                && filter.q > config.hf_guard_max_q
            {
                (VetoDecision::Remove, VetoReason::HighQAboveGuard)
            } else if mode_proximity_boost {
                (VetoDecision::Remove, VetoReason::ModeProximityBan)
            } else {
                (VetoDecision::Keep, VetoReason::Audible)
            };
            FilterVetoVerdict {
                index,
                center_hz: filter.freq,
                q: filter.q,
                gain_db: filter.db_gain,
                peak_delta_db,
                affected_erb_width: width,
                loudness_delta_sones: loudness_delta,
                loudness_basis: roomeq_model::LoudnessBasis::LevelMatchedShape,
                decision,
                reason,
                enforced: false,
                acceptance: AssessmentRecord::default(),
            }
        })
        .collect()
}

/// Greedy backward elimination in veto (loudness-delta) units.
///
/// Repeatedly removes the filter whose removal changes total masked
/// loudness least, while that change stays below `threshold_sones` (same
/// greedy shape as [`super::consts::backward_eliminate`], different units).
/// The finalist is always retained (`len() <= 1` stops the walk): this
/// loudness-only pass must not empty the set on its own, because total
/// loudness alone cannot certify inaudibility (a narrow deep feature can
/// be locally audible with negligible total impact). The identity/
/// zero-filter solution is admissible, but only the Stage 1 post-pass
/// adjudication — which adds the cumulative-local-deviation guard — may
/// remove the last filter. Returns the kept filters; loss is recomputed
/// by the caller in raw units.
pub fn backward_eliminate_veto_units(
    filters: Vec<Biquad>,
    freqs: &Array1<f64>,
    listening_phon: f64,
    threshold_sones: f64,
) -> Vec<Biquad> {
    let mut remaining: Vec<Array1<f64>> = filters
        .iter()
        .map(|filter| filter_db_response(filter, freqs))
        .collect();
    let mut kept: Vec<Biquad> = filters;
    let weights = erb_weights(freqs);
    let erb = erb_positions(freqs);

    loop {
        if remaining.len() <= 1 {
            break;
        }
        let mut min_impact = f64::INFINITY;
        let mut min_idx = 0;
        for i in 0..remaining.len() {
            let impact = level_matched_loudness_delta_sones(
                &remaining,
                i,
                &erb,
                weights.as_ref(),
                listening_phon,
            );
            if impact < min_impact {
                min_impact = impact;
                min_idx = i;
            }
        }
        if min_impact < threshold_sones {
            log::info!(
                "  Veto-units elimination: removing filter #{min_idx} \
                 (loudness impact={min_impact:.4} < threshold={threshold_sones:.4} sones)"
            );
            remaining.remove(min_idx);
            kept.remove(min_idx);
        } else {
            break;
        }
    }
    kept
}
