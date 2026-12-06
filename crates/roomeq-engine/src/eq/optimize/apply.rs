
use super::helpers::TOTAL_BOOST_BUDGET_DB;
use super::helpers::captured_loss_noise_floor;
use super::helpers::power_average_loss_noise_floor;
use super::recompiled::recompiled_loss;
use super::recompiled::recompiled_objective_loss;
use super::types::scale_filters_to_boost_budget;
use crate::Curve;
use math_audio_iir_fir::Biquad;
use roomeq_model::{MultiMeasurementConfig, MultiMeasurementStrategy, OptimizerConfig};

/// Per-filter audibility veto post-pass shared by the adaptive and
/// single-pass paths (Stage 1 adjudication over the Phase A nominations).
///
/// The legacy single-pass path never ran backward elimination, so the veto
/// is its only pruning — and the place where optimizer-emitted micro
/// filters would otherwise ship unexamined. Nominations are adjudicated
/// one removal at a time against the frozen full chain: a removal is
/// accepted only below the per-step quantum, within the cumulative cap
/// (declared pruning budget, else one quantum), and moving no single bin
/// past the JND floor. Returns the kept filters, the (possibly
/// recompiled) loss, verdicts with acceptance records, and the
/// adjudication summary (F0 reference identity plus rollback data).
/// With no veto config, or a disabled one, the input passes through
/// untouched with no verdicts and no summary.
///
/// NOTE: there is no reoptimization after removal on any path. If one is
/// ever added, it must thread `f0_reference_id` through and compare the
/// reoptimized chain against F0 — never against the post-removal chain.
pub(super) fn apply_veto_postpass(
    filters: Vec<Biquad>,
    loss: f64,
    prep: &super::super::types::PreparedSingleChannelEq,
    config: &OptimizerConfig,
    measurements: &[Curve],
) -> (
    Vec<Biquad>,
    f64,
    Vec<roomeq_model::FilterVetoVerdict>,
    Option<super::super::audibility_veto::VetoAdjudicationSummary>,
) {
    let Some(veto) = config.filter_audibility.filter(|veto| veto.enabled) else {
        return (filters, loss, Vec::new(), None);
    };
    let phon = veto.resolved_listening_phon(
        config
            .epa_config
            .as_ref()
            .map(|epa| epa.listening_level_phon),
    );
    let hf_start = veto.resolved_hf_guard_start_hz(
        config
            .high_frequency_correction
            .as_ref()
            .map(|hf| hf.start_hz),
    );
    let mut verdicts = {
        let evaluation = super::super::audibility_veto::VetoEvaluation {
            filters: &filters,
            freqs: &prep.objective_data.freqs,
            listening_phon: phon,
            config: veto,
            hf_guard_start_hz: hf_start,
            mode_proximity_evidence: &prep.objective_data.mode_proximity_evidence,
        };
        super::super::audibility_veto::evaluate_audibility_veto(&evaluation)
    };
    if !veto.report_only && !veto.enforcement_authorized() {
        log::warn!(
            "audibility veto enforcement requested (report_only=false) without \
             allow_enforcement_with_experimental_proxy; staying advisory because \
             the loudness proxy is experimental and unvalidated"
        );
    }
    let adjudication_config = super::super::audibility_veto::AdjudicationConfig {
        listening_phon: phon,
        per_step_quantum_sones: veto.elimination_loudness_delta_sones,
        cumulative_cap_sones: config
            .pruning_budget
            .as_ref()
            .and_then(|budget| budget.max_cumulative_delta),
        local_deviation_cap_db: veto.jnd_db,
        enforce: veto.enforcement_authorized(),
        model_version: env!("CARGO_PKG_VERSION").to_string(),
    };
    let adjudication = super::super::audibility_veto::workflow::adjudicate(
        filters,
        &mut verdicts,
        &prep.objective_data.freqs,
        &adjudication_config,
        config.pruning_budget.as_ref(),
        measurements,
    );
    let loss = if adjudication.kept.len() != verdicts.len() {
        recompiled_loss(&adjudication.kept, prep)
    } else {
        loss
    };
    let summary = adjudication.summarize();
    (adjudication.kept, loss, verdicts, Some(summary))
}

/// Apply the same audibility nomination and frozen-chain adjudication to a
/// multi-measurement objective.  Joint and spatial optimizers historically
/// bypassed this post-pass, which made their result semantics differ from
/// single-channel EQ.  Keep the objective data as the sole source for the
/// frequency grid and recompute the scalar loss after an enforced removal.
pub(super) fn apply_veto_postpass_for_objective(
    filters: Vec<Biquad>,
    loss: f64,
    objective_data: &autoeq_optim::optim::ObjectiveData,
    config: &OptimizerConfig,
    measurements: &[Curve],
) -> (
    Vec<Biquad>,
    f64,
    Vec<roomeq_model::FilterVetoVerdict>,
    Option<super::super::audibility_veto::VetoAdjudicationSummary>,
) {
    let Some(veto) = config.filter_audibility.filter(|veto| veto.enabled) else {
        return (filters, loss, Vec::new(), None);
    };
    let phon = veto.resolved_listening_phon(
        config
            .epa_config
            .as_ref()
            .map(|epa| epa.listening_level_phon),
    );
    let hf_start = veto.resolved_hf_guard_start_hz(
        config
            .high_frequency_correction
            .as_ref()
            .map(|hf| hf.start_hz),
    );
    let mut verdicts = {
        let evaluation = super::super::audibility_veto::VetoEvaluation {
            filters: &filters,
            freqs: &objective_data.freqs,
            listening_phon: phon,
            config: veto,
            hf_guard_start_hz: hf_start,
            mode_proximity_evidence: &objective_data.mode_proximity_evidence,
        };
        super::super::audibility_veto::evaluate_audibility_veto(&evaluation)
    };
    if !veto.report_only && !veto.enforcement_authorized() {
        log::warn!(
            "audibility veto enforcement requested without experimental-proxy authorization; staying advisory"
        );
    }
    let adjudication = super::super::audibility_veto::workflow::adjudicate(
        filters,
        &mut verdicts,
        &objective_data.freqs,
        &super::super::audibility_veto::AdjudicationConfig {
            listening_phon: phon,
            per_step_quantum_sones: veto.elimination_loudness_delta_sones,
            cumulative_cap_sones: config
                .pruning_budget
                .as_ref()
                .and_then(|budget| budget.max_cumulative_delta),
            local_deviation_cap_db: veto.jnd_db,
            enforce: veto.enforcement_authorized(),
            model_version: env!("CARGO_PKG_VERSION").to_string(),
        },
        config.pruning_budget.as_ref(),
        measurements,
    );
    let summary = adjudication.summarize();
    let loss = if adjudication.kept.len() != verdicts.len() {
        recompiled_objective_loss(&adjudication.kept, objective_data)
    } else {
        loss
    };
    (adjudication.kept, loss, verdicts, Some(summary))
}

/// Enforce the total-boost budget after the veto post-pass (single-channel
/// paths), recompiling the loss so it stays honest after scaling.
pub(super) fn apply_total_boost_postpass(
    filters: Vec<Biquad>,
    loss: f64,
    prep: &super::super::types::PreparedSingleChannelEq,
) -> (Vec<Biquad>, f64) {
    let mut filters = filters;
    if let Some(scaling) = scale_filters_to_boost_budget(&mut filters, TOTAL_BOOST_BUDGET_DB) {
        log::info!(
            "  Total boost budget: scaled {} positive PEQ gains by {:.3} ({:.2} dB -> {:.2} dB)",
            scaling.filters_scaled,
            scaling.alpha,
            scaling.original_sum_db,
            scaling.scaled_sum_db
        );
        let loss = recompiled_loss(&filters, prep);
        (filters, loss)
    } else {
        (filters, loss)
    }
}

/// Enforce the total-boost budget after the veto post-pass for objectives
/// without a single-channel preparation (multi-measurement paths).
pub(super) fn apply_total_boost_postpass_for_objective(
    filters: Vec<Biquad>,
    loss: f64,
    objective_data: &autoeq_optim::optim::ObjectiveData,
) -> (Vec<Biquad>, f64) {
    let mut filters = filters;
    if let Some(scaling) = scale_filters_to_boost_budget(&mut filters, TOTAL_BOOST_BUDGET_DB) {
        log::info!(
            "  Total boost budget: scaled {} positive PEQ gains by {:.3} ({:.2} dB -> {:.2} dB)",
            scaling.filters_scaled,
            scaling.alpha,
            scaling.original_sum_db,
            scaling.scaled_sum_db
        );
        let loss = recompiled_objective_loss(&filters, objective_data);
        (filters, loss)
    } else {
        (filters, loss)
    }
}

pub(super) fn apply_noise_aware_filter_threshold(
    config: &mut OptimizerConfig,
    curves: &[Curve],
    multi: Option<&MultiMeasurementConfig>,
) {
    // Zero explicitly selects a fixed-count search; noise evidence must not
    // silently switch that request to adaptive optimization.
    if config.min_filter_improvement <= 0.0 || config.num_filters <= 1 {
        return;
    }
    if multi.is_some_and(|multi| {
        multi.rir_prototype.is_none()
            && matches!(
                multi.strategy,
                MultiMeasurementStrategy::VariancePenalized
                    | MultiMeasurementStrategy::SpatialRobustness
            )
    }) {
        log::info!(
            "Adaptive variance noise floor is assessed on each candidate comparison when captured companions support the loss; requested threshold {:.6} remains the lower bound",
            config.min_filter_improvement
        );
        return;
    }
    // Spatial variation is not captured noise. Fixed prototype and bootstrap
    // power averages use the explicit per-frequency capture envelope below.
    let supported_aggregation = multi.is_none_or(|multi| {
        multi.rir_prototype.is_none()
            && matches!(
                multi.strategy,
                MultiMeasurementStrategy::Average
                    | MultiMeasurementStrategy::WeightedSum
                    | MultiMeasurementStrategy::Minimax
            )
    });
    let power_average = multi.is_some_and(|multi| {
        multi.rir_prototype.is_some()
            || multi.strategy == MultiMeasurementStrategy::MinimaxUncertainty
    });
    let floor = if power_average {
        power_average_loss_noise_floor(curves, config)
    } else {
        supported_aggregation
            .then(|| {
                curves
                    .iter()
                    .map(|curve| captured_loss_noise_floor(curve, config))
                    .collect::<Option<Vec<_>>>()
            })
            .flatten()
            .filter(|floors| !floors.is_empty())
            .map(|floors| floors.into_iter().fold(0.0_f64, f64::max))
    };
    if let Some(floor) = floor {
        let requested = config.min_filter_improvement;
        config.min_filter_improvement = requested.max(floor);
        log::info!(
            "Adaptive noise floor: one-RMS loss perturbation comparison={floor:.6}, requested={requested:.6}, effective={:.6}; not a confidence interval",
            config.min_filter_improvement
        );
    } else {
        log::info!(
            "Adaptive noise floor unavailable: captured noise companions or loss uncertainty propagation missing; retaining requested threshold {:.6}",
            config.min_filter_improvement
        );
    }
}
