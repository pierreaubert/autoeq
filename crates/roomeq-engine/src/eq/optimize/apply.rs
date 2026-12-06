
use super::helpers::TOTAL_BOOST_BUDGET_DB;
use super::helpers::captured_loss_noise_floor;
use super::helpers::power_average_loss_noise_floor;
use super::recompiled::recompiled_loss;
use super::recompiled::recompiled_objective_loss;
use super::types::scale_filters_to_boost_budget;
use crate::Curve;
use math_audio_iir_fir::Biquad;
use roomeq_model::{MultiMeasurementConfig, MultiMeasurementStrategy, OptimizerConfig};

/// Retired audibility-veto post-pass (Wave 4 / B11).
///
/// Retains the call signature so existing schemas and downstream callers keep
/// compiling while filter pruning relies on exact objective/finalization checks
/// instead of the retired experimental loudness proxy.
pub(super) fn apply_veto_postpass(
    filters: Vec<Biquad>,
    loss: f64,
    _prep: &super::super::types::PreparedSingleChannelEq,
    _config: &OptimizerConfig,
    _measurements: &[Curve],
) -> (
    Vec<Biquad>,
    f64,
    Vec<roomeq_model::FilterVetoVerdict>,
    Option<roomeq_model::VetoAdjudicationReport>,
) {
    (filters, loss, Vec::new(), None)
}

/// Retired audibility-veto post-pass for multi-measurement objectives.
pub(super) fn apply_veto_postpass_for_objective(
    filters: Vec<Biquad>,
    loss: f64,
    _objective_data: &autoeq_optim::optim::ObjectiveData,
    _config: &OptimizerConfig,
    _measurements: &[Curve],
) -> (
    Vec<Biquad>,
    f64,
    Vec<roomeq_model::FilterVetoVerdict>,
    Option<roomeq_model::VetoAdjudicationReport>,
) {
    (filters, loss, Vec::new(), None)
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
