
use super::helpers::finite_option;
use super::types::MeasurementObjective;
use super::types::ObjectiveMetric;
use autoeq_optim::optim::compute_fitness_penalties_ref;

pub(super) fn score_components(
    measurements: &[MeasurementObjective],
    parameters: &[f64],
) -> Vec<Option<f64>> {
    measurements
        .iter()
        .map(|measurement| {
            finite_option(compute_fitness_penalties_ref(parameters, &measurement.data))
        })
        .collect()
}

pub(super) fn pair_metrics(
    measurements: &[MeasurementObjective],
    baseline: Vec<Option<f64>>,
    final_scores: Vec<Option<f64>>,
) -> Vec<ObjectiveMetric> {
    measurements
        .iter()
        .zip(baseline)
        .zip(final_scores)
        .map(
            |((measurement, baseline_loss), final_loss)| ObjectiveMetric {
                measurement_id: measurement.id.clone(),
                baseline_loss,
                final_loss,
            },
        )
        .collect()
}
