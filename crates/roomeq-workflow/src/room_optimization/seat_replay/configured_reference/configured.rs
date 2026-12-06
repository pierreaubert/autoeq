
use super::super::helpers::invalid;
use super::super::*;
use super::helpers::METHOD;
use super::types::ConfiguredSelectionMetrics;

/// Build fixed configured routes, including per-physical-sub crossover references.
pub(in super::super) fn configured_bass_graph(
    config: &RoomConfig,
    physical_per_sub: bool,
) -> Result<roomeq_model::BassManagementRoutingGraph> {
    let mut configured = config.clone();
    if let Some(crossovers) = configured.crossovers.as_mut() {
        for crossover in crossovers.values_mut() {
            if crossover.frequency.is_none() {
                crossover.frequency = crossover
                    .frequency_range
                    .map(|(low, high)| (low * high).sqrt());
            }
            crossover.crossover_type =
                roomeq_engine::topology::bass_management_crossover_type_candidates(
                    &crossover.crossover_type,
                )
                .first()
                .cloned()
                .ok_or_else(|| invalid("configured crossover family unavailable"))?;
        }
    }
    let mut graph = roomeq_engine::home_cinema::bass_management_routing_graph(&configured, None)
        .ok_or_else(|| invalid("configured routing graph unavailable"))?;
    // Per-sub LP references must use each declared crossover, rather than
    // the optimized asymmetric values or the first shared LP for all subs.
    if let Some(subs) = configured
        .system
        .as_ref()
        .and_then(|system| system.subwoofers.as_ref())
        && let Some(roomeq_model::SubwooferCrossoverRef::PerSub(keys)) = &subs.crossover
    {
        for route in &mut graph.routes {
            if route.route_kind != "redirected_bass_lowpass_to_sub" {
                continue;
            }
            if let Some(index) = subs
                .outputs
                .iter()
                .position(|output| output.id == route.destination)
                && let Some(crossover) = keys
                    .get(index)
                    .and_then(|key| configured.crossovers.as_ref()?.get(key))
            {
                route.low_pass_hz = if physical_per_sub {
                    None
                } else {
                    crossover.frequency
                };
                route.crossover_type = crossover.crossover_type.clone();
            }
        }
    }
    Ok(graph)
}

pub(in super::super::super) fn configured_selection_metrics(
    report: &roomeq_model::CorrectionAcceptanceReport,
) -> Result<ConfiguredSelectionMetrics> {
    let quality = report
        .acoustic_quality
        .as_ref()
        .ok_or_else(|| invalid("configured selection quality unavailable"))?;
    let mut training_improvement = 0.0;
    let mut post_sum = 0.0;
    let mut count = 0;
    let mut expected_hash: Option<&str> = None;
    for (training, partition) in std::iter::once((true, &quality.training))
        .chain(quality.held_out.iter().map(|partition| (false, partition)))
    {
        let comparison = partition
            .configured_baseline
            .as_ref()
            .ok_or_else(|| invalid("configured selection reference unavailable"))?;
        let hash = comparison
            .playback_graph_sha256
            .as_deref()
            .ok_or_else(|| invalid("configured selection graph identity unavailable"))?;
        if comparison.method != METHOD
            || !comparison.unavailable.is_empty()
            || comparison.residuals.len() != partition.curve_count
            || partition.curve_count == 0
            || expected_hash.is_some_and(|expected| expected != hash)
        {
            return Err(invalid(format!(
                "configured selection reference incomplete: {:?}",
                comparison.unavailable
            )));
        }
        expected_hash = Some(hash);
        for residual in &comparison.residuals {
            let score = &residual.score;
            let post = score
                .post_weighted_rms_db
                .filter(|value| value.is_finite())
                .ok_or_else(|| invalid("configured selection delivered residual unavailable"))?;
            let improvement = score
                .improvement_db
                .filter(|value| value.is_finite())
                .ok_or_else(|| invalid("configured selection improvement unavailable"))?;
            if !score.post_covers_baseline_grid || !score.pre_weighted_rms_db.is_finite() {
                return Err(invalid(
                    "configured selection complete baseline support unavailable",
                ));
            }
            post_sum += post;
            count += 1;
            if training {
                training_improvement += improvement;
            }
        }
    }
    Ok(ConfiguredSelectionMetrics {
        training_improvement_db: training_improvement / quality.training.curve_count as f64,
        mean_post_db: post_sum / count as f64,
    })
}
