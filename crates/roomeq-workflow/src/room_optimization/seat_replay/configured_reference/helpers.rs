
use super::super::helpers::invalid;
use super::super::helpers::measured;
use super::super::helpers::passband_observation_config;
use super::super::*;

pub(super) const METHOD: &str = "configured_routing_unprocessed_captures_v1";

pub(super) fn graph_hash(reference: &RoomOptimizationResult) -> Result<String> {
    let channels: BTreeMap<_, _> = reference
        .channels
        .iter()
        .map(|(name, chain)| {
            let drivers = chain.drivers.as_ref().map(|drivers| {
                drivers.iter().map(|driver| {
            serde_json::json!({"name": driver.name, "plugins": driver.plugins})
        }).collect::<Vec<_>>()
            });
            (
                name,
                serde_json::json!({"plugins": chain.plugins, "drivers": drivers}),
            )
        })
        .collect();
    let payload = serde_json::json!({
        "method": METHOD, "channels": channels,
        "routing": reference.metadata.bass_management.as_ref().and_then(|bass| bass.routing_graph.as_ref()),
    });
    let bytes = serde_json::to_vec(&payload).map_err(|error| invalid(error.to_string()))?;
    Ok(crate::artifacts::sha256_hex(&bytes))
}

pub(super) fn observation_config(
    config: &RoomConfig,
    reference: &RoomOptimizationResult,
    physical: &BTreeMap<String, Vec<Curve>>,
    input: &str,
    seat: usize,
) -> Result<RoomConfig> {
    if reference
        .metadata
        .bass_management
        .as_ref()
        .is_some_and(|bass| bass.routing_graph.is_some())
    {
        return passband_observation_config(config, reference, physical, input, seat);
    }
    let mut observation = config.clone();
    let outputs = reference
        .channels
        .get(input)
        .and_then(|chain| chain.drivers.as_ref())
        .map(|drivers| {
            drivers
                .iter()
                .map(|driver| driver.name.as_str())
                .collect::<Vec<_>>()
        })
        .unwrap_or_else(|| vec![input]);
    let mut low = f64::INFINITY;
    let mut high = f64::INFINITY;
    for output in outputs {
        let raw = measured(physical, output, seat)?;
        let (passband, _) =
            roomeq_engine::analysis::response_metrics::detect_fullrange_passband_and_mean(raw);
        let (lo, hi) =
            passband.ok_or_else(|| invalid("configured comparison passband unavailable"))?;
        low = low.min(lo);
        high = high.min(hi);
    }
    if !low.is_finite() || !high.is_finite() || high <= low {
        return Err(invalid("configured comparison has no common support"));
    }
    // Driver arrays are steered (gains/delays) only inside the active
    // correction band; outside it the steering comb is not a correction
    // claim and a real array is band-limited by its crossover. Score
    // array inputs over the correction band intersected with common
    // measured support, not the full measured passband.
    if reference
        .channels
        .get(input)
        .and_then(|chain| chain.drivers.as_ref())
        .is_some_and(|drivers| !drivers.is_empty())
    {
        let [band_low, band_high] = config.optimizer.active_correction_band();
        low = low.max(band_low);
        high = high.min(band_high);
        if !low.is_finite() || !high.is_finite() || high <= low {
            return Err(invalid(
                "configured comparison has no common support in the correction band",
            ));
        }
    }
    observation.optimizer.min_freq = low;
    observation.optimizer.max_freq = high;
    Ok(observation)
}
