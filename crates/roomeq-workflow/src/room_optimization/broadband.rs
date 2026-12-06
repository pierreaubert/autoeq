
use super::helpers::is_subwoofer_channel;
use super::reports::*;
use roomeq_model::{Curve, RoomConfig};
use std::collections::HashMap;

pub(super) fn broadband_matching_within_correction_band(config: &RoomConfig) -> bool {
    let [low, high] = config.optimizer.active_correction_band();
    broadband_shelves_supported_by_band((low, high))
}

pub(super) fn broadband_shelves_supported_by_band((low, high): (f64, f64)) -> bool {
    roomeq_engine::spectral_align::broadband_shelves_supported_by_band((low, high))
}

pub(super) fn shared_alignment_fit_band(
    config: &RoomConfig,
    corrected_curves: &HashMap<String, Curve>,
) -> (f64, f64) {
    if !broadband_matching_within_correction_band(config) {
        // Level alignment needs an observation band, not the bass correction
        // band. Callers doing height alignment supply original measurements.
        let names = corrected_curves
            .keys()
            .filter(|name| !is_subwoofer_channel(config, name))
            .cloned()
            .collect::<Vec<_>>();
        let crossover = config.crossovers.as_ref().map_or(80.0, |crossovers| {
            crossovers
                .values()
                .filter_map(|crossover| {
                    crossover
                        .frequency
                        .or_else(|| crossover.frequency_range.map(|range| range.1))
                })
                .fold(80.0_f64, f64::max)
        });
        return crate::topology::main_level_alignment_band(corrected_curves, &names, crossover)
            .unwrap_or((f64::NAN, f64::NAN));
    }
    // Height/timbre fitting compares full-range channels. Including the routed
    // subwoofer band makes the intersection collapse at the crossover, which
    // triggers the full-band fallback and reintroduces intentional rolloff.
    let (min_freq, max_freq) = corrected_curves
        .keys()
        .filter(|channel_name| !is_subwoofer_channel(config, channel_name))
        .fold(
            (config.optimizer.min_freq, config.optimizer.max_freq),
            |(shared_min, shared_max), channel_name| {
                let (channel_min, channel_max) =
                    final_score_band_for_channel(config, channel_name, None);
                let (passband, _) =
                    roomeq_engine::analysis::response_metrics::detect_fullrange_passband_and_mean(
                        &corrected_curves[channel_name],
                    );
                let Some((pass_low, pass_high)) = passband else {
                    return (f64::INFINITY, f64::NEG_INFINITY);
                };
                (
                    shared_min.max(channel_min).max(pass_low),
                    shared_max.min(channel_max).min(pass_high),
                )
            },
        );

    if max_freq > min_freq {
        (min_freq, max_freq)
    } else {
        (f64::NAN, f64::NAN)
    }
}
