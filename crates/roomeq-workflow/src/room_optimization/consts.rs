
use super::helpers::is_subwoofer_channel;
use super::misc_mod::uses_routed_home_cinema_inputs;
use super::reports::*;
use roomeq_model::{Curve, RoomConfig};
use std::collections::HashMap;

pub(super) const FINAL_CHANNEL_LEVEL_TOLERANCE_DB: f64 = 0.5;

/// Deepest permitted final level-alignment trim. Alignment beyond this is
/// level correction, not channel matching: deeper trims are capped and the
/// residual spread is accepted (reported Degraded) instead of discarding
/// an otherwise valid correction to chase exact broadband equality.
pub(super) const FINAL_CHANNEL_LEVEL_MAX_TRIM_DB: f64 = 2.0;

pub(super) const FINAL_CHANNEL_LEVEL_MIN_HZ: f64 = 100.0;

pub(super) const FINAL_CHANNEL_LEVEL_MAX_HZ: f64 = 1_000.0;

/// Compute down-only gains which restore equal broadband level within each
/// role-compatible channel pair/group after all correction stages have run.
pub(super) fn final_role_level_alignment_gains(
    config: &RoomConfig,
    curves: &HashMap<String, Curve>,
    reference_curves: &HashMap<String, Curve>,
) -> (HashMap<String, f64>, f64, (f64, f64)) {
    let matching_enabled = config
        .optimizer
        .channel_matching
        .clone()
        .unwrap_or_default()
        .enabled;
    if !matching_enabled {
        return (HashMap::new(), 0.0, (0.0, 0.0));
    }

    if uses_routed_home_cinema_inputs(config) {
        // Cinema calibration is shared by every main, not just left/right
        // pairs. A pair-only check misses whole groups shifted by 10 dB.
        let mains: HashMap<_, _> = curves
            .iter()
            .filter(|(name, _)| !is_subwoofer_channel(config, name))
            .map(|(name, curve)| (name.clone(), curve.clone()))
            .collect();
        if mains.len() < 2 {
            return (HashMap::new(), 0.0, (0.0, 0.0));
        }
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
        let names = mains.keys().cloned().collect::<Vec<_>>();
        let Ok(band) =
            crate::topology::main_level_alignment_band(reference_curves, &names, crossover)
        else {
            return (HashMap::new(), f64::NAN, (0.0, 0.0));
        };
        let ranges = names.into_iter().map(|name| (name, band)).collect();
        let gains = roomeq_engine::topology::align_channels_to_lowest(&mains, &ranges);
        let spread = gains.values().map(|gain| -gain).fold(0.0_f64, f64::max);
        let gains = if spread > FINAL_CHANNEL_LEVEL_TOLERANCE_DB {
            gains
                .into_iter()
                .filter(|(_, gain)| *gain < -0.01)
                .collect()
        } else {
            HashMap::new()
        };
        return (gains, spread, band);
    }
    let fallback_max = config.optimizer.max_freq.min(FINAL_CHANNEL_LEVEL_MAX_HZ);
    let fallback_min = config
        .optimizer
        .min_freq
        .max(FINAL_CHANNEL_LEVEL_MIN_HZ)
        .min(fallback_max);
    let upper_min = config.optimizer.max_freq;
    let upper_max = curves
        .values()
        .filter_map(|curve| curve.freq.last().copied())
        .fold(20_000.0_f64, f64::min)
        .min(20_000.0);
    let use_upper_band = upper_min.is_finite()
        && upper_min > 0.0
        && upper_max.is_finite()
        && upper_max >= 2.0 * upper_min;
    let band = if use_upper_band {
        (upper_min, upper_max)
    } else {
        (fallback_min, fallback_max)
    };
    let mut gains = HashMap::new();
    let mut max_spread_db = 0.0_f64;

    for group in role_aware_channel_matching_groups_with_keys(curves) {
        let group_gains = if use_upper_band {
            let zero_targets = group
                .curves
                .iter()
                .map(|(name, curve)| {
                    (
                        name.clone(),
                        Curve {
                            freq: curve.freq.clone(),
                            spl: ndarray::Array1::zeros(curve.freq.len()),
                            ..Curve::default()
                        },
                    )
                })
                .collect::<HashMap<_, _>>();
            let levels = group
                .curves
                .iter()
                .map(|(name, curve)| {
                    roomeq_engine::spectral_align::upper_band_target_reference(
                        curve,
                        &zero_targets[name],
                        config.optimizer.max_freq,
                    )
                    .map(|level| (name.clone(), level))
                })
                .collect::<Option<Vec<_>>>();
            if let Some(levels) = levels {
                let quietest = levels
                    .iter()
                    .map(|(_, level)| *level)
                    .fold(f64::INFINITY, f64::min);
                levels
                    .into_iter()
                    .map(|(name, level)| (name, quietest - level))
                    .collect()
            } else {
                max_spread_db = f64::NAN;
                HashMap::new()
            }
        } else {
            let ranges = group
                .curves
                .keys()
                .map(|name| (name.clone(), band))
                .collect::<HashMap<_, _>>();
            roomeq_engine::topology::align_channels_to_lowest(&group.curves, &ranges)
        };
        let spread_db = group_gains
            .values()
            .map(|gain_db| (-gain_db).max(0.0))
            .fold(0.0_f64, f64::max);
        max_spread_db = max_spread_db.max(spread_db);

        if spread_db > FINAL_CHANNEL_LEVEL_TOLERANCE_DB {
            gains.extend(
                group_gains
                    .into_iter()
                    .filter(|(_, gain_db)| *gain_db < -0.01),
            );
        }
    }

    (gains, max_spread_db, band)
}
