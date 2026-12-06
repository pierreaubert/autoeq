
use super::branch::Branch;
use super::branch_endpoints::branch_gain_bound;
use super::branch_endpoints::resolve_branch_endpoints;
use super::delay_location::element_key;
use super::helpers::all_delay_plugins;
use super::helpers::chain_gain_sum;
use super::helpers::fed_channels;
use super::helpers::scale_eq_gains_for_bound;
use super::types::BranchKind;
use super::types::DelayLocation;
use roomeq_model::{BassManagementRoute, ChannelDspChain};
use std::collections::HashMap;

pub(crate) fn correction_strength_for_electrical_ceiling(
    channels: &HashMap<String, ChannelDspChain>,
    routes: Option<&[BassManagementRoute]>,
    ceiling_db: f64,
    lfe_playback_gain_db: f64,
) -> Option<f64> {
    if !ceiling_db.is_finite() || ceiling_db < 0.0 || !lfe_playback_gain_db.is_finite() {
        return None;
    }
    let bound_at = |strength| {
        let mut scaled = channels.clone();
        scale_eq_gains_for_bound(&mut scaled, strength)?;
        electrical_boost_bound_db(&scaled, routes, lfe_playback_gain_db)
    };
    let zero = bound_at(0.0)?;
    if zero > ceiling_db {
        return None;
    }
    let full = bound_at(1.0)?;
    if full <= ceiling_db {
        return Some(1.0);
    }

    // Each scaled EQ contribution is max(strength * gain_db, 0); fixed gain
    // plugins and route gains are unchanged. The exact evaluator is monotone
    // on [0, 1], including negative gains and branches with different trims.
    let mut feasible = 0.0;
    let mut infeasible = 1.0;
    for _ in 0..64 {
        let middle = feasible + (infeasible - feasible) * 0.5;
        if middle == feasible || middle == infeasible {
            break;
        }
        if bound_at(middle).is_some_and(|bound| bound <= ceiling_db) {
            feasible = middle;
        } else {
            infeasible = middle;
        }
    }
    // Keep an inward representable point in case the branch sum rounded up
    // at the computed endpoint. Re-evaluate with the same branch evaluator.
    while bound_at(feasible).is_none_or(|bound| bound > ceiling_db) {
        feasible = feasible.next_down();
        if feasible <= 0.0 {
            return Some(0.0);
        }
    }
    Some(feasible)
}

pub(crate) fn electrical_boost_bound_db(
    channels: &HashMap<String, ChannelDspChain>,
    routes: Option<&[BassManagementRoute]>,
    lfe_playback_gain_db: f64,
) -> Option<f64> {
    if !lfe_playback_gain_db.is_finite() {
        return None;
    }
    let mut best: Option<f64> = None;
    let mut consider = |bound: Option<f64>| {
        if let Some(bound) = bound {
            best = Some(best.map_or(bound, |current: f64| current.max(bound)));
        }
    };
    match routes {
        Some(routes) => {
            for route in routes {
                // LFE routes bake the standardized playback calibration
                // into their route gain; it is structural level, not
                // correction boost, so only the remainder counts.
                let route_gain_db = if route.route_kind == "lfe_lowpass_to_sub" {
                    route.gain_db - lfe_playback_gain_db
                } else {
                    route.gain_db
                };
                consider(
                    resolve_branch_endpoints(channels, route).and_then(|endpoints| {
                        branch_gain_bound(channels, &endpoints, route_gain_db)
                    }),
                );
            }
            standalone_channel_names(channels, Some(routes))
                .into_iter()
                .for_each(|name| consider(standalone_gain_bound(channels, name)));
        }
        None => standalone_channel_names(channels, None)
            .into_iter()
            .for_each(|name| consider(standalone_gain_bound(channels, name))),
    }
    best
}

/// Gain bound for one standalone channel (per driver when present).
pub(super) fn standalone_gain_bound(
    channels: &HashMap<String, ChannelDspChain>,
    name: &str,
) -> Option<f64> {
    let chain = channels.get(name)?;
    let shared = chain_gain_sum(&chain.plugins)?;
    match chain.drivers.as_ref() {
        Some(drivers) if !drivers.is_empty() => drivers
            .iter()
            .filter_map(|driver| chain_gain_sum(&driver.plugins).map(|bound| shared + bound))
            .fold(None, |max, bound| {
                Some(max.map_or(bound, |current: f64| current.max(bound)))
            }),
        // No drivers (or an empty driver list): the channel is the branch.
        _ => Some(shared),
    }
}

/// Sorted names of channels no route feeds, for determinism.
pub(super) fn standalone_channel_names<'a>(
    channels: &'a HashMap<String, ChannelDspChain>,
    routes: Option<&[BassManagementRoute]>,
) -> Vec<&'a String> {
    let fed = routes.map(|routes| fed_channels(channels, routes));
    let mut names: Vec<&String> = channels
        .keys()
        .filter(|name| fed.as_ref().is_none_or(|fed| !fed.contains(name.as_str())))
        .collect();
    names.sort();
    names
}

/// Branches for channels no route feeds, by sorted name for determinism.
pub(super) fn standalone_branches(
    channels: &HashMap<String, ChannelDspChain>,
    routes: Option<&[BassManagementRoute]>,
) -> Vec<Branch> {
    let mut branches = Vec::new();
    for name in standalone_channel_names(channels, routes) {
        let chain = &channels[name.as_str()];
        match chain.drivers.as_ref() {
            Some(drivers) => {
                for (driver_index, driver) in drivers.iter().enumerate() {
                    let mut channel_plugins: Vec<DelayLocation> = all_delay_plugins(&chain.plugins)
                        .into_iter()
                        .map(|plugin_index| {
                            DelayLocation::ChannelPlugin(name.clone(), plugin_index)
                        })
                        .collect();
                    // Deterministic element order: channel plugins first.
                    channel_plugins.sort_by_key(element_key);
                    let mut driver_plugins: Vec<DelayLocation> = all_delay_plugins(&driver.plugins)
                        .into_iter()
                        .map(|plugin_index| {
                            DelayLocation::DriverPlugin(name.clone(), driver_index, plugin_index)
                        })
                        .collect();
                    driver_plugins.sort_by_key(element_key);
                    branches.push(Branch {
                        kind: BranchKind::Standalone {
                            channel: name.clone(),
                        },
                        route: None,
                        channel_plugins,
                        driver_plugins,
                    });
                }
            }
            None => {
                let mut channel_plugins: Vec<DelayLocation> = all_delay_plugins(&chain.plugins)
                    .into_iter()
                    .map(|plugin_index| DelayLocation::ChannelPlugin(name.clone(), plugin_index))
                    .collect();
                channel_plugins.sort_by_key(element_key);
                branches.push(Branch {
                    kind: BranchKind::Standalone {
                        channel: name.clone(),
                    },
                    route: None,
                    channel_plugins,
                    driver_plugins: Vec::new(),
                });
            }
        }
    }
    branches
}
