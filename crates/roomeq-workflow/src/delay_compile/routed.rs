
use super::branch::Branch;
use super::branch_endpoints::resolve_branch_endpoints;
use super::helpers::all_delay_plugins;
use super::helpers::plugin_gain_sum;
use super::helpers::staged_delay_plugins;
use super::types::BranchKind;
use super::types::DelayLocation;
use roomeq_model::{BassManagementRoute, ChannelDspChain};
use std::collections::HashMap;

/// Positive gain in the plugin stage consumed by one physical route endpoint.
///
/// Physical routing resolves source `pre_route` and destination `post_route`
/// plugins into separate ports. Summing a channel's full plugin list at both
/// endpoints double-counts self-routes and assigns output-owned main EQ to
/// redirected sub branches. `route_owned` controls are already represented by
/// `route.gain_db`; do not add them a second time. Unknown ownership fails
/// closed because it cannot be mirrored safely.
pub(super) fn routed_chain_gain_sum(
    plugins: &[roomeq_model::PluginConfigWrapper],
    owner: &str,
) -> Option<f64> {
    let mut sum = 0.0;
    for plugin in plugins {
        let stage = plugin
            .parameters
            .get("room_eq_stage")
            .and_then(serde_json::Value::as_str)?;
        match stage {
            "pre_route" | "post_route" if stage == owner => {
                sum += plugin_gain_sum(plugin)?;
            }
            "pre_route" | "post_route" => {}
            "route_owned"
                if matches!(plugin.plugin_type.as_str(), "gain" | "delay" | "crossover") => {}
            _ => return None,
        }
    }
    Some(sum)
}

/// Positive gain in a physical sub driver, mirroring the routing resolver.
/// Ordinary driver gain/delay controls are already baked into route values;
/// only explicitly correction-owned gain is emitted as driver processing.
pub(super) fn routed_driver_gain_sum(plugins: &[roomeq_model::PluginConfigWrapper]) -> Option<f64> {
    let mut sum = 0.0;
    for plugin in plugins {
        if plugin
            .parameters
            .get("room_eq_stage")
            .and_then(serde_json::Value::as_str)
            != Some("post_route")
        {
            return None;
        }
        match plugin.plugin_type.as_str() {
            "gain"
                if plugin
                    .parameters
                    .get("room_eq_correction_gain")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true) =>
            {
                sum += plugin_gain_sum(plugin)?;
            }
            "gain" | "delay" => {}
            "eq" => sum += plugin_gain_sum(plugin)?,
            "convolution" => return None,
            "crossover" | "limiter" => {}
            _ => return None,
        }
    }
    Some(sum)
}

/// Build the branch for one route, mirroring replay membership.
pub(super) fn routed_branch(
    channels: &HashMap<String, ChannelDspChain>,
    route: &BassManagementRoute,
) -> Option<Branch> {
    let endpoints = resolve_branch_endpoints(channels, route)?;
    let mut channel_plugins = Vec::new();
    // Input chain pre_route delays (shared across the input's routes).
    if let Some(name) = endpoints.input.as_ref()
        && let Some(input) = channels.get(name.as_str())
    {
        channel_plugins.extend(
            staged_delay_plugins(&route.source_channel, &input.plugins, "pre_route")
                .into_iter()
                .map(|plugin_index| {
                    DelayLocation::ChannelPlugin(route.source_channel.clone(), plugin_index)
                }),
        );
    }
    // Post chain post_route delays (shared across routes into the channel).
    if let Some(post) = channels.get(endpoints.post.as_str()) {
        channel_plugins.extend(
            staged_delay_plugins(&endpoints.post, &post.plugins, "post_route")
                .into_iter()
                .map(|plugin_index| {
                    DelayLocation::ChannelPlugin(endpoints.post.clone(), plugin_index)
                }),
        );
    }
    let mut driver_plugins = Vec::new();
    if let Some(driver) = endpoints.driver {
        driver_plugins.extend(
            all_delay_plugins(
                &channels
                    .get(endpoints.post.as_str())?
                    .drivers
                    .as_ref()?
                    .get(driver)?
                    .plugins,
            )
            .into_iter()
            .map(|plugin_index| {
                DelayLocation::DriverPlugin(endpoints.post.clone(), driver, plugin_index)
            }),
        );
    }
    Some(Branch {
        kind: BranchKind::Standalone {
            channel: endpoints.post,
        },
        route: None,
        channel_plugins,
        driver_plugins,
    })
}
