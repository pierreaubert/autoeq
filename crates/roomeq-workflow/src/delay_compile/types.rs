
use super::branch::assemble_branches;
use super::delay_location::read_plugin_delay;
use super::delay_location::write_delay;
use super::helpers::SNAP_EPSILON_MS;
use super::helpers::pad_standalone_branch;
use super::helpers::zero_unreplayed_plugin_delay;
use roomeq_model::{BassManagementRoute, ChannelDspChain};
use std::collections::{HashMap, HashSet};

/// Outcome of one delay-compilation pass.
#[derive(Debug, Clone, PartialEq)]
pub struct DelayCompilationReport {
    /// Uniform offset added to every branch total, in ms.
    ///
    /// Zero when the graph was already causal. Serialize alongside the
    /// graph: realizing the compiled delays requires this much common
    /// latency beyond the previously most advanced path.
    pub common_latency_ms: f64,
    /// Branches compiled (routed plus standalone).
    pub branches: usize,
    /// True when the causality net zeroed a delay outside replayed stages.
    ///
    /// Pre-compile replay verdicts (including the splice recheck) evaluated
    /// different acoustics than the shipped graph realizes at that stage,
    /// so the pipeline must fail closed rather than transfer the verdict.
    pub replay_diverged: bool,
    /// Human-readable record of shifts, skips, and divergences.
    pub advisories: Vec<String>,
}

/// Location of one adjustable delay element.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum DelayLocation {
    /// `routes[index].delay_ms`.
    Route(usize),
    /// Channel plugin: (channel, plugin index).
    ChannelPlugin(String, usize),
    /// Driver plugin: (channel, driver index, plugin index).
    DriverPlugin(String, usize, usize),
}

/// Compile graph delays to nonnegative values, preserving branch totals.
///
/// See the module documentation for the algorithm. Returns the compilation
/// report; `common_latency_ms` is the serialized common offset.
pub fn compile_graph_delays_causal(
    channels: &mut HashMap<String, ChannelDspChain>,
    mut routes: Option<&mut Vec<BassManagementRoute>>,
) -> DelayCompilationReport {
    let mut advisories = Vec::new();
    // Branch membership in deterministic order: routes in graph order,
    // then standalone channels and drivers by sorted name.
    let (branches, _) = assemble_branches(
        channels,
        routes.as_deref().map(Vec::as_slice),
        &mut advisories,
    );
    // Element values keyed by location, read before any mutation.
    let mut values: HashMap<DelayLocation, f64> = HashMap::new();
    for branch in &branches {
        for location in branch.locations() {
            if values.contains_key(&location) {
                continue;
            }
            let value = match &location {
                DelayLocation::Route(index) => routes
                    .as_deref()
                    .and_then(|routes| routes.get(*index))
                    .map(|route| route.delay_ms),
                _ => read_plugin_delay(channels, &location),
            };
            match value {
                Some(value) => {
                    values.insert(location.clone(), value);
                }
                None => advisories.push(format!(
                    "delay_compile: skipped malformed delay element {location:?}"
                )),
            }
        }
    }
    // Per-branch deficits; shared elements count toward every sharing branch.
    let mut deficits = vec![0.0; branches.len()];
    for (index, branch) in branches.iter().enumerate() {
        deficits[index] = branch
            .locations()
            .iter()
            .filter_map(|location| values.get(location))
            .filter(|value| **value < -SNAP_EPSILON_MS)
            .map(|value| -*value)
            .sum();
    }
    let common = deficits
        .iter()
        .fold(0.0_f64, |max, deficit| max.max(*deficit));
    // Zero negatives once each (idempotent), snap dust silently.
    let mut zeroed: HashSet<DelayLocation> = HashSet::new();
    for branch in &branches {
        for location in branch.locations() {
            if !zeroed.insert(location.clone()) {
                continue;
            }
            let Some(value) = values.get(&location).copied() else {
                continue;
            };
            // Zero deficits; negative dust snaps along silently.
            if value < 0.0 {
                write_delay(channels, routes.as_deref_mut(), &location, 0.0);
            }
        }
    }
    // Residual per branch: routes carry it for routed branches, channel
    // plugins (or one appended padding plugin) for standalone branches.
    for (index, branch) in branches.iter().enumerate() {
        let residual = common - deficits[index];
        if residual < SNAP_EPSILON_MS {
            continue;
        }
        match &branch.kind {
            BranchKind::Routed { route_index } => {
                let routes = routes.as_deref_mut().expect("routed branch needs routes");
                routes[*route_index].delay_ms += residual;
            }
            BranchKind::Standalone { channel } => {
                pad_standalone_branch(channels, channel, residual, &mut advisories);
            }
        }
    }
    // Causality net: zero negatives outside replayed stages for playback.
    let mut replay_diverged = false;
    for (name, chain) in channels.iter_mut() {
        for (plugin_index, plugin) in chain.plugins.iter_mut().enumerate() {
            zero_unreplayed_plugin_delay(
                plugin,
                &format!("channel '{name}' plugin {plugin_index}"),
                &mut advisories,
                &mut replay_diverged,
            );
        }
        if let Some(drivers) = chain.drivers.as_mut() {
            for (driver_index, driver) in drivers.iter_mut().enumerate() {
                for (plugin_index, plugin) in driver.plugins.iter_mut().enumerate() {
                    zero_unreplayed_plugin_delay(
                        plugin,
                        &format!("channel '{name}' driver {driver_index} plugin {plugin_index}"),
                        &mut advisories,
                        &mut replay_diverged,
                    );
                }
            }
        }
    }
    if common > 0.0 {
        advisories.push(format!(
            "delay_compile: shifted {} branches by {common:.6} ms common latency",
            branches.len()
        ));
    }
    DelayCompilationReport {
        common_latency_ms: common,
        branches: branches.len(),
        replay_diverged,
        advisories,
    }
}

#[derive(Debug, Clone)]
pub(super) enum BranchKind {
    Routed { route_index: usize },
    Standalone { channel: String },
}

/// Resolved branch endpoints shared by delay and gain passes.
pub(super) struct BranchEndpoints {
    pub(super) input: Option<String>,
    pub(super) post: String,
    pub(super) driver: Option<usize>,
}
