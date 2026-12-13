use super::super::helpers::camilladsp_crossover_filter_type;
use super::super::types::ExportFormat;
use super::camilladsp::camilladsp_capabilities;
use super::camilladsp::camilladsp_physical_routing;
use super::consts::CAMILLADSP_ROUTED_STAGES;
use super::consts::PIPEWIRE_PLUGIN_TYPES;
use super::helpers::normalize_export_identifier;
use super::helpers::optional_bool;
use super::required::required_f64;
use super::required::required_str;
use super::routed::mimo_active_damping_declared;
use super::routed::routed_bass_management_declared;
use super::routed::routed_channel_names;
use super::types::ExportCapabilities;
use roomeq_model::{BassManagementRoutingGraph, DspGraph, PluginConfigWrapper};
use std::collections::{BTreeMap, BTreeSet};

pub fn validate_camilladsp_input(
    output: &DspGraph,
    sample_rate: Option<f64>,
) -> anyhow::Result<()> {
    let graph = super::super::camilladsp_routing_graph(output);
    let routed_expected = routed_bass_management_declared(output);
    let mimo_expected = mimo_active_damping_declared(output);
    if routed_expected && graph.is_none() {
        anyhow::bail!(
            "CamillaDsp export found routed bass-management metadata but could not decode its graph"
        );
    }

    validate_camilladsp_global_plugins(output, routed_expected, mimo_expected)?;
    let capabilities = camilladsp_capabilities();
    validate_export_input(output, &capabilities, sample_rate, graph.as_ref())?;
    if let Some(graph) = graph.as_ref().filter(|graph| !graph.routes.is_empty()) {
        validate_camilladsp_routing_graph(output, graph, sample_rate)?;
    }
    if mimo_expected {
        validate_mimo_active_damping_routes(output, ExportFormat::CamillaDsp)?;
    }
    Ok(())
}

pub(in super::super) fn validate_pipewire_input(
    output: &DspGraph,
    sample_rate: Option<f64>,
) -> anyhow::Result<()> {
    let graph = super::super::camilladsp_routing_graph(output);
    let routed_expected = routed_bass_management_declared(output);
    let mimo_expected = mimo_active_damping_declared(output);
    if routed_expected && graph.is_none() {
        anyhow::bail!(
            "PipeWire export found routed bass-management metadata but could not decode its graph"
        );
    }
    let routed = graph.as_ref().is_some_and(|graph| !graph.routes.is_empty());

    let endpoints = if let Some(graph) = graph.as_ref().filter(|_| routed) {
        let (inputs, outputs) = routed_channel_names(output, graph);
        vec![("input", inputs), ("output", outputs)]
    } else {
        vec![("serial", output.channels.keys().cloned().collect())]
    };
    for (endpoint, channels) in endpoints {
        let mut positions = std::collections::HashSet::new();
        for channel in channels {
            let position = super::super::pipewire_channel_position(&channel).ok_or_else(|| {
                anyhow::anyhow!(
                    "PipeWire export cannot represent channel '{channel}' as a known audio position"
                )
            })?;
            anyhow::ensure!(
                positions.insert(position.clone()),
                "PipeWire export has duplicate audio position '{position}' (channel '{channel}')"
            );
        }
        // Both tested SPA adapters silence auxiliary signals when speaker positions
        // share the stream. Homogeneous input and output groups can differ.
        let auxiliary = positions.iter().filter(|p| p.starts_with("AUX")).count();
        anyhow::ensure!(
            auxiliary == 0 || auxiliary == positions.len(),
            "PipeWire {endpoint} channel map mixes speaker and AUX positions; PipeWire 1.0.5 and 1.4.2 silence the auxiliary signals. Use CamillaDSP to preserve this layout, or explicitly wire a homogeneous channel map on each PipeWire endpoint."
        );
    }

    // The bass-management or MIMO active-damping matrix global plugin is a
    // metadata carrier for the routing graph, not a serial stage.
    for (index, plugin) in output.global_plugins.iter().enumerate() {
        let label = plugin
            .parameters
            .get("label")
            .and_then(|label| label.as_str());
        let is_bass_management_matrix = plugin.plugin_type == "matrix"
            && label == Some("home_cinema_bass_management")
            && routed;
        let is_mimo_matrix =
            plugin.plugin_type == "matrix" && label == Some("mimo_active_damping") && mimo_expected;
        if !is_bass_management_matrix && !is_mimo_matrix {
            anyhow::bail!(
                "PipeWire export does not support global plugin #{index} ('{}')",
                plugin.plugin_type
            );
        }
    }

    let capabilities = ExportCapabilities {
        format: ExportFormat::PipeWire,
        supported_plugin_types: PIPEWIRE_PLUGIN_TYPES,
        supports_driver_branches: routed,
        routed_stages: if routed {
            CAMILLADSP_ROUTED_STAGES
        } else {
            &[]
        },
        normalize_identifier: normalize_export_identifier,
        validate_plugin: validate_pipewire_plugin,
    };
    validate_export_input(output, &capabilities, sample_rate, graph.as_ref())?;
    if let Some(graph) = graph.as_ref().filter(|graph| !graph.routes.is_empty()) {
        validate_pipewire_routing_graph(output, graph, sample_rate)?;
    }
    if mimo_expected {
        validate_mimo_active_damping_routes(output, ExportFormat::PipeWire)?;
    }
    Ok(())
}

pub(super) fn validate_pipewire_routing_graph(
    output: &DspGraph,
    graph: &BassManagementRoutingGraph,
    sample_rate: Option<f64>,
) -> anyhow::Result<()> {
    let (input_channels, output_channels) = routed_channel_names(output, graph);
    validate_channel_list(&input_channels, "input")?;
    validate_channel_list(&output_channels, "output")?;
    let mut destination_has_route = vec![false; output_channels.len()];
    for (route_index, route) in graph.routes.iter().enumerate() {
        let context = format!(
            "route #{route_index} ({} -> {})",
            route.source_channel, route.destination
        );
        validate_route_endpoint(
            route.source_index,
            &route.source_channel,
            &input_channels,
            "source",
            &context,
        )?;
        validate_route_endpoint(
            route.destination_index,
            &route.destination,
            &output_channels,
            "destination",
            &context,
        )?;
        destination_has_route[route.destination_index] = true;

        if route.high_pass_hz.is_some() && route.low_pass_hz.is_some() {
            anyhow::bail!("PipeWire export {context} cannot be both high-pass and low-pass");
        }
        if let Some(frequency) = route.high_pass_hz.or(route.low_pass_hz) {
            validate_frequency(frequency, sample_rate, &context)?;
            // The serial renderer's crossover support is LR24/LR48.
            match route.crossover_type.to_ascii_lowercase().as_str() {
                "lr24" | "linkwitzriley4" | "linkwitz-riley-4" | "lr48" | "linkwitzriley8"
                | "linkwitz-riley-8" => {}
                other => {
                    anyhow::bail!(
                        "PipeWire export does not support crossover type '{other}' on {context}"
                    );
                }
            }
        }
        if !route.delay_ms.is_finite() || route.delay_ms < 0.0 {
            anyhow::bail!("PipeWire export requires a non-negative finite delay on {context}");
        }
        if !route.gain_db.is_finite()
            || !route.gain_linear.is_finite()
            || !route.matrix_gain.is_finite()
        {
            anyhow::bail!("PipeWire export requires finite gain values on {context}");
        }
    }

    if let Some(index) = destination_has_route
        .iter()
        .position(|has_route| !has_route)
    {
        anyhow::bail!(
            "PipeWire export output channel '{}' has no incoming route",
            output_channels[index]
        );
    }
    let physical = camilladsp_physical_routing(output, graph)?;
    anyhow::ensure!(
        physical
            .physical
            .inputs
            .iter()
            .map(|port| &port.name)
            .eq(input_channels.iter())
            && physical
                .physical
                .outputs
                .iter()
                .map(|port| &port.name)
                .eq(output_channels.iter()),
        "PipeWire resolved physical ports disagree with routed channel order"
    );
    Ok(())
}

pub(in super::super) fn validate_serial_external_input(
    output: &DspGraph,
    format: ExportFormat,
) -> anyhow::Result<()> {
    if output.channels.is_empty() {
        anyhow::bail!("{format:?} export requires at least one channel");
    }
    if let Some(plugin) = output.global_plugins.first() {
        anyhow::bail!(
            "{format:?} export does not support global plugin #0 ('{}')",
            plugin.plugin_type
        );
    }

    let allowed: &[&str] = match format {
        ExportFormat::EqualizerApo | ExportFormat::RoonDsp => {
            &["gain", "delay", "eq", "convolution"]
        }
        ExportFormat::Rew => &["gain", "eq"],
        ExportFormat::BiquadCoefficients => &["gain", "delay", "eq"],
        ExportFormat::EasyEffects | ExportFormat::Wavelet => &["gain", "eq"],
        _ => anyhow::bail!("internal error: no serial validator for {format:?}"),
    };

    let mut channels: Vec<_> = output.channels.iter().collect();
    channels.sort_by(|a, b| a.0.cmp(b.0));
    for (channel_name, chain) in &channels {
        if chain.channel != **channel_name {
            anyhow::bail!(
                "{format:?} export channel map key '{}' does not match chain channel '{}'",
                channel_name,
                chain.channel
            );
        }
        if chain
            .drivers
            .as_ref()
            .is_some_and(|drivers| !drivers.is_empty())
        {
            anyhow::bail!(
                "{format:?} export cannot represent active-crossover driver branches for channel '{channel_name}'"
            );
        }
        let mut convolution_count = 0usize;
        let mut eq_filter_count = 0usize;
        for (plugin_index, plugin) in chain.plugins.iter().enumerate() {
            let context = format!(
                "channel '{channel_name}' plugin #{plugin_index} ('{}')",
                plugin.plugin_type
            );
            if !allowed.contains(&plugin.plugin_type.as_str()) {
                if matches!(format, ExportFormat::EasyEffects) && plugin.plugin_type == "delay" {
                    anyhow::bail!(
                        "EasyEffects export does not support {context}. For fractional timing, check CamillaDSP compatibility and its reported common latency at the playback rate."
                    );
                }
                anyhow::bail!("{format:?} export does not support {context}");
            }
            let parameters = plugin.parameters.as_object().ok_or_else(|| {
                anyhow::anyhow!("{format:?} export requires object parameters on {context}")
            })?;
            match plugin.plugin_type.as_str() {
                "gain" => {
                    required_f64(parameters, "gain_db", &context)?;
                    optional_bool(parameters, "invert", &context)?;
                    if parameters.get("invert").and_then(|value| value.as_bool()) == Some(true) {
                        anyhow::bail!(
                            "{format:?} export cannot represent polarity inversion on {context}"
                        );
                    }
                }
                "delay" => {
                    let delay = required_f64(parameters, "delay_ms", &context)?;
                    if delay < 0.0 {
                        anyhow::bail!("{format:?} export requires non-negative delay on {context}");
                    }
                }
                "eq" => {
                    let filters = parameters
                        .get("filters")
                        .and_then(|value| value.as_array())
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "{format:?} export requires an array field 'filters' on {context}"
                            )
                        })?;
                    eq_filter_count += filters.len();
                    for (index, filter) in filters.iter().enumerate() {
                        let filter_context = format!("{context}, filter #{index}");
                        let filter = filter.as_object().ok_or_else(|| {
                            anyhow::anyhow!(
                                "{format:?} export requires an object for {filter_context}"
                            )
                        })?;
                        let filter_type = required_str(filter, "filter_type", &filter_context)?;
                        let common_filter_type = matches!(
                            filter_type,
                            "peak"
                                | "lowshelf"
                                | "highshelf"
                                | "lowpass"
                                | "highpass"
                                | "highpassvariableq"
                                | "notch"
                                | "bandpass"
                                | "allpass"
                        );
                        let coefficient_only_filter_type =
                            matches!(format, ExportFormat::BiquadCoefficients)
                                && matches!(
                                    filter_type,
                                    "lowshelforf" | "highshelforf" | "peakmatched"
                                );
                        if !common_filter_type && !coefficient_only_filter_type {
                            anyhow::bail!(
                                "{format:?} export does not support filter type '{filter_type}' on {filter_context}"
                            );
                        }
                        if matches!(format, ExportFormat::RoonDsp | ExportFormat::Wavelet)
                            && filter_type == "allpass"
                        {
                            anyhow::bail!(
                                "{format:?} export cannot represent all-pass filter on {filter_context}"
                            );
                        }
                        if matches!(format, ExportFormat::Rew) && filter_type == "bandpass" {
                            anyhow::bail!(
                                "Rew export cannot represent band-pass filter on {filter_context}"
                            );
                        }
                        super::super::extract::validate_biquad_topology(filter, &filter_context)?;
                        let frequency = required_f64(filter, "freq", &filter_context)?;
                        let q = required_f64(filter, "q", &filter_context)?;
                        if frequency <= 0.0 || q <= 0.0 {
                            anyhow::bail!(
                                "{format:?} export requires positive frequency and Q on {filter_context}"
                            );
                        }
                        required_f64(filter, "db_gain", &filter_context)?;
                    }
                }
                "convolution" => {
                    convolution_count += 1;
                    let ir_file = required_str(parameters, "ir_file", &context)?;
                    if matches!(format, ExportFormat::RoonDsp) {
                        let path = std::path::Path::new(ir_file);
                        if path.is_absolute()
                            || path.components().any(|component| {
                                !matches!(component, std::path::Component::Normal(_))
                            })
                        {
                            anyhow::bail!(
                                "RoonDsp export requires a safe relative impulse path on {context}"
                            );
                        }
                        for key in parameters.keys() {
                            if key != "ir_file" {
                                anyhow::bail!(
                                    "RoonDsp export does not support convolution parameter '{key}' on {context}"
                                );
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
        if matches!(format, ExportFormat::EasyEffects) {
            anyhow::ensure!(
                eq_filter_count <= 32,
                "EasyEffects supports at most 32 EQ bands per channel, but '{channel_name}' has {eq_filter_count}"
            );
            let gain = super::super::extract_gain_db(&chain.plugins)?;
            anyhow::ensure!(
                (-36.0..=36.0).contains(&gain),
                "EasyEffects input gain {gain} dB on '{channel_name}' is outside -36 to +36 dB"
            );
        }
        if matches!(format, ExportFormat::RoonDsp) && eq_filter_count > 20 {
            anyhow::bail!(
                "RoonDsp export supports at most 20 PEQ filters per channel; '{channel_name}' has {eq_filter_count}"
            );
        }
        if matches!(format, ExportFormat::RoonDsp) && convolution_count > 1 {
            anyhow::bail!(
                "RoonDsp export supports one convolution impulse per channel; '{channel_name}' has {convolution_count}"
            );
        }
    }

    if matches!(format, ExportFormat::EasyEffects) {
        super::super::easyeffects::channel_pair(output)?;
    }
    if matches!(format, ExportFormat::Wavelet) && channels.len() > 1 {
        let canonical = serde_json::to_value(&channels[0].1.plugins)?;
        if channels.iter().skip(1).any(|(_, chain)| {
            serde_json::to_value(&chain.plugins).ok().as_ref() != Some(&canonical)
        }) {
            anyhow::bail!(
                "{format:?} export is system-wide and cannot preserve different per-channel DSP chains"
            );
        }
    }
    if matches!(format, ExportFormat::Rew) && channels.len() != 1 {
        anyhow::bail!("Rew export requires exactly one channel per filter-settings file");
    }
    Ok(())
}

pub(super) fn validate_pipewire_plugin(
    plugin: &PluginConfigWrapper,
    sample_rate: Option<f64>,
    context: &str,
) -> anyhow::Result<()> {
    let parameters = plugin.parameters.as_object().ok_or_else(|| {
        anyhow::anyhow!("PipeWire export requires an object for parameters on {context}")
    })?;

    match plugin.plugin_type.as_str() {
        "gain" => {
            let gain_db = required_f64(parameters, "gain_db", context)?;
            if !(-150.0..=150.0).contains(&gain_db) {
                anyhow::bail!("PipeWire export requires gain_db between -150 and 150 on {context}");
            }
            optional_bool(parameters, "invert", context)?;
        }
        "delay" => {
            let delay_ms = required_f64(parameters, "delay_ms", context)?;
            if delay_ms < 0.0 {
                anyhow::bail!("PipeWire export requires non-negative delay_ms on {context}");
            }
        }
        "crossover" => {
            let crossover_type = required_str(parameters, "type", context)?;
            if !matches!(
                crossover_type.to_ascii_lowercase().as_str(),
                "lr24"
                    | "linkwitzriley4"
                    | "linkwitz-riley-4"
                    | "lr48"
                    | "linkwitzriley8"
                    | "linkwitz-riley-8"
            ) {
                anyhow::bail!(
                    "PipeWire export supports LR24 and LR48 crossover plugins, not \
                     '{crossover_type}' on {context}"
                );
            }
            let output = required_str(parameters, "output", context)?;
            if !matches!(output, "low" | "high") {
                anyhow::bail!(
                    "PipeWire export requires crossover output 'low' or 'high' on {context}"
                );
            }
            validate_frequency(
                required_f64(parameters, "frequency", context)?,
                sample_rate,
                context,
            )?;
        }
        "eq" => {
            let filters = parameters
                .get("filters")
                .and_then(|value| value.as_array())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "PipeWire export requires an array field 'filters' on {context}"
                    )
                })?;
            for (filter_index, filter) in filters.iter().enumerate() {
                let filter_context = format!("{context}, filter #{filter_index}");
                let filter = filter.as_object().ok_or_else(|| {
                    anyhow::anyhow!("PipeWire export requires an object for {filter_context}")
                })?;
                let filter_type = required_str(filter, "filter_type", &filter_context)?;
                super::super::pipewire::pipewire_filter_label(filter_type)?;
                if filter.contains_key("topology") {
                    anyhow::bail!(
                        "PipeWire export does not support explicit EQ topology on {filter_context}"
                    );
                }
                validate_frequency(
                    required_f64(filter, "freq", &filter_context)?,
                    sample_rate,
                    &filter_context,
                )?;
                let q = required_f64(filter, "q", &filter_context)?;
                if q <= 0.0 {
                    anyhow::bail!("PipeWire export requires q > 0 on {filter_context}");
                }
                required_f64(filter, "db_gain", &filter_context)?;
            }
        }
        "convolution" => {
            let ir_file = required_str(parameters, "ir_file", context)?;
            if ir_file.trim().is_empty() {
                anyhow::bail!("PipeWire export requires a non-empty ir_file on {context}");
            }
        }
        unsupported => {
            anyhow::bail!("PipeWire export does not support plugin type '{unsupported}'")
        }
    }
    Ok(())
}

pub(super) fn validate_export_input(
    output: &DspGraph,
    capabilities: &ExportCapabilities,
    sample_rate: Option<f64>,
    routing_graph: Option<&BassManagementRoutingGraph>,
) -> anyhow::Result<()> {
    if output.channels.is_empty() {
        anyhow::bail!(
            "{:?} export requires at least one channel",
            capabilities.format
        );
    }
    if let Some(sample_rate) = sample_rate
        && (!sample_rate.is_finite() || sample_rate <= 0.0)
    {
        anyhow::bail!(
            "{:?} export requires a positive finite sample rate, got {sample_rate}",
            capabilities.format
        );
    }
    if let Some(sample_rate) = sample_rate
        && (sample_rate.fract() != 0.0 || sample_rate > u32::MAX as f64)
    {
        anyhow::bail!(
            "{:?} export requires an integer sample rate representable as u32, got {sample_rate}",
            capabilities.format
        );
    }

    let routed = routing_graph.is_some_and(|graph| !graph.routes.is_empty());
    let mut normalized_channels = BTreeMap::new();
    let mut channels: Vec<_> = output.channels.iter().collect();
    channels.sort_by(|a, b| a.0.cmp(b.0));

    for (channel_name, chain) in channels {
        if chain.channel != *channel_name {
            anyhow::bail!(
                "{:?} export channel map key '{}' does not match chain channel '{}'",
                capabilities.format,
                channel_name,
                chain.channel
            );
        }

        let normalized = (capabilities.normalize_identifier)(channel_name);
        if let Some(existing) = normalized_channels.insert(normalized.clone(), channel_name) {
            anyhow::bail!(
                "{:?} export channel names '{}' and '{}' both normalize to '{normalized}'",
                capabilities.format,
                existing,
                channel_name
            );
        }

        if let Some(drivers) = chain.drivers.as_ref().filter(|drivers| !drivers.is_empty()) {
            if !capabilities.supports_driver_branches
                || !routed
                || routing_graph.is_none_or(|graph| graph.physical_sub_output != *channel_name)
            {
                anyhow::bail!(
                    "{:?} export cannot represent active-crossover driver branches for channel \
                     '{channel_name}' without changing them into a serial cascade",
                    capabilities.format
                );
            }
            for driver in drivers {
                for (plugin_index, plugin) in driver.plugins.iter().enumerate() {
                    let context = format!(
                        "physical driver '{}' plugin #{plugin_index} ('{}')",
                        driver.name, plugin.plugin_type
                    );
                    anyhow::ensure!(
                        plugin.parameters["room_eq_stage"] == "post_route"
                            && capabilities
                                .supported_plugin_types
                                .contains(&plugin.plugin_type.as_str()),
                        "{:?} routed export cannot represent {context}",
                        capabilities.format
                    );
                    (capabilities.validate_plugin)(plugin, sample_rate, &context)?;
                }
            }
        }

        for (plugin_index, plugin) in chain.plugins.iter().enumerate() {
            let context = format!(
                "channel '{channel_name}' plugin #{plugin_index} ('{}')",
                plugin.plugin_type
            );
            if !capabilities
                .supported_plugin_types
                .contains(&plugin.plugin_type.as_str())
            {
                anyhow::bail!(
                    "{:?} export does not support {context}",
                    capabilities.format
                );
            }

            if routed {
                let stage = plugin
                    .parameters
                    .get("room_eq_stage")
                    .and_then(|value| value.as_str())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "{:?} routed export requires room_eq_stage on {context}",
                            capabilities.format
                        )
                    })?;
                if !capabilities.routed_stages.contains(&stage) {
                    anyhow::bail!(
                        "{:?} routed export does not recognize room_eq_stage '{stage}' on {context}",
                        capabilities.format
                    );
                }
            }

            (capabilities.validate_plugin)(plugin, sample_rate, &context)?;
        }
    }

    Ok(())
}

pub(super) fn validate_camilladsp_global_plugins(
    output: &DspGraph,
    routed_expected: bool,
    mimo_expected: bool,
) -> anyhow::Result<()> {
    for (index, plugin) in output.global_plugins.iter().enumerate() {
        let label = plugin
            .parameters
            .get("label")
            .and_then(|label| label.as_str());
        let is_bass_management_matrix = plugin.plugin_type == "matrix"
            && label == Some("home_cinema_bass_management")
            && routed_expected;
        let is_mimo_matrix =
            plugin.plugin_type == "matrix" && label == Some("mimo_active_damping") && mimo_expected;
        if !is_bass_management_matrix && !is_mimo_matrix {
            anyhow::bail!(
                "CamillaDsp export does not support global plugin #{index} ('{}')",
                plugin.plugin_type
            );
        }
    }
    Ok(())
}

pub(super) fn validate_mimo_active_damping_routes(
    output: &DspGraph,
    format: ExportFormat,
) -> anyhow::Result<()> {
    let mimo = output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.mimo_active_damping.as_ref())
        .filter(|mimo| mimo.enabled && !mimo.routes.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{format:?} export found mimo_active_damping matrix but metadata.mimo_active_damping has no enabled routes"
            )
        })?;
    let mut destinations_covered = BTreeSet::new();
    for (idx, route) in mimo.routes.iter().enumerate() {
        let ctx = format!(
            "MIMO route #{idx} ({} -> {})",
            route.input_channel, route.output_channel
        );
        anyhow::ensure!(
            output.channels.contains_key(&route.input_channel),
            "{format:?} export {ctx} references unknown input channel '{}'",
            route.input_channel
        );
        anyhow::ensure!(
            output.channels.contains_key(&route.output_channel),
            "{format:?} export {ctx} references unknown output channel '{}'",
            route.output_channel
        );
        anyhow::ensure!(
            route.max_freq_hz.is_finite()
                && route.max_freq_hz > 0.0
                && route.rms_level_db.is_finite()
                && route.onset_delay_ms.is_finite()
                && route.onset_delay_ms >= 0.0,
            "{format:?} export {ctx} has non-finite or invalid route metadata"
        );
        let wav = route.fir_wav_path.as_deref().unwrap_or("");
        anyhow::ensure!(
            !wav.trim().is_empty() && !wav.contains('\0'),
            "{format:?} export {ctx} requires a non-empty fir_wav_path"
        );
        destinations_covered.insert(route.output_channel.as_str());
    }
    Ok(())
}

pub(super) fn validate_camilladsp_plugin(
    plugin: &PluginConfigWrapper,
    sample_rate: Option<f64>,
    context: &str,
) -> anyhow::Result<()> {
    let parameters = plugin.parameters.as_object().ok_or_else(|| {
        anyhow::anyhow!("CamillaDsp export requires an object for parameters on {context}")
    })?;

    match plugin.plugin_type.as_str() {
        "gain" => {
            let gain_db = required_f64(parameters, "gain_db", context)?;
            if !(-150.0..=150.0).contains(&gain_db) {
                anyhow::bail!(
                    "CamillaDsp export requires gain_db between -150 and 150 on {context}"
                );
            }
            optional_bool(parameters, "invert", context)?;
        }
        "delay" => {
            let delay_ms = required_f64(parameters, "delay_ms", context)?;
            if delay_ms < 0.0 {
                anyhow::bail!("CamillaDsp export requires non-negative delay_ms on {context}");
            }
        }
        "crossover" => {
            let crossover_type = required_str(parameters, "type", context)?;
            let output = required_str(parameters, "output", context)?;
            camilladsp_crossover_filter_type(crossover_type, output)?;
            validate_frequency(
                required_f64(parameters, "frequency", context)?,
                sample_rate,
                context,
            )?;
        }
        "eq" => {
            let filters = parameters
                .get("filters")
                .and_then(|value| value.as_array())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "CamillaDsp export requires an array field 'filters' on {context}"
                    )
                })?;
            for (filter_index, filter) in filters.iter().enumerate() {
                let filter_context = format!("{context}, filter #{filter_index}");
                let filter = filter.as_object().ok_or_else(|| {
                    anyhow::anyhow!("CamillaDsp export requires an object for {filter_context}")
                })?;
                let filter_type = required_str(filter, "filter_type", &filter_context)?;
                if let Some(topology) = filter.get("topology") {
                    let topology = topology.as_str().unwrap_or("<non-string>");
                    anyhow::bail!(
                        "CamillaDsp export does not support EQ topology '{topology}' on \
                         {filter_context}"
                    );
                }
                if !matches!(
                    filter_type,
                    "peak"
                        | "lowshelf"
                        | "highshelf"
                        | "lowpass"
                        | "highpass"
                        | "highpassvariableq"
                        | "notch"
                        | "bandpass"
                        | "allpass"
                ) {
                    anyhow::bail!(
                        "CamillaDsp export does not support filter type '{filter_type}' on \
                         {filter_context}"
                    );
                }
                validate_frequency(
                    required_f64(filter, "freq", &filter_context)?,
                    sample_rate,
                    &filter_context,
                )?;
                let q = required_f64(filter, "q", &filter_context)?;
                if q <= 0.0 {
                    anyhow::bail!("CamillaDsp export requires q > 0 on {filter_context}");
                }
                required_f64(filter, "db_gain", &filter_context)?;
            }
        }
        "convolution" => {
            let ir_file = required_str(parameters, "ir_file", context)?;
            if ir_file.trim().is_empty() {
                anyhow::bail!("CamillaDsp export requires a non-empty ir_file on {context}");
            }
        }
        unsupported => {
            anyhow::bail!("CamillaDsp export does not support plugin type '{unsupported}'")
        }
    }
    Ok(())
}

pub(super) fn validate_camilladsp_routing_graph(
    output: &DspGraph,
    graph: &BassManagementRoutingGraph,
    sample_rate: Option<f64>,
) -> anyhow::Result<()> {
    let (input_channels, output_channels) = routed_channel_names(output, graph);
    validate_channel_list(&input_channels, "input")?;
    validate_channel_list(&output_channels, "output")?;
    let mut destination_has_route = vec![false; output_channels.len()];
    for (route_index, route) in graph.routes.iter().enumerate() {
        let context = format!(
            "route #{route_index} ({} -> {})",
            route.source_channel, route.destination
        );
        validate_route_endpoint(
            route.source_index,
            &route.source_channel,
            &input_channels,
            "source",
            &context,
        )?;
        validate_route_endpoint(
            route.destination_index,
            &route.destination,
            &output_channels,
            "destination",
            &context,
        )?;
        destination_has_route[route.destination_index] = true;

        if route.high_pass_hz.is_some() && route.low_pass_hz.is_some() {
            anyhow::bail!("CamillaDsp export {context} cannot be both high-pass and low-pass");
        }
        if let Some((frequency, output)) = route
            .high_pass_hz
            .map(|frequency| (frequency, "high"))
            .or_else(|| route.low_pass_hz.map(|frequency| (frequency, "low")))
        {
            validate_frequency(frequency, sample_rate, &context)?;
            camilladsp_crossover_filter_type(&route.crossover_type, output)?;
        }
        if !route.delay_ms.is_finite() || route.delay_ms < 0.0 {
            anyhow::bail!("CamillaDsp export requires a non-negative finite delay on {context}");
        }
        if !route.gain_db.is_finite()
            || !route.gain_linear.is_finite()
            || !route.matrix_gain.is_finite()
        {
            anyhow::bail!("CamillaDsp export requires finite gain values on {context}");
        }
    }

    if let Some(index) = destination_has_route
        .iter()
        .position(|has_route| !has_route)
    {
        anyhow::bail!(
            "CamillaDsp export output channel '{}' has no incoming route",
            output_channels[index]
        );
    }
    let physical = camilladsp_physical_routing(output, graph)?;
    anyhow::ensure!(
        physical
            .physical
            .inputs
            .iter()
            .map(|port| &port.name)
            .eq(input_channels.iter())
            && physical
                .physical
                .outputs
                .iter()
                .map(|port| &port.name)
                .eq(output_channels.iter()),
        "CamillaDsp resolved physical ports disagree with routed channel order"
    );
    Ok(())
}

pub(super) fn validate_channel_list(channels: &[String], kind: &str) -> anyhow::Result<()> {
    if channels.is_empty() {
        anyhow::bail!("CamillaDsp routed export requires at least one {kind} channel");
    }
    let mut seen = BTreeSet::new();
    for channel in channels {
        if !seen.insert(channel) {
            anyhow::bail!("CamillaDsp routed export repeats {kind} channel '{channel}'");
        }
    }
    Ok(())
}

pub(super) fn validate_route_endpoint(
    index: usize,
    name: &str,
    channels: &[String],
    endpoint: &str,
    context: &str,
) -> anyhow::Result<()> {
    let Some(expected) = channels.get(index) else {
        anyhow::bail!(
            "CamillaDsp export {context} has {endpoint} index {index}, but only {} {endpoint} \
             channels exist",
            channels.len()
        );
    };
    if expected != name {
        anyhow::bail!(
            "CamillaDsp export {context} {endpoint} index {index} names '{expected}', not '{name}'"
        );
    }
    Ok(())
}

pub(super) fn validate_frequency(
    frequency: f64,
    sample_rate: Option<f64>,
    context: &str,
) -> anyhow::Result<()> {
    if frequency <= 0.0 {
        anyhow::bail!("CamillaDsp export requires a positive frequency on {context}");
    }
    if let Some(sample_rate) = sample_rate
        && frequency >= sample_rate / 2.0
    {
        let nyquist = sample_rate / 2.0;
        anyhow::bail!(
            "CamillaDsp export frequency {frequency} Hz on {context} must be below the \
             {nyquist} Hz Nyquist frequency"
        );
    }
    Ok(())
}
