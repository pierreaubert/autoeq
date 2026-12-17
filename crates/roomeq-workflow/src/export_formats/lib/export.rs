use super::apo::export_equalizer_apo;
use super::camilladsp::camilladsp_route_prefix;
use super::camilladsp::camilladsp_routing_graph;
use super::channel::channel_short_name;
use super::channel::sorted_channels;
use super::collect::collect_all_plugins;
use super::conformance::camilladsp_physical_routing;
use super::conformance::normalize_export_identifier;
pub use super::conformance::validate_camilladsp_input;
use super::conformance::{
    routed_channel_names, validate_pipewire_input, validate_serial_external_input,
};
use super::export_format::ensure_external_export_supported;
use super::extract::extract_convolution_paths;
use super::extract::extract_delay_ms;
use super::extract::extract_eq_filters;
use super::extract::extract_gain_db;
use super::helpers::WAVELET_BANDS;
pub use super::helpers::parse_biquad_filter_type;
use super::helpers::roon_filter_type;
pub use super::package::{
    ConvolutionResource, ExportPackage, ExportPackageMember, package_convolution_sidecars,
};
use super::pipewire::pipewire_channel_position;
use super::rew::export_rew;
use super::types::ExportArtifactManifest;
pub use super::types::ExportFormat;
use super::types::ExportNodeKind;
use super::types_mod::PipeWireChainEnds;
use super::write::write_camilladsp_crossover_filter;
use super::write::write_camilladsp_pipeline_filter_step;
use super::write_mod::write_camilladsp_pipeline_mixer_step;
use super::write_mod::write_camilladsp_route_expand_mixer;
use super::write_mod::write_camilladsp_route_sum_mixer;
use super::write_mod::write_pipewire_chain_links;
use super::write_mod::write_pipewire_plugin_nodes;
use math_audio_iir_fir::Biquad;
use roomeq_model::{BassManagementRoutingGraph, DspGraph, MimoRoutingEntry, PluginConfigWrapper};
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as FmtWrite;
use std::path::Path;

/// Render one external artifact after applying the backend's conformance
/// checks. This function is path-free and performs no persistence.
pub fn render_dsp_graph(
    graph: &DspGraph,
    format: ExportFormat,
    sample_rate: f64,
) -> anyhow::Result<String> {
    graph.validate().map_err(anyhow::Error::msg)?;
    ensure_external_export_supported(graph, format)?;
    match format {
        ExportFormat::CamillaDsp => export_camilladsp(graph, sample_rate),
        ExportFormat::EqualizerApo => export_equalizer_apo(graph, sample_rate),
        ExportFormat::EasyEffects => super::easyeffects::render(graph, sample_rate),
        ExportFormat::Wavelet => export_wavelet(graph, sample_rate),
        ExportFormat::PipeWire => export_pipewire(graph, sample_rate),
        ExportFormat::RoonDsp => export_roon(graph),
        ExportFormat::Rew => export_rew(graph, sample_rate),
        ExportFormat::BiquadCoefficients => {
            export_normalized_biquad_coefficients(graph, sample_rate)
        }
        ExportFormat::RmeAdi2 => super::rme_adi2::export_rme_adi2_summary(graph, sample_rate),
        ExportFormat::RmeTotalMix => super::rme_totalmix::export_rme_totalmix_tmreq(graph, sample_rate),
    }
}

/// Build the complete external artifact package in memory. `resources` and
/// `occupied_names` are explicit adapter inputs; the export crate never
/// discovers or writes filesystem state.
pub fn build_export_package(
    graph: &DspGraph,
    format: ExportFormat,
    main_file_name: &Path,
    sample_rate: f64,
    resources: &[ConvolutionResource],
    occupied_names: &BTreeSet<String>,
    reusable_names: &HashMap<String, String>,
) -> anyhow::Result<ExportPackage> {
    super::package::validate_source_ledger(graph)?;
    if let Some(evidence) = graph
        .correction_decisions
        .as_ref()
        .and_then(|ledger| ledger.acceptance_evidence.as_ref())
    {
        anyhow::ensure!(
            sample_rate.is_finite()
                && sample_rate > 0.0
                && evidence
                    .payload
                    .get("sample_rate_hz")
                    .and_then(serde_json::Value::as_f64)
                    == Some(sample_rate),
            "export sample rate differs from acceptance diagnostics; regenerate the workflow at the requested rate"
        );
    }
    super::package::validate_final_convolution_identity(graph, resources)?;
    graph.validate().map_err(anyhow::Error::msg)?;
    let mut members = Vec::new();

    if matches!(format, ExportFormat::RoonDsp) {
        ensure_external_export_supported(graph, format)?;
        let archive =
            super::roon_convolver::build_roon_convolution_archive(graph, resources, sample_rate)?;
        let content = export_roon_manifest(graph, archive.as_ref().map(|(metadata, _)| metadata))?;
        members.push(ExportPackageMember::new(
            main_file_name,
            content.into_bytes(),
        )?);
        if let Some((_, bytes)) = archive {
            members.push(ExportPackageMember::new("room_eq_convolution.zip", bytes)?);
        }
        return ExportPackage::new(members);
    }

    if matches!(format, ExportFormat::RmeAdi2) {
        ensure_external_export_supported(graph, format)?;
        let syx_bytes = super::rme_adi2::export_rme_adi2_syx(
            graph,
            sample_rate,
            &sotf_audio_player_midi::profiles::rme_adi2::Adi2WriteTarget::Live {
                channel: sotf_audio_player_midi::profiles::rme_adi2::Adi2OutputChannel::LineOut,
            },
        )?;
        members.push(ExportPackageMember::new(main_file_name, syx_bytes)?);
        return ExportPackage::new(members);
    }

    if matches!(format, ExportFormat::RmeTotalMix) {
        ensure_external_export_supported(graph, format)?;
        let tm_members =
            super::rme_totalmix::build_rme_totalmix_members(graph, sample_rate, main_file_name)?;
        return ExportPackage::new(tm_members);
    }

    let export_graph = if export_format_preserves_convolution_paths(format) {
        let mut occupied_names = occupied_names.clone();
        if let Some(name) = main_file_name.to_str() {
            occupied_names.insert(name.to_string());
        }
        let (graph, sidecars) =
            package_convolution_sidecars(graph, resources, &occupied_names, reusable_names)?;
        members.extend(sidecars);
        graph
    } else {
        graph.clone()
    };
    let content = render_dsp_graph(&export_graph, format, sample_rate)?;
    members.push(ExportPackageMember::new(
        main_file_name,
        content.into_bytes(),
    )?);
    ExportPackage::new(members)
}

pub(super) fn export_format_preserves_convolution_paths(format: ExportFormat) -> bool {
    matches!(
        format,
        ExportFormat::CamillaDsp | ExportFormat::EqualizerApo | ExportFormat::PipeWire
    )
}

/// Export exact normalized coefficients using RoomEQ's canonical biquad
/// implementation and denominator sign convention.
pub(super) fn export_normalized_biquad_coefficients(
    output: &DspGraph,
    sample_rate: f64,
) -> anyhow::Result<String> {
    validate_serial_external_input(output, ExportFormat::BiquadCoefficients)?;
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        anyhow::bail!("BiquadCoefficients export requires a finite positive sample rate");
    }
    let nyquist = sample_rate / 2.0;
    let mut channels_json = Vec::new();
    for (channel_name, chain) in sorted_channels(output) {
        let filters = extract_eq_filters(&chain.plugins)?;
        let mut sections = Vec::with_capacity(filters.len());
        for (section_index, filter) in filters.iter().enumerate() {
            if filter.freq >= nyquist {
                anyhow::bail!(
                    "BiquadCoefficients export requires filter frequency {} Hz to be below Nyquist ({nyquist} Hz)",
                    filter.freq
                );
            }
            let filter_type = parse_biquad_filter_type(&filter.filter_type)?;
            let biquad = Biquad::new(
                filter_type,
                filter.freq,
                sample_rate,
                filter.q,
                filter.gain_db,
            );
            let (a1, a2, b0, b1, b2) = biquad.constants();
            anyhow::ensure!(
                [a1, a2, b0, b1, b2].into_iter().all(f64::is_finite),
                "BiquadCoefficients channel '{channel_name}' section {section_index} ({}) produced nonfinite coefficients at {sample_rate} Hz",
                filter.filter_type
            );
            sections.push(serde_json::json!({
                "section_index": section_index,
                "order": 2,
                "filter_type": filter.filter_type,
                "frequency_hz": filter.freq,
                "q": filter.q,
                "gain_db": filter.gain_db,
                "a0": 1.0,
                "a1": a1,
                "a2": a2,
                "b0": b0,
                "b1": b1,
                "b2": b2,
            }));
        }
        channels_json.push(serde_json::json!({
            "channel": channel_short_name(channel_name),
            "source_channel": channel_name,
            "preamp_gain_db": extract_gain_db(&chain.plugins)?,
            "delay_ms": extract_delay_ms(&chain.plugins)?.unwrap_or(0.0),
            "sections": sections,
        }));
    }

    Ok(serde_json::to_string_pretty(&serde_json::json!({
        "format": "roomeq_normalized_biquad_coefficients",
        "version": 1,
        "sample_rate_hz": sample_rate,
        "coefficient_convention": "H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)",
        "channels": channels_json,
    }))?)
}

pub(super) fn export_camilladsp(output: &DspGraph, sample_rate: f64) -> anyhow::Result<String> {
    validate_camilladsp_input(output, Some(sample_rate))?;
    if let Some(graph) = camilladsp_routing_graph(output)
        && !graph.routes.is_empty()
    {
        return export_camilladsp_routed(output, &graph, sample_rate);
    }
    if let Some(mimo) = output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.mimo_active_damping.as_ref())
        .filter(|mimo| mimo.enabled && !mimo.routes.is_empty())
    {
        return export_camilladsp_mimo(output, &mimo.routes, sample_rate);
    }

    let mut out = String::new();
    let mut manifest = ExportArtifactManifest::new(ExportFormat::CamillaDsp);
    writeln!(out, "# CamillaDSP configuration")?;
    writeln!(out, "# Generated by roomeq")?;
    writeln!(out)?;

    let channels = sorted_channels(output);
    let num_channels = channels.len();

    // Devices section
    writeln!(out, "devices:")?;
    writeln!(out, "  samplerate: {}", sample_rate as u32)?;
    writeln!(out, "  chunksize: 4096")?;
    writeln!(out, "  capture:")?;
    writeln!(out, "    type: Stdin")?;
    writeln!(out, "    channels: {num_channels}")?;
    writeln!(out, "    format: S32_LE")?;
    writeln!(out, "  playback:")?;
    writeln!(out, "    type: Stdout")?;
    writeln!(out, "    channels: {num_channels}")?;
    writeln!(out, "    format: S32_LE")?;
    writeln!(out)?;

    // Filters section
    writeln!(out, "filters:")?;

    let mut channel_filter_names = Vec::with_capacity(channels.len());
    let delay_report = super::delay::report(output, sample_rate);
    let padding = delay_report.serial_padding_samples;
    writeln!(
        out,
        "# roomeq_delay_realization: {}",
        serde_json::to_string(&delay_report)?
    )?;
    writeln!(out, "# roomeq_common_delay_padding_samples: {padding}")?;
    writeln!(
        out,
        "# roomeq_delay_usable_band_hz: 0..{}",
        delay_report.usable_band_upper_hz
    )?;
    for (ch_name, chain) in &channels {
        let prefix = normalize_export_identifier(ch_name);
        let filter_names = super::delay::write_stage(
            &mut out,
            &mut manifest,
            &prefix,
            &chain.plugins,
            sample_rate,
            padding,
        )?;
        channel_filter_names.push(filter_names);
    }
    writeln!(out)?;

    // Pipeline section
    writeln!(out, "pipeline:")?;

    for (i, ((ch_name, _), filter_names)) in
        channels.iter().zip(channel_filter_names.iter()).enumerate()
    {
        if !filter_names.is_empty() {
            write_camilladsp_pipeline_filter_step(
                &mut out,
                &mut manifest,
                i,
                num_channels,
                filter_names,
                &format!("channel '{ch_name}' pipeline"),
            )?;
        }
    }

    manifest.validate()?;
    Ok(out)
}

pub(super) fn export_camilladsp_routed(
    output: &DspGraph,
    graph: &BassManagementRoutingGraph,
    sample_rate: f64,
) -> anyhow::Result<String> {
    let resolved = camilladsp_physical_routing(output, graph)?;
    let graph = &resolved.graph;
    let mut out = String::new();
    let mut manifest = ExportArtifactManifest::new(ExportFormat::CamillaDsp);
    writeln!(out, "# CamillaDSP configuration")?;
    writeln!(out, "# Generated by roomeq")?;
    writeln!(out, "# Routed bass-management graph export")?;
    writeln!(out)?;

    let (input_channels, output_channels) = routed_channel_names(output, graph);
    let delay_report = super::delay::report_routed(&resolved, sample_rate);
    let pre_padding = delay_report.pre_route_padding_samples;
    let post_padding = delay_report.post_route_padding_samples;
    let route_padding = delay_report.route_padding_samples;
    writeln!(
        out,
        "# roomeq_delay_realization: {}",
        serde_json::to_string(&delay_report)?
    )?;
    writeln!(
        out,
        "# roomeq_common_delay_padding_samples: {}",
        pre_padding + route_padding + post_padding
    )?;
    writeln!(
        out,
        "# roomeq_delay_usable_band_hz: 0..{}",
        delay_report.usable_band_upper_hz
    )?;

    writeln!(out, "devices:")?;
    writeln!(out, "  samplerate: {}", sample_rate as u32)?;
    writeln!(out, "  chunksize: 4096")?;
    writeln!(out, "  capture:")?;
    writeln!(out, "    type: Stdin")?;
    writeln!(out, "    channels: {}", input_channels.len())?;
    writeln!(out, "    format: S32_LE")?;
    writeln!(out, "  playback:")?;
    writeln!(out, "    type: Stdout")?;
    writeln!(out, "    channels: {}", output_channels.len())?;
    writeln!(out, "    format: S32_LE")?;
    writeln!(out)?;

    writeln!(out, "filters:")?;
    let mut pre_route_filter_names = Vec::with_capacity(input_channels.len());
    for (channel_name, port) in input_channels.iter().zip(&resolved.physical.inputs) {
        let prefix = format!("pre_{}", normalize_export_identifier(channel_name));
        pre_route_filter_names.push(super::delay::write_stage(
            &mut out,
            &mut manifest,
            &prefix,
            &port.plugins,
            sample_rate,
            pre_padding,
        )?);
    }

    let mut route_filter_names = Vec::with_capacity(graph.routes.len());
    for (route_idx, route) in graph.routes.iter().enumerate() {
        let prefix = camilladsp_route_prefix(route_idx, route);
        let mut filter_names = Vec::new();
        if let Some(freq) = route.high_pass_hz.or(route.low_pass_hz) {
            let output = if route.high_pass_hz.is_some() {
                "high"
            } else {
                "low"
            };
            write_camilladsp_crossover_filter(
                &mut out,
                &mut manifest,
                &format!("{prefix}_crossover"),
                &route.crossover_type,
                freq,
                output,
            )?;
            filter_names.push(format!("{prefix}_crossover"));
        }
        if route.delay_ms != 0.0 || route_padding != 0 {
            super::delay::write_delay(
                &mut out,
                &mut manifest,
                &format!("{prefix}_delay"),
                route.delay_ms,
                sample_rate,
                route_padding,
            )?;
            filter_names.push(format!("{prefix}_delay"));
        }
        route_filter_names.push(filter_names);
    }

    let mut post_route_filter_names = Vec::with_capacity(output_channels.len());
    for (channel_name, plugins) in output_channels.iter().zip(&resolved.post_plugins) {
        let prefix = format!("post_{}", normalize_export_identifier(channel_name));
        post_route_filter_names.push(super::delay::write_stage(
            &mut out,
            &mut manifest,
            &prefix,
            plugins,
            sample_rate,
            post_padding,
        )?);
    }
    writeln!(out)?;

    writeln!(out, "mixers:")?;
    write_camilladsp_route_expand_mixer(&mut out, &mut manifest, graph, input_channels.len())?;
    write_camilladsp_route_sum_mixer(&mut out, &mut manifest, graph, output_channels.len())?;
    writeln!(out)?;

    writeln!(out, "pipeline:")?;
    for (input_idx, (channel_name, filter_names)) in input_channels
        .iter()
        .zip(pre_route_filter_names.iter())
        .enumerate()
    {
        if !filter_names.is_empty() {
            write_camilladsp_pipeline_filter_step(
                &mut out,
                &mut manifest,
                input_idx,
                input_channels.len(),
                filter_names,
                &format!("pre-route channel '{channel_name}' pipeline"),
            )?;
        }
    }
    write_camilladsp_pipeline_mixer_step(&mut out, &mut manifest, "roomeq_route_matrix")?;

    for (route_idx, filter_names) in route_filter_names.iter().enumerate() {
        if !filter_names.is_empty() {
            write_camilladsp_pipeline_filter_step(
                &mut out,
                &mut manifest,
                route_idx,
                graph.routes.len(),
                filter_names,
                &format!("route #{route_idx} pipeline"),
            )?;
        }
    }

    write_camilladsp_pipeline_mixer_step(&mut out, &mut manifest, "roomeq_route_sum")?;
    for (output_idx, (channel_name, filter_names)) in output_channels
        .iter()
        .zip(post_route_filter_names.iter())
        .enumerate()
    {
        if !filter_names.is_empty() {
            write_camilladsp_pipeline_filter_step(
                &mut out,
                &mut manifest,
                output_idx,
                output_channels.len(),
                filter_names,
                &format!("post-route channel '{channel_name}' pipeline"),
            )?;
        }
    }

    manifest.validate()?;
    Ok(out)
}

pub(super) fn export_wavelet(output: &DspGraph, sample_rate: f64) -> anyhow::Result<String> {
    validate_serial_external_input(output, ExportFormat::Wavelet)?;
    let highest_hz = WAVELET_BANDS[WAVELET_BANDS.len() - 1];
    let nyquist = sample_rate / 2.0;
    anyhow::ensure!(
        sample_rate.is_finite() && nyquist > f64::from(highest_hz),
        "Wavelet requires a finite playback sample rate with Nyquist above {highest_hz} Hz"
    );
    // The serial validator requires at least one channel and identical chains.
    let (_, chain) = sorted_channels(output)[0];
    let trim = extract_gain_db(&chain.plugins)?;
    let filters = extract_eq_filters(&chain.plugins)?;
    let flat_eq = filters.iter().all(|f| {
        matches!(f.filter_type.as_str(), "peak" | "lowshelf" | "highshelf") && f.gain_db == 0.0
    });
    anyhow::ensure!(
        trim == 0.0 || !flat_eq,
        "Wavelet normalizes imported profiles and cannot preserve a gain-only correction of {trim} dB"
    );
    let mut sections = Vec::with_capacity(filters.len());
    for filter in &filters {
        anyhow::ensure!(
            filter.freq < nyquist,
            "Wavelet filter frequency {} Hz must be below Nyquist at {sample_rate} Hz",
            filter.freq
        );
        let kind = parse_biquad_filter_type(&filter.filter_type)?;
        sections.push(Biquad::new(
            kind,
            filter.freq,
            sample_rate,
            filter.q,
            filter.gain_db,
        ));
    }
    let mut out = String::from("GraphicEQ:");
    for (i, hz) in WAVELET_BANDS.into_iter().enumerate() {
        let gain = sections
            .iter()
            .fold(trim, |sum, section| sum + section.log_result(f64::from(hz)));
        anyhow::ensure!(
            gain.is_finite(),
            "Wavelet correction at {hz} Hz must be finite"
        );
        if i > 0 {
            write!(out, ";")?;
        }
        write!(out, " {hz} {gain:.1}")?;
    }
    writeln!(out)?;
    Ok(out)
}

pub(super) fn export_pipewire(output: &DspGraph, sample_rate: f64) -> anyhow::Result<String> {
    validate_pipewire_input(output, Some(sample_rate))?;
    if let Some(graph) = camilladsp_routing_graph(output)
        && !graph.routes.is_empty()
    {
        return export_pipewire_routed(output, &graph, sample_rate);
    }
    if let Some(mimo) = output
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.mimo_active_damping.as_ref())
        .filter(|mimo| mimo.enabled && !mimo.routes.is_empty())
    {
        return export_pipewire_mimo(output, &mimo.routes, sample_rate);
    }
    let mut out = String::new();
    writeln!(out, "# PipeWire filter-chain configuration")?;
    writeln!(out, "# Generated by roomeq")?;
    writeln!(out)?;
    writeln!(out, "context.modules = [")?;
    writeln!(out, "  {{ name = libpipewire-module-filter-chain")?;
    writeln!(out, "    args = {{")?;

    let channels = sorted_channels(output);
    let num_channels = channels.len();

    // Build channel position list
    let positions: Vec<&str> = channels
        .iter()
        .map(|(name, _)| channel_short_name(name))
        .collect();
    let positions_str = positions
        .iter()
        .map(|p| {
            format!(
                "\"{}\"",
                pipewire_channel_position(p).expect("validated PipeWire position")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");

    // Nodes
    writeln!(out, "      filter.graph = {{")?;
    writeln!(out, "        nodes = [")?;

    // (node name, input port, output port), grouped per channel.
    let mut all_nodes: Vec<Vec<(String, &'static str, &'static str)>> = Vec::new();

    for (ch_idx, (ch_name, chain)) in channels.iter().enumerate() {
        let ch_prefix = format!("ch{}_{}", ch_idx, ch_name.replace(' ', "_"));
        let mut node_names = write_pipewire_plugin_nodes(&mut out, &ch_prefix, &chain.plugins)?;
        if node_names.is_empty() {
            let node_name = format!("{ch_prefix}_passthrough");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = copy }}"
            )?;
            node_names.push((node_name, "In", "Out"));
        }

        all_nodes.push(node_names);
    }

    writeln!(out, "        ]")?;

    // Links: chain nodes sequentially per channel
    writeln!(out, "        links = [")?;
    for nodes in &all_nodes {
        for pair in nodes.windows(2) {
            writeln!(
                out,
                "          {{ output = \"{}:{}\"  input = \"{}:{}\" }}",
                pair[0].0, pair[0].2, pair[1].0, pair[1].1
            )?;
        }
    }
    writeln!(out, "        ]")?;

    // Inputs/outputs
    writeln!(out, "        inputs  = [")?;
    for nodes in &all_nodes {
        let (name, input, _) = nodes.first().expect("each channel has a processing node");
        writeln!(out, "          \"{name}:{input}\"")?;
    }
    writeln!(out, "        ]")?;

    writeln!(out, "        outputs = [")?;
    for nodes in &all_nodes {
        let (name, _, output) = nodes.last().expect("each channel has a processing node");
        writeln!(out, "          \"{name}:{output}\"")?;
    }
    writeln!(out, "        ]")?;

    writeln!(out, "      }}")?; // filter.graph

    // Capture/playback props
    writeln!(out, "      capture.props = {{")?;
    writeln!(out, "        node.name = \"roomeq_filter_input\"")?;
    writeln!(out, "        media.class = \"Audio/Sink\"")?;
    writeln!(out, "        audio.channels = {num_channels}")?;
    writeln!(out, "        audio.position = [ {positions_str} ]")?;
    writeln!(out, "      }}")?;
    writeln!(out, "      playback.props = {{")?;
    writeln!(out, "        node.name = \"roomeq_filter_output\"")?;
    writeln!(out, "        node.passive = true")?;
    writeln!(out, "        stream.dont-remix = true")?;
    writeln!(out, "        audio.channels = {num_channels}")?;
    writeln!(out, "        audio.position = [ {positions_str} ]")?;
    writeln!(out, "      }}")?;

    writeln!(out, "    }}")?; // args
    writeln!(out, "  }}")?; // module
    writeln!(out, "]")?;

    Ok(out)
}

/// Routed bass-management export as a PipeWire filter-chain graph.
///
/// Mirrors the CamillaDSP routed topology: per-input pre-route
/// stages fan out to per-route crossover+delay chains, which sum
/// (with route gains) into per-output post-route stages. Delay
/// alignment follows the same stage padding as CamillaDSP, rounded
/// to whole samples: PipeWire's delay node is a plain sample delay,
/// so fractional alignment is approximate beyond one sample where
/// CamillaDSP realizes it with an FIR.
pub(super) fn export_pipewire_routed(
    output: &DspGraph,
    graph: &BassManagementRoutingGraph,
    sample_rate: f64,
) -> anyhow::Result<String> {
    let resolved = camilladsp_physical_routing(output, graph)?;
    let graph = &resolved.graph;
    let (input_channels, output_channels) = routed_channel_names(output, graph);
    let delay_report = super::delay::report_routed(&resolved, sample_rate);
    let pre_padding = delay_report.pre_route_padding_samples;
    let route_padding = delay_report.route_padding_samples;
    let post_padding = delay_report.post_route_padding_samples;

    let mut out = String::new();
    writeln!(out, "# PipeWire filter-chain configuration")?;
    writeln!(out, "# Generated by roomeq")?;
    writeln!(out, "# Routed bass-management graph export")?;
    writeln!(
        out,
        "# roomeq_delay_padding_samples: pre={pre_padding} route={route_padding} post={post_padding}"
    )?;
    writeln!(out)?;
    writeln!(out, "context.modules = [")?;
    writeln!(out, "  {{ name = libpipewire-module-filter-chain")?;
    writeln!(out, "    args = {{")?;
    writeln!(out, "      filter.graph = {{")?;
    writeln!(out, "        nodes = [")?;

    // Pre-route stages, one chain per physical input. Track each
    // rendered chain's nodes for intra-chain links plus its ends.
    let mut pre_ends: Vec<Option<PipeWireChainEnds>> = Vec::new();
    let mut pre_nodes: Vec<Vec<(String, &'static str, &'static str)>> = Vec::new();
    for (channel_name, port) in input_channels.iter().zip(&resolved.physical.inputs) {
        let prefix = format!("pre_{}", normalize_export_identifier(channel_name));
        let mut nodes = write_pipewire_plugin_nodes(&mut out, &prefix, &port.plugins)?;
        if pre_padding > 0 {
            let delay_seconds = pre_padding as f64 / sample_rate;
            let node_name = format!("{prefix}_pad_delay");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = delay  config = {{ \"max-delay\" = {delay_seconds:.9} }}  control = {{ \"Delay (s)\" = {delay_seconds:.9} }} }}"
            )?;
            nodes.push((node_name, "In", "Out"));
        }
        if nodes.is_empty() {
            let node_name = format!("{prefix}_passthrough");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = copy }}"
            )?;
            nodes.push((node_name, "In", "Out"));
        }
        pre_ends.push(Some(PipeWireChainEnds {
            input: format!("{}:{}", nodes[0].0, nodes[0].1),
            output: format!("{}:{}", nodes[nodes.len() - 1].0, nodes[nodes.len() - 1].2),
        }));
        pre_nodes.push(nodes);
    }

    // Route chains: crossover sections, then delay (route delay plus
    // the stage alignment padding, both as one delay node).
    let mut route_ends: Vec<Option<PipeWireChainEnds>> = Vec::new();
    let mut route_nodes: Vec<Vec<(String, &'static str, &'static str)>> = Vec::new();
    for (route_idx, route) in graph.routes.iter().enumerate() {
        let prefix = format!(
            "route_{}_{}_to_{}",
            route_idx,
            normalize_export_identifier(&route.source_channel),
            normalize_export_identifier(&route.destination)
        );
        let mut nodes: Vec<(String, &'static str, &'static str)> = Vec::new();
        if let Some(freq) = route.high_pass_hz.or(route.low_pass_hz) {
            nodes = super::pipewire::write_crossover_nodes(
                &mut out,
                &format!("{prefix}_xo"),
                &route.crossover_type,
                route.high_pass_hz.is_some(),
                freq,
            )?;
        }
        let route_delay_seconds = route.delay_ms / 1000.0 + route_padding as f64 / sample_rate;
        if route_delay_seconds > 0.0 {
            let node_name = format!("{prefix}_delay");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = delay  config = {{ \"max-delay\" = {route_delay_seconds:.9} }}  control = {{ \"Delay (s)\" = {route_delay_seconds:.9} }} }}"
            )?;
            nodes.push((node_name, "In", "Out"));
        }
        route_ends.push(if nodes.is_empty() {
            None
        } else {
            Some(PipeWireChainEnds {
                input: format!("{}:{}", nodes[0].0, nodes[0].1),
                output: format!("{}:{}", nodes[nodes.len() - 1].0, nodes[nodes.len() - 1].2),
            })
        });
        route_nodes.push(nodes);
    }

    // Post-route stages, one chain per physical output.
    let mut post_ends: Vec<Option<PipeWireChainEnds>> = Vec::new();
    let mut post_nodes: Vec<Vec<(String, &'static str, &'static str)>> = Vec::new();
    for (channel_name, plugins) in output_channels.iter().zip(&resolved.post_plugins) {
        let prefix = format!("post_{}", normalize_export_identifier(channel_name));
        let mut nodes = write_pipewire_plugin_nodes(&mut out, &prefix, plugins)?;
        if post_padding > 0 {
            let delay_seconds = post_padding as f64 / sample_rate;
            let node_name = format!("{prefix}_pad_delay");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = delay  config = {{ \"max-delay\" = {delay_seconds:.9} }}  control = {{ \"Delay (s)\" = {delay_seconds:.9} }} }}"
            )?;
            nodes.push((node_name, "In", "Out"));
        }
        if nodes.is_empty() {
            let node_name = format!("{prefix}_passthrough");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = copy }}"
            )?;
            nodes.push((node_name, "In", "Out"));
        }
        post_ends.push(Some(PipeWireChainEnds {
            input: format!("{}:{}", nodes[0].0, nodes[0].1),
            output: format!("{}:{}", nodes[nodes.len() - 1].0, nodes[nodes.len() - 1].2),
        }));
        post_nodes.push(nodes);
    }

    // Sum mixers: one per output that needs gain/polarity or has
    // more than one incoming route. Others link straight through.
    let mut sum_inputs: Vec<Vec<(usize, f64)>> = vec![Vec::new(); output_channels.len()];
    for (route_idx, route) in graph.routes.iter().enumerate() {
        let gain = route.gain_linear * if route.polarity_inverted { -1.0 } else { 1.0 };
        sum_inputs[route.destination_index].push((route_idx, gain));
    }
    let mut sum_ends: Vec<Option<String>> = Vec::new();
    for (dest_idx, incoming) in sum_inputs.iter().enumerate() {
        let needs_mixer = incoming.len() > 1
            || incoming
                .first()
                .is_some_and(|(_, gain)| (*gain - 1.0).abs() > 1e-12);
        if needs_mixer {
            let node_name = format!(
                "sum_{}",
                normalize_export_identifier(&output_channels[dest_idx])
            );
            let controls = incoming
                .iter()
                .enumerate()
                .map(|(i, (_, gain))| format!("\"Gain {}\" = {gain:.12}", i + 1))
                .collect::<Vec<_>>()
                .join("  ");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = mixer  control = {{ {controls} }} }}"
            )?;
            sum_ends.push(Some(node_name));
        } else {
            sum_ends.push(None);
        }
    }
    writeln!(out, "        ]")?;

    // Links: intra-chain, fan-out, route chains, summing, post chains.
    writeln!(out, "        links = [")?;
    for nodes in pre_nodes
        .iter()
        .chain(route_nodes.iter())
        .chain(post_nodes.iter())
    {
        let mut chain_links = String::new();
        write_pipewire_chain_links(&mut chain_links, nodes)?;
        out.push_str(&chain_links);
    }
    for (route_idx, route) in graph.routes.iter().enumerate() {
        let source = &pre_ends[route.source_index]
            .as_ref()
            .expect("pre chain always has a passthrough")
            .output;
        let route_in = route_ends[route_idx]
            .as_ref()
            .map(|ends| ends.input.clone());
        let dest = route.destination_index;
        let sum_or_post = match &sum_ends[dest] {
            Some(mixer) => {
                let position = sum_inputs[dest]
                    .iter()
                    .position(|(idx, _)| *idx == route_idx)
                    .expect("route listed in its destination sum");
                format!("{mixer}:In {}", position + 1)
            }
            None => post_ends[dest]
                .as_ref()
                .expect("post chain always has a passthrough")
                .input
                .clone(),
        };
        match route_in {
            Some(route_in) => {
                writeln!(
                    out,
                    "          {{ output = \"{source}\"  input = \"{route_in}\" }}"
                )?;
                let route_out = route_ends[route_idx]
                    .as_ref()
                    .expect("route chain present when input exists")
                    .output
                    .clone();
                writeln!(
                    out,
                    "          {{ output = \"{route_out}\"  input = \"{sum_or_post}\" }}"
                )?;
            }
            None => {
                writeln!(
                    out,
                    "          {{ output = \"{source}\"  input = \"{sum_or_post}\" }}"
                )?;
            }
        }
    }
    for (dest_idx, mixer) in sum_ends.iter().enumerate() {
        if let Some(mixer) = mixer {
            let post_in = &post_ends[dest_idx]
                .as_ref()
                .expect("post chain always has a passthrough")
                .input;
            writeln!(
                out,
                "          {{ output = \"{mixer}:Out\"  input = \"{post_in}\" }}"
            )?;
        }
    }
    writeln!(out, "        ]")?;

    let input_positions: Vec<String> = input_channels
        .iter()
        .map(|name| {
            format!(
                "\"{}\"",
                pipewire_channel_position(channel_short_name(name))
                    .expect("validated PipeWire position")
            )
        })
        .collect();
    let output_positions: Vec<String> = output_channels
        .iter()
        .map(|name| {
            format!(
                "\"{}\"",
                pipewire_channel_position(channel_short_name(name))
                    .expect("validated PipeWire position")
            )
        })
        .collect();

    writeln!(out, "        inputs  = [")?;
    for ends in pre_ends.iter().flatten() {
        writeln!(out, "          \"{}\"", ends.input)?;
    }
    writeln!(out, "        ]")?;
    writeln!(out, "        outputs = [")?;
    for ends in post_ends.iter().flatten() {
        writeln!(out, "          \"{}\"", ends.output)?;
    }
    writeln!(out, "        ]")?;
    writeln!(out, "      }}")?;

    writeln!(out, "      capture.props = {{")?;
    writeln!(out, "        node.name = \"roomeq_filter_input\"")?;
    writeln!(out, "        media.class = \"Audio/Sink\"")?;
    writeln!(out, "        audio.channels = {}", input_channels.len())?;
    writeln!(
        out,
        "        audio.position = [ {} ]",
        input_positions.join(", ")
    )?;
    writeln!(out, "      }}")?;
    writeln!(out, "      playback.props = {{")?;
    writeln!(out, "        node.name = \"roomeq_filter_output\"")?;
    writeln!(out, "        node.passive = true")?;
    writeln!(out, "        stream.dont-remix = true")?;
    writeln!(out, "        audio.channels = {}", output_channels.len())?;
    writeln!(
        out,
        "        audio.position = [ {} ]",
        output_positions.join(", ")
    )?;
    writeln!(out, "      }}")?;

    writeln!(out, "    }}")?;
    writeln!(out, "  }}")?;
    writeln!(out, "]")?;

    Ok(out)
}

/// Export a DSP chain as a Roon DSP Engine preset.
///
/// Roon's DSP Engine supports per-channel parametric EQ (up to 20 bands),
/// headroom management (preamp gain), and convolution (WAV files).
/// The output is a JSON object with per-channel sections that can be
/// referenced when configuring Roon's DSP Engine manually.
pub(super) fn export_roon(output: &DspGraph) -> anyhow::Result<String> {
    export_roon_manifest(output, None)
}

pub(super) fn export_roon_manifest(
    output: &DspGraph,
    convolution_archive: Option<&super::roon_convolver::RoonConvolutionArchive>,
) -> anyhow::Result<String> {
    validate_serial_external_input(output, ExportFormat::RoonDsp)?;
    let channels = sorted_channels(output);

    let mut roon = serde_json::Map::new();
    roon.insert(
        "_comment".to_string(),
        serde_json::json!(
            "Versioned manual Roon MUSE setup manifest generated by roomeq; this JSON is not an importable Roon preset"
        ),
    );
    roon.insert("manifest_version".to_string(), serde_json::json!(1));
    roon.insert(
        "artifact_type".to_string(),
        serde_json::json!("roon_manual_iir_setup"),
    );
    roon.insert("importable_preset".to_string(), serde_json::json!(false));
    if let Some(archive) = convolution_archive {
        roon.insert(
            "convolution_archive".to_string(),
            serde_json::json!({
                "file": "room_eq_convolution.zip",
                "format": "roon_convolver_zip",
                "sample_rate_hz": archive.sample_rate,
                "channel_count": archive.channel_count,
                "wave_channel_mask_hex": archive.channel_mask_hex,
                "config": archive.config_name,
            }),
        );
    }

    let mut channel_configs = serde_json::Map::new();

    for (ch_name, chain) in &channels {
        let all_plugins: Vec<PluginConfigWrapper> =
            collect_all_plugins(chain).into_iter().cloned().collect();

        let mut ch = serde_json::Map::new();
        let mut operations = Vec::new();

        // Headroom / preamp gain
        let gain = extract_gain_db(&all_plugins)?;
        if gain.abs() > 0.01 {
            ch.insert("headroom_gain_db".to_string(), serde_json::json!(gain));
            operations.push(serde_json::json!({
                "type": "Volume",
                "gain_db": gain,
            }));
        }

        // Delay (Roon doesn't have a per-channel delay in PEQ, but we include it
        // so the user knows what value to set in Speaker Setup > Distance)
        if let Some(delay_ms) = extract_delay_ms(&all_plugins)? {
            ch.insert("delay_ms".to_string(), serde_json::json!(delay_ms));
            operations.push(serde_json::json!({
                "type": "Delay",
                "delay_ms": delay_ms,
            }));
        }

        // Parametric EQ bands (max 20 per Roon endpoint)
        let filters = extract_eq_filters(&all_plugins)?;
        let mut bands = Vec::new();
        for f in filters.iter().take(20) {
            let mut band = serde_json::Map::new();
            band.insert(
                "type".to_string(),
                serde_json::json!(roon_filter_type(&f.filter_type)?),
            );
            band.insert("frequency".to_string(), serde_json::json!(f.freq));
            band.insert("gain".to_string(), serde_json::json!(f.gain_db));
            band.insert("q".to_string(), serde_json::json!(f.q));
            band.insert("enabled".to_string(), serde_json::json!(true));
            bands.push(serde_json::Value::Object(band));
        }
        if !bands.is_empty() {
            ch.insert(
                "parametric_eq".to_string(),
                serde_json::json!({
                    "bands": bands,
                    "is_enabled": true
                }),
            );
            operations.push(serde_json::json!({
                "type": "Parametric EQ",
                "bands": bands,
            }));
        }

        // Convolution IR files
        let conv_paths = extract_convolution_paths(&all_plugins);
        if !conv_paths.is_empty() {
            ch.insert(
                "convolution".to_string(),
                serde_json::json!({
                    "ir_files": conv_paths,
                    "is_enabled": true
                }),
            );
        }

        ch.insert(
            "procedural_eq".to_string(),
            serde_json::json!({ "operations": operations }),
        );

        channel_configs.insert(ch_name.to_string(), serde_json::Value::Object(ch));
    }

    roon.insert(
        "channels".to_string(),
        serde_json::Value::Object(channel_configs),
    );

    Ok(serde_json::to_string_pretty(&serde_json::Value::Object(
        roon,
    ))?)
}

/// Export a coherent 20–150 Hz MIMO active-damping graph to CamillaDSP (§5.1).
///
/// Realizes an expand mixer (`roomeq_mimo_expand`) fanning out logical inputs
/// to per-route `Conv` WAV sidecars, a summing mixer (`roomeq_mimo_sum`)
/// combining primary and support waves onto physical outputs, and per-output
/// post-processing plugin chains.
pub(super) fn export_camilladsp_mimo(
    output: &DspGraph,
    routes: &[MimoRoutingEntry],
    sample_rate: f64,
) -> anyhow::Result<String> {
    let mut out = String::new();
    let mut manifest = ExportArtifactManifest::new(ExportFormat::CamillaDsp);
    writeln!(out, "# CamillaDSP configuration")?;
    writeln!(out, "# Generated by roomeq")?;
    writeln!(out, "# Coherent MIMO active room damping graph export")?;
    writeln!(out)?;

    let channels = sorted_channels(output);
    let num_channels = channels.len();
    let index_by_name: HashMap<&str, usize> = channels
        .iter()
        .enumerate()
        .map(|(i, (name, _))| (name.as_str(), i))
        .collect();

    let delay_report = super::delay::report(output, sample_rate);
    let padding = delay_report.serial_padding_samples;
    writeln!(
        out,
        "# roomeq_delay_realization: {}",
        serde_json::to_string(&delay_report)?
    )?;
    writeln!(out, "# roomeq_common_delay_padding_samples: {padding}")?;
    writeln!(
        out,
        "# roomeq_delay_usable_band_hz: 0..{}",
        delay_report.usable_band_upper_hz
    )?;

    writeln!(out, "devices:")?;
    writeln!(out, "  samplerate: {}", sample_rate as u32)?;
    writeln!(out, "  chunksize: 4096")?;
    writeln!(out, "  capture:")?;
    writeln!(out, "    type: Stdin")?;
    writeln!(out, "    channels: {num_channels}")?;
    writeln!(out, "    format: S32_LE")?;
    writeln!(out, "  playback:")?;
    writeln!(out, "    type: Stdout")?;
    writeln!(out, "    channels: {num_channels}")?;
    writeln!(out, "    format: S32_LE")?;
    writeln!(out)?;

    // Build MIMO legs: all explicit MIMO FIR routes, plus unity passthrough legs
    // for any physical channel that lacks an explicit diagonal self-route (`ch -> ch`),
    // even if it receives off-diagonal cross-channel support routes (e.g. `FL -> LFE`).
    let mut leg_sources: Vec<usize> = Vec::new();
    let mut leg_dests: Vec<usize> = Vec::new();
    let mut leg_conv_names: Vec<Option<String>> = Vec::new();
    let mut has_self_route = vec![false; num_channels];

    writeln!(out, "filters:")?;
    for (route_idx, route) in routes.iter().enumerate() {
        let src_idx = index_by_name[route.input_channel.as_str()];
        let dst_idx = index_by_name[route.output_channel.as_str()];
        let wav_path = route
            .fir_wav_path
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("MIMO route #{route_idx} is missing fir_wav_path"))?;
        let conv_name = format!(
            "mimo_route_{route_idx}_{}_to_{}_conv",
            normalize_export_identifier(&route.input_channel),
            normalize_export_identifier(&route.output_channel)
        );
        manifest.define_node(ExportNodeKind::Processor, &conv_name)?;
        writeln!(out, "  {conv_name}:")?;
        writeln!(out, "    type: Conv")?;
        writeln!(out, "    parameters:")?;
        writeln!(out, "      type: Wav")?;
        writeln!(out, "      filename: {}", serde_json::to_string(wav_path)?)?;

        leg_sources.push(src_idx);
        leg_dests.push(dst_idx);
        leg_conv_names.push(Some(conv_name));
        if src_idx == dst_idx {
            has_self_route[dst_idx] = true;
        }
    }

    for (ch_idx, has_self) in has_self_route.iter().copied().enumerate() {
        if !has_self {
            leg_sources.push(ch_idx);
            leg_dests.push(ch_idx);
            leg_conv_names.push(None);
        }
    }
    let total_legs = leg_sources.len();

    let mut post_filter_names = Vec::with_capacity(num_channels);
    for (ch_name, chain) in &channels {
        let prefix = format!("post_{}", normalize_export_identifier(ch_name));
        post_filter_names.push(super::delay::write_stage(
            &mut out,
            &mut manifest,
            &prefix,
            &chain.plugins,
            sample_rate,
            padding,
        )?);
    }
    writeln!(out)?;

    writeln!(out, "mixers:")?;
    manifest.define_node(ExportNodeKind::Router, "roomeq_mimo_expand")?;
    writeln!(out, "  roomeq_mimo_expand:")?;
    writeln!(out, "    channels:")?;
    writeln!(out, "      in: {num_channels}")?;
    writeln!(out, "      out: {total_legs}")?;
    writeln!(out, "    mapping:")?;
    for (leg_idx, &src_idx) in leg_sources.iter().enumerate() {
        writeln!(out, "    - dest: {leg_idx}")?;
        writeln!(out, "      mute: false")?;
        writeln!(out, "      sources:")?;
        writeln!(out, "      - channel: {src_idx}")?;
        writeln!(out, "        gain: 0")?;
        writeln!(out, "        inverted: false")?;
        writeln!(out, "        mute: false")?;
        writeln!(out, "        scale: dB")?;
    }

    manifest.define_node(ExportNodeKind::Router, "roomeq_mimo_sum")?;
    writeln!(out, "  roomeq_mimo_sum:")?;
    writeln!(out, "    channels:")?;
    writeln!(out, "      in: {total_legs}")?;
    writeln!(out, "      out: {num_channels}")?;
    writeln!(out, "    mapping:")?;
    for dest_idx in 0..num_channels {
        writeln!(out, "    - dest: {dest_idx}")?;
        writeln!(out, "      mute: false")?;
        writeln!(out, "      sources:")?;
        for (leg_idx, &leg_dst) in leg_dests.iter().enumerate() {
            if leg_dst == dest_idx {
                writeln!(out, "      - channel: {leg_idx}")?;
                writeln!(out, "        gain: 0")?;
                writeln!(out, "        inverted: false")?;
                writeln!(out, "        mute: false")?;
                writeln!(out, "        scale: dB")?;
            }
        }
    }
    writeln!(out)?;

    writeln!(out, "pipeline:")?;
    write_camilladsp_pipeline_mixer_step(&mut out, &mut manifest, "roomeq_mimo_expand")?;
    for (leg_idx, conv_opt) in leg_conv_names.iter().enumerate() {
        if let Some(conv_name) = conv_opt {
            write_camilladsp_pipeline_filter_step(
                &mut out,
                &mut manifest,
                leg_idx,
                total_legs,
                std::slice::from_ref(conv_name),
                &format!("MIMO route #{leg_idx} convolver"),
            )?;
        }
    }
    write_camilladsp_pipeline_mixer_step(&mut out, &mut manifest, "roomeq_mimo_sum")?;
    for (out_idx, ((ch_name, _), filter_names)) in
        channels.iter().zip(post_filter_names.iter()).enumerate()
    {
        if !filter_names.is_empty() {
            write_camilladsp_pipeline_filter_step(
                &mut out,
                &mut manifest,
                out_idx,
                num_channels,
                filter_names,
                &format!("post-MIMO channel '{ch_name}' pipeline"),
            )?;
        }
    }

    manifest.validate()?;
    Ok(out)
}

/// Export a coherent 20–150 Hz MIMO active-damping graph to PipeWire (§5.1).
pub(super) fn export_pipewire_mimo(
    output: &DspGraph,
    routes: &[MimoRoutingEntry],
    _sample_rate: f64,
) -> anyhow::Result<String> {
    let channels = sorted_channels(output);
    let num_channels = channels.len();
    let index_by_name: HashMap<&str, usize> = channels
        .iter()
        .enumerate()
        .map(|(i, (name, _))| (name.as_str(), i))
        .collect();

    let positions_str = channels
        .iter()
        .map(|(name, _)| {
            format!(
                "\"{}\"",
                pipewire_channel_position(channel_short_name(name))
                    .expect("validated PipeWire position")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");

    let mut out = String::new();
    writeln!(out, "# PipeWire filter-chain configuration")?;
    writeln!(out, "# Generated by roomeq")?;
    writeln!(out, "# Coherent MIMO active room damping graph export")?;
    writeln!(out)?;
    writeln!(out, "context.modules = [")?;
    writeln!(out, "  {{ name = libpipewire-module-filter-chain")?;
    writeln!(out, "    args = {{")?;
    writeln!(out, "      filter.graph = {{")?;
    writeln!(out, "        nodes = [")?;

    // Per-input fan-out copy nodes.
    let mut input_nodes = Vec::with_capacity(num_channels);
    for (ch_idx, (ch_name, _)) in channels.iter().enumerate() {
        let node_name = format!("in_{ch_idx}_{}", normalize_export_identifier(ch_name));
        writeln!(
            out,
            "          {{ type = builtin  name = \"{node_name}\"  label = copy }}"
        )?;
        input_nodes.push(node_name);
    }

    // Per-route MIMO FIR convolver nodes.
    let mut route_conv_nodes = Vec::with_capacity(routes.len());
    let mut incoming_by_dest: Vec<Vec<String>> = vec![Vec::new(); num_channels];
    let mut has_self_route = vec![false; num_channels];
    for (route_idx, route) in routes.iter().enumerate() {
        let src_idx = index_by_name[route.input_channel.as_str()];
        let dst_idx = index_by_name[route.output_channel.as_str()];
        let wav_path = route
            .fir_wav_path
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("MIMO route #{route_idx} is missing fir_wav_path"))?;
        let node_name = format!(
            "mimo_route_{route_idx}_{}_to_{}",
            normalize_export_identifier(&route.input_channel),
            normalize_export_identifier(&route.output_channel)
        );
        writeln!(
            out,
            "          {{ type = builtin  name = \"{node_name}\"  label = convolver  config = {{ filename = {} }} }}",
            serde_json::to_string(wav_path)?
        )?;
        incoming_by_dest[dst_idx].push(format!("{node_name}:Out"));
        route_conv_nodes.push((src_idx, node_name));
        if src_idx == dst_idx {
            has_self_route[dst_idx] = true;
        }
    }
    // Any channel without an explicit diagonal self-route (`ch -> ch`) retains its
    // unity passthrough leg from its input copy node, summed with any support routes.
    for (ch_idx, incoming) in incoming_by_dest.iter_mut().enumerate() {
        if !has_self_route[ch_idx] {
            incoming.push(format!("{}:Out", input_nodes[ch_idx]));
        }
    }

    // Per-output summing mixer nodes when >1 route feeds a physical output.
    let mut sum_nodes: Vec<Option<String>> = Vec::with_capacity(num_channels);
    for (dst_idx, incoming) in incoming_by_dest.iter().enumerate() {
        if incoming.len() > 1 {
            let node_name = format!(
                "mimo_sum_{}",
                normalize_export_identifier(channels[dst_idx].0)
            );
            let controls = (0..incoming.len())
                .map(|i| format!("\"Gain {}\" = 1.000000000000", i + 1))
                .collect::<Vec<_>>()
                .join("  ");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = mixer  control = {{ {controls} }} }}"
            )?;
            sum_nodes.push(Some(node_name));
        } else {
            sum_nodes.push(None);
        }
    }

    // Per-output post-stage plugin chains.
    let mut post_nodes: Vec<Vec<(String, &'static str, &'static str)>> =
        Vec::with_capacity(num_channels);
    let mut post_ends: Vec<PipeWireChainEnds> = Vec::with_capacity(num_channels);
    for (ch_idx, (ch_name, chain)) in channels.iter().enumerate() {
        let prefix = format!("post_{ch_idx}_{}", normalize_export_identifier(ch_name));
        let mut nodes = write_pipewire_plugin_nodes(&mut out, &prefix, &chain.plugins)?;
        if nodes.is_empty() {
            let node_name = format!("{prefix}_passthrough");
            writeln!(
                out,
                "          {{ type = builtin  name = \"{node_name}\"  label = copy }}"
            )?;
            nodes.push((node_name, "In", "Out"));
        }
        post_ends.push(PipeWireChainEnds {
            input: format!("{}:{}", nodes[0].0, nodes[0].1),
            output: format!("{}:{}", nodes[nodes.len() - 1].0, nodes[nodes.len() - 1].2),
        });
        post_nodes.push(nodes);
    }
    writeln!(out, "        ]")?;

    writeln!(out, "        links = [")?;
    for nodes in &post_nodes {
        let mut chain_links = String::new();
        write_pipewire_chain_links(&mut chain_links, nodes)?;
        out.push_str(&chain_links);
    }
    for (src_idx, conv_node) in &route_conv_nodes {
        writeln!(
            out,
            "          {{ output = \"{}:Out\"  input = \"{conv_node}:In\" }}",
            input_nodes[*src_idx]
        )?;
    }
    for (dst_idx, incoming) in incoming_by_dest.iter().enumerate() {
        if let Some(ref sum_node) = sum_nodes[dst_idx] {
            for (port_idx, src_port) in incoming.iter().enumerate() {
                writeln!(
                    out,
                    "          {{ output = \"{src_port}\"  input = \"{sum_node}:In {}\" }}",
                    port_idx + 1
                )?;
            }
            writeln!(
                out,
                "          {{ output = \"{sum_node}:Out\"  input = \"{}\" }}",
                post_ends[dst_idx].input
            )?;
        } else {
            writeln!(
                out,
                "          {{ output = \"{}\"  input = \"{}\" }}",
                incoming[0], post_ends[dst_idx].input
            )?;
        }
    }
    writeln!(out, "        ]")?;

    writeln!(out, "        inputs  = [")?;
    for node_name in &input_nodes {
        writeln!(out, "          \"{node_name}:In\"")?;
    }
    writeln!(out, "        ]")?;
    writeln!(out, "        outputs = [")?;
    for ends in &post_ends {
        writeln!(out, "          \"{}\"", ends.output)?;
    }
    writeln!(out, "        ]")?;
    writeln!(out, "      }}")?;

    writeln!(out, "      capture.props = {{")?;
    writeln!(out, "        node.name = \"roomeq_filter_input\"")?;
    writeln!(out, "        media.class = \"Audio/Sink\"")?;
    writeln!(out, "        audio.channels = {num_channels}")?;
    writeln!(out, "        audio.position = [ {positions_str} ]")?;
    writeln!(out, "      }}")?;
    writeln!(out, "      playback.props = {{")?;
    writeln!(out, "        node.name = \"roomeq_filter_output\"")?;
    writeln!(out, "        node.passive = true")?;
    writeln!(out, "        stream.dont-remix = true")?;
    writeln!(out, "        audio.channels = {num_channels}")?;
    writeln!(out, "        audio.position = [ {positions_str} ]")?;
    writeln!(out, "      }}")?;

    writeln!(out, "    }}")?;
    writeln!(out, "  }}")?;
    writeln!(out, "]")?;
    Ok(out)
}

#[cfg(test)]
mod mimo_export_tests {
    use super::*;
    use roomeq_engine::output::create_dsp_chain_output;
    use roomeq_model::{MimoActiveDampingReport, MimoRoutingEntry, OptimizationMetadata};
    use std::sync::Arc;

    fn sample_mimo_dsp_graph() -> DspGraph {
        let mut base = DspGraph::new("1.3.0");
        base.add_channel("FL", vec![]);
        base.add_channel("FR", vec![]);
        base.add_channel("LFE", vec![]);
        let metadata = OptimizationMetadata {
            mimo_active_damping: Some(MimoActiveDampingReport {
                enabled: true,
                max_freq_hz: 150.0,
                max_support_level_db: -6.0,
                tap_length: 512,
                pre_spatial_variance_db2: 9.1,
                post_spatial_variance_db2: 1.5,
                variance_reduction_ratio: 0.83,
                pre_modal_t30_s: vec![0.77, 0.76],
                post_modal_t30_s: vec![0.62, 0.59],
                pre_ringing_compliant: true,
                routes: vec![
                    MimoRoutingEntry {
                        input_channel: "FL".to_string(),
                        output_channel: "FL".to_string(),
                        is_primary: true,
                        max_freq_hz: 150.0,
                        rms_level_db: 0.0,
                        onset_delay_ms: 0.0,
                        fir_wav_path: Some("mimo_FL_to_FL_48000hz.wav".to_string()),
                        fir_taps: vec![1.0, 0.0],
                    },
                    MimoRoutingEntry {
                        input_channel: "FL".to_string(),
                        output_channel: "FR".to_string(),
                        is_primary: false,
                        max_freq_hz: 150.0,
                        rms_level_db: -8.5,
                        onset_delay_ms: 4.0,
                        fir_wav_path: Some("mimo_FL_to_FR_48000hz.wav".to_string()),
                        fir_taps: vec![0.0, -0.25],
                    },
                    MimoRoutingEntry {
                        input_channel: "FL".to_string(),
                        output_channel: "LFE".to_string(),
                        is_primary: false,
                        max_freq_hz: 150.0,
                        rms_level_db: -7.2,
                        onset_delay_ms: 5.0,
                        fir_wav_path: Some("mimo_FL_to_LFE_48000hz.wav".to_string()),
                        fir_taps: vec![0.0, -0.35],
                    },
                    MimoRoutingEntry {
                        input_channel: "FR".to_string(),
                        output_channel: "FR".to_string(),
                        is_primary: true,
                        max_freq_hz: 150.0,
                        rms_level_db: 0.0,
                        onset_delay_ms: 0.0,
                        fir_wav_path: Some("mimo_FR_to_FR_48000hz.wav".to_string()),
                        fir_taps: vec![1.0, 0.0],
                    },
                ],
            }),
            ..OptimizationMetadata::default()
        };
        create_dsp_chain_output(base.channels, Some(metadata))
    }

    #[test]
    fn mimo_active_damping_exports_camilladsp_and_pipewire_packages_with_sidecars() {
        let graph = sample_mimo_dsp_graph();
        let resources = vec![
            ConvolutionResource {
                reference: "mimo_FL_to_FL_48000hz.wav".to_string(),
                bytes: Arc::from(&b"RIFF_FL_FL"[..]),
            },
            ConvolutionResource {
                reference: "mimo_FL_to_FR_48000hz.wav".to_string(),
                bytes: Arc::from(&b"RIFF_FL_FR"[..]),
            },
            ConvolutionResource {
                reference: "mimo_FL_to_LFE_48000hz.wav".to_string(),
                bytes: Arc::from(&b"RIFF_FL_LFE"[..]),
            },
            ConvolutionResource {
                reference: "mimo_FR_to_FR_48000hz.wav".to_string(),
                bytes: Arc::from(&b"RIFF_FR_FR"[..]),
            },
        ];

        // CamillaDSP package + YAML verification
        let camilla_pkg = build_export_package(
            &graph,
            ExportFormat::CamillaDsp,
            Path::new("camilladsp.yml"),
            48_000.0,
            &resources,
            &BTreeSet::new(),
            &HashMap::new(),
        )
        .expect("CamillaDSP MIMO export package builds");
        camilla_pkg.validate_integrity().unwrap();
        let camilla_yml = std::str::from_utf8(
            &camilla_pkg
                .member(Path::new("camilladsp.yml"))
                .expect("main yml")
                .bytes,
        )
        .unwrap();
        assert!(camilla_yml.contains("roomeq_mimo_expand:"));
        assert!(camilla_yml.contains("roomeq_mimo_sum:"));
        assert!(camilla_yml.contains("mimo_FL_to_LFE_48000hz.wav"));
        assert!(
            camilla_pkg
                .member(Path::new("mimo_FL_to_LFE_48000hz.wav"))
                .is_some()
        );

        // PipeWire package + filter-chain verification
        let pw_pkg = build_export_package(
            &graph,
            ExportFormat::PipeWire,
            Path::new("roomeq-pipewire.conf"),
            48_000.0,
            &resources,
            &BTreeSet::new(),
            &HashMap::new(),
        )
        .expect("PipeWire MIMO export package builds");
        pw_pkg.validate_integrity().unwrap();
        let pw_conf = std::str::from_utf8(
            &pw_pkg
                .member(Path::new("roomeq-pipewire.conf"))
                .expect("main conf")
                .bytes,
        )
        .unwrap();
        assert!(pw_conf.contains("label = convolver"));
        assert!(pw_conf.contains("mimo_sum_FR"));
        assert!(pw_conf.contains("mimo_FL_to_FR_48000hz.wav"));

        // Serial-only formats must refuse to drop the MIMO cross-routing matrix.
        for unsupported in [
            ExportFormat::Wavelet,
            ExportFormat::Rew,
            ExportFormat::EqualizerApo,
        ] {
            assert!(
                render_dsp_graph(&graph, unsupported, 48_000.0).is_err(),
                "{unsupported:?} must reject MIMO cross-routing"
            );
        }
    }
}
