//! Backend delay realization. Padding belongs to a parallel stage, never an
//! individual branch: every path through that stage receives the same latency.
use super::types::{CamillaDspDelayRealization, ExportArtifactManifest, ExportNodeKind};
use roomeq_model::PluginConfigWrapper;
use std::fmt::Write;

pub(super) fn report(graph: &roomeq_model::DspGraph, rate: f64) -> CamillaDspDelayRealization {
    let mut groups = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    groups[0] = graph
        .channels
        .values()
        .map(|chain| total_delay(&chain.plugins))
        .collect();
    summarize(groups, rate)
}

pub(super) fn report_routed(
    routing: &super::conformance::CamillaDspPhysicalRouting,
    rate: f64,
) -> CamillaDspDelayRealization {
    let mut groups = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    groups[1] = routing
        .physical
        .inputs
        .iter()
        .map(|port| total_delay(&port.plugins))
        .collect();
    groups[2] = routing
        .graph
        .routes
        .iter()
        .map(|route| route.delay_ms)
        .collect();
    groups[3] = routing
        .post_plugins
        .iter()
        .map(|plugins| total_delay(plugins))
        .collect();
    summarize(groups, rate)
}

fn summarize(groups: [Vec<f64>; 4], rate: f64) -> CamillaDspDelayRealization {
    let fractional = groups.iter().flatten().any(|ms| {
        let samples = ms * rate / 1000.0;
        (samples - samples.round()).abs() > 1e-9
    });
    let pads = groups.map(|group| padding(group, rate));
    let common_padding_samples = pads.iter().sum();
    CamillaDspDelayRealization {
        sample_rate_hz: rate as u32,
        serial_padding_samples: pads[0],
        pre_route_padding_samples: pads[1],
        route_padding_samples: pads[2],
        post_route_padding_samples: pads[3],
        common_padding_samples,
        additional_latency_ms: common_padding_samples as f64 * 1000.0 / rate,
        fractional_delay_present: fractional,
        usable_band_upper_hz: if fractional {
            roomeq_model::dsp::fir::GD_DELAY_MAX_NORMALIZED_FREQUENCY * rate
        } else {
            rate / 2.0
        },
        magnitude_tolerance_db: if fractional {
            roomeq_model::dsp::fir::GD_DELAY_MAGNITUDE_TOLERANCE_DB
        } else {
            0.0
        },
    }
}

pub(super) fn total_delay(plugins: &[PluginConfigWrapper]) -> f64 {
    plugins
        .iter()
        .filter(|p| p.plugin_type == "delay")
        .map(|p| p.parameters["delay_ms"].as_f64().expect("validated delay"))
        .sum()
}

pub(super) fn padding(delays: impl IntoIterator<Item = f64>, rate: f64) -> usize {
    roomeq_model::dsp::fir::gd_delay_padding_samples(&delays.into_iter().collect::<Vec<_>>(), rate)
}

pub(super) fn write_delay(
    out: &mut String,
    manifest: &mut ExportArtifactManifest,
    name: &str,
    delay_ms: f64,
    rate: f64,
    padding: usize,
) -> anyhow::Result<()> {
    manifest.define_node(ExportNodeKind::Processor, name)?;
    let samples = delay_ms * rate / 1000.0 + padding as f64;
    if (samples - samples.round()).abs() <= 1e-9 {
        writeln!(
            out,
            "  {name}:\n    type: Delay\n    parameters:\n      delay: {:.0}\n      unit: samples",
            samples.round()
        )?;
    } else {
        let realized =
            roomeq_model::dsp::fir::realize_gd_fir_delay(&[1.0], delay_ms, rate, padding)
                .map_err(anyhow::Error::msg)?;
        writeln!(
            out,
            "  {name}:\n    type: Conv\n    parameters:\n      type: Values\n      values:"
        )?;
        for coefficient in realized.coefficients {
            writeln!(out, "      - {coefficient:.17e}")?;
        }
    }
    Ok(())
}

pub(super) fn write_stage(
    out: &mut String,
    manifest: &mut ExportArtifactManifest,
    prefix: &str,
    plugins: &[PluginConfigWrapper],
    rate: f64,
    padding: usize,
) -> anyhow::Result<Vec<String>> {
    let delay = total_delay(plugins);
    // All supported scalar LTI processors commute with a pure delay. Collapse
    // repeated delay ownership before realizing its fractional component.
    let others: Vec<_> = plugins
        .iter()
        .filter(|p| p.plugin_type != "delay")
        .cloned()
        .collect();
    let mut names =
        super::write::write_camilladsp_filters_for_plugins(out, manifest, prefix, &others)?;
    if plugins.iter().any(|p| p.plugin_type == "delay") || padding != 0 {
        let name = format!("{prefix}_delay");
        write_delay(out, manifest, &name, delay, rate, padding)?;
        // Preserve the first delay's position in the serialized chain. Later
        // delays commute into it, but unrelated processors retain their order.
        let index = if let Some(first) = plugins.iter().position(|p| p.plugin_type == "delay") {
            let mut scratch = String::new();
            let mut scratch_manifest =
                ExportArtifactManifest::new(crate::export_formats::ExportFormat::CamillaDsp);
            super::write::write_camilladsp_filters_for_plugins(
                &mut scratch,
                &mut scratch_manifest,
                prefix,
                &plugins[..first],
            )?
            .len()
        } else {
            names.len()
        };
        names.insert(index, name);
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn shared_padding_includes_zero_delay_reference() {
        let rate = 48_000.0;
        let delay = 0.10478137820238476;
        let common = padding([0.0, delay], rate);
        assert_eq!(common, 59);
        let mut manifest =
            ExportArtifactManifest::new(crate::export_formats::ExportFormat::CamillaDsp);
        let mut out = String::new();
        let reference =
            write_stage(&mut out, &mut manifest, "reference", &[], rate, common).unwrap();
        assert_eq!(reference, ["reference_delay"]);
        assert!(out.contains("delay: 59\n      unit: samples"));
        let plugins = [PluginConfigWrapper {
            plugin_type: "delay".into(),
            parameters: json!({"delay_ms": delay}),
        }];
        let delayed =
            write_stage(&mut out, &mut manifest, "delayed", &plugins, rate, common).unwrap();
        assert_eq!(delayed, ["delayed_delay"]);
        assert!(out.contains("type: Values"));
    }

    #[test]
    fn fractional_delay_realizes_at_high_rates() {
        for rate in [96_000.0, 192_000.0] {
            // A 5.5-sample fractional delay needs the 64-tap kernel half
            // minus its 5 whole samples of causal support: 59 samples, at
            // any rate.
            let delay_ms = 5.5 * 1000.0 / rate;
            let common = padding([0.0, delay_ms], rate);
            assert_eq!(common, 59, "rate {rate}");
            let realized =
                roomeq_model::dsp::fir::realize_gd_fir_delay(&[1.0], delay_ms, rate, common)
                    .unwrap();
            assert_eq!(realized.common_padding_samples, 59);
            let dc: f64 = realized.coefficients.iter().sum();
            assert!((dc - 1.0).abs() < 1e-9, "rate {rate}: DC gain {dc}");
            let centroid: f64 = realized
                .coefficients
                .iter()
                .enumerate()
                .map(|(index, coefficient)| index as f64 * coefficient)
                .sum::<f64>()
                / dc;
            assert!(
                (centroid - 64.5).abs() < 0.05,
                "rate {rate}: centroid {centroid} samples, expected 64.5"
            );
            assert!(
                (realized.effective_delay_ms - 64.5 * 1000.0 / rate).abs() < 1e-12,
                "rate {rate}"
            );
        }
    }

    #[test]
    fn routed_report_at_high_rates() {
        use roomeq_model::{
            BassManagementRoute, BassManagementRoutingGraph, PhysicalRoutingGraph,
            PhysicalRoutingPort,
        };
        for rate in [96_000.0, 192_000.0] {
            let delay_ms = 5.5 * 1000.0 / rate;
            let route = |delay_ms: f64, index: usize| BassManagementRoute {
                group_id: None,
                source_channel: "L".to_string(),
                source_index: 0,
                destination: "L".to_string(),
                destination_index: index,
                pre_chain_channel: None,
                post_chain_channel: None,
                route_kind: "full_range".to_string(),
                crossover_type: "LR24".to_string(),
                high_pass_hz: None,
                low_pass_hz: None,
                gain_db: 0.0,
                gain_linear: 1.0,
                matrix_gain: 1.0,
                delay_ms,
                polarity_inverted: false,
            };
            let routing = super::super::conformance::CamillaDspPhysicalRouting {
                graph: BassManagementRoutingGraph {
                    physical_sub_output: String::new(),
                    physical_sub_outputs: Vec::new(),
                    input_channels: vec!["L".to_string()],
                    output_channels: vec!["L".to_string(), "R".to_string()],
                    routes: vec![route(delay_ms, 0), route(0.0, 1)],
                    matrix: None,
                    input_trim_db: Default::default(),
                    post_dsp_main_alignment_band_hz: None,
                    stereo_routing: None,
                    advisories: Vec::new(),
                },
                physical: PhysicalRoutingGraph {
                    inputs: vec![PhysicalRoutingPort {
                        name: "L".to_string(),
                        plugins: Vec::new(),
                    }],
                    outputs: Vec::new(),
                    routes: Vec::new(),
                },
                post_plugins: vec![Vec::new()],
            };
            let report = report_routed(&routing, rate);
            assert_eq!(report.sample_rate_hz, rate as u32);
            assert_eq!(report.route_padding_samples, 59, "rate {rate}");
            assert_eq!(report.pre_route_padding_samples, 0, "rate {rate}");
            assert_eq!(report.post_route_padding_samples, 0, "rate {rate}");
            assert_eq!(report.common_padding_samples, 59, "rate {rate}");
            assert!(report.fractional_delay_present, "rate {rate}");
            assert!(
                (report.additional_latency_ms - 59_000.0 / rate).abs() < 1e-12,
                "rate {rate}"
            );
            assert!(
                (report.usable_band_upper_hz - 0.46 * rate).abs() < 1e-9,
                "rate {rate}"
            );
        }
    }

    #[test]
    fn exact_integer_delay_needs_no_padding_or_decimal_ms_rounding() {
        for rate in [44_100.0, 48_000.0, 96_000.0] {
            assert_eq!(padding([0.0, 5.0 * 1000.0 / rate], rate), 0);
            let mut manifest =
                ExportArtifactManifest::new(crate::export_formats::ExportFormat::CamillaDsp);
            let mut out = String::new();
            write_delay(
                &mut out,
                &mut manifest,
                "delay",
                5.0 * 1000.0 / rate,
                rate,
                0,
            )
            .unwrap();
            assert!(out.contains("delay: 5\n      unit: samples"));
        }
    }
}
