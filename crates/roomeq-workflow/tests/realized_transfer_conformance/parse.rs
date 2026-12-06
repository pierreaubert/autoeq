
use super::helpers::camilladsp_biquad_type;
use super::helpers::document_sections;
use super::helpers::oracle_crossover_q;
use super::realized_filter::RealizedFilter;
use super::types::MixerSource;
use super::types::PipelineStep;
use super::types::RealizedDocument;
use math_audio_iir_fir::BiquadFilterType;
use num_complex::Complex64;
use std::collections::HashMap;

pub(super) fn parse_number(value: &str) -> f64 {
    value
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("expected number, got '{value}'"))
}

/// Parse the `filters:` section into name -> stage.
pub(super) fn parse_filters(lines: &[String]) -> HashMap<String, RealizedFilter> {
    let mut filters = HashMap::new();
    let mut index = 0;
    while index < lines.len() {
        let line = &lines[index];
        let is_entry =
            line.starts_with("  ") && !line.starts_with("   ") && line.trim_end().ends_with(':');
        if !is_entry {
            index += 1;
            continue;
        }
        let name = line.trim().trim_end_matches(':').to_string();
        index += 1;
        let mut node_type = String::new();
        let mut params: HashMap<String, String> = HashMap::new();
        let mut inline_values = Vec::new();
        while index < lines.len()
            && (lines[index].starts_with("    ") || lines[index].trim().is_empty())
        {
            // Node attributes use 4-space indent; filter parameters use 6, so
            // a parameter literally named `type` (biquad subtype) must not
            // overwrite the node type.
            let raw = &lines[index];
            let depth = raw.len() - raw.trim_start().len();
            let entry = raw.trim();
            if depth <= 4 {
                if let Some(kind) = entry.strip_prefix("type: ") {
                    node_type = kind.trim().to_string();
                }
            } else if let Some(value) = entry.strip_prefix("- ") {
                inline_values.push(parse_number(value));
            } else if let Some((key, value)) = entry.split_once(':') {
                params.insert(key.trim().to_string(), value.trim().to_string());
            }
            index += 1;
        }
        let filter = match node_type.as_str() {
            "Gain" => RealizedFilter::Gain {
                db: parse_number(&params["gain"]),
                inverted: params.get("inverted").is_some_and(|v| v == "true"),
            },
            "Delay" => match params["unit"].as_str() {
                "ms" => RealizedFilter::DelayMs(parse_number(&params["delay"])),
                "samples" => RealizedFilter::DelaySamples(parse_number(&params["delay"])),
                unit => panic!("unsupported delay unit {unit}"),
            },
            "Biquad" => {
                let filter_type = camilladsp_biquad_type(&params["type"]);
                let q = if matches!(
                    filter_type,
                    BiquadFilterType::Lowshelf | BiquadFilterType::Highshelf
                ) {
                    assert!(
                        !params.contains_key("q"),
                        "CamillaDSP fixed shelf received a variable Q"
                    );
                    assert_eq!(
                        parse_number(&params["slope"]),
                        12.0,
                        "CamillaDSP fixed shelf slope"
                    );
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    parse_number(&params["q"])
                };
                RealizedFilter::Biquad {
                    filter_type,
                    freq: parse_number(&params["freq"]),
                    q,
                    gain_db: params
                        .get("gain")
                        .map(|value| parse_number(value))
                        .unwrap_or(0.0),
                }
            }
            "BiquadCombo" => {
                let (lowpass, order) = match params["type"].as_str() {
                    "LinkwitzRileyLowpass" => (true, parse_number(&params["order"]) as usize),
                    "LinkwitzRileyHighpass" => (false, parse_number(&params["order"]) as usize),
                    "ButterworthLowpass" => (true, parse_number(&params["order"]) as usize),
                    "ButterworthHighpass" => (false, parse_number(&params["order"]) as usize),
                    other => panic!("unexpected CamillaDSP combo type '{other}'"),
                };
                assert!(
                    order % 2 == 0,
                    "combo order {order} is not a biquad cascade"
                );
                RealizedFilter::Crossover {
                    lowpass,
                    freq: parse_number(&params["freq"]),
                    q_values: oracle_crossover_q(
                        order,
                        params["type"].starts_with("LinkwitzRiley"),
                    ),
                }
            }
            "Conv" if params.get("type").is_some_and(|kind| kind == "Values") => {
                assert!(!inline_values.is_empty());
                RealizedFilter::InlineConv(inline_values)
            }
            "Conv" => {
                let file: String = serde_json::from_str(&params["filename"])
                    .unwrap_or_else(|_| panic!("bad conv filename {}", params["filename"]));
                RealizedFilter::Conv { file }
            }
            other => panic!("unexpected CamillaDSP filter node '{other}'"),
        };
        filters.insert(name, filter);
    }
    filters
}

/// Parse one `roomeq_route_*` mixer entry: dest index -> source rows.
pub(super) fn parse_mixer_mapping(lines: &[String], entry: &str) -> Vec<(usize, Vec<MixerSource>)> {
    let header = format!("  {entry}:");
    let start = lines
        .iter()
        .position(|line| line == &header)
        .unwrap_or_else(|| panic!("missing mixer entry '{entry}'"));
    let mut mapping: Vec<(usize, Vec<MixerSource>)> = Vec::new();
    let mut current_source: Option<MixerSource> = None;
    let flush_source = |mapping: &mut Vec<(usize, Vec<MixerSource>)>,
                        source: &mut Option<MixerSource>| {
        if let Some(source) = source.take() {
            mapping
                .last_mut()
                .expect("mixer source without destination")
                .1
                .push(source);
        }
    };
    for line in lines.iter().skip(start + 1) {
        if line.starts_with("  ") && !line.starts_with("   ") {
            break;
        }
        let entry = line.trim();
        if let Some(dest) = entry.strip_prefix("- dest: ") {
            flush_source(&mut mapping, &mut current_source);
            mapping.push((dest.trim().parse().unwrap(), Vec::new()));
        } else if let Some(channel) = entry.strip_prefix("- channel: ") {
            flush_source(&mut mapping, &mut current_source);
            current_source = Some(MixerSource {
                channel: channel.trim().parse().unwrap(),
                gain_db: 0.0,
                inverted: false,
            });
        } else if let Some(gain) = entry.strip_prefix("gain: ") {
            current_source
                .as_mut()
                .expect("mixer gain without source")
                .gain_db = parse_number(gain);
        } else if let Some(inverted) = entry.strip_prefix("inverted: ") {
            current_source
                .as_mut()
                .expect("mixer polarity without source")
                .inverted = inverted.trim() == "true";
        } else if let Some(scale) = entry.strip_prefix("scale: ") {
            assert_eq!(scale.trim(), "dB", "route mixer must use dB scale");
        }
    }
    flush_source(&mut mapping, &mut current_source);
    mapping
}

/// Parse the `pipeline:` section into ordered steps, rejecting any layout
/// that does not match the routed exporter's documented skeleton.
pub(super) fn parse_pipeline(lines: &[String]) -> Vec<PipelineStep> {
    let meaningful: Vec<&str> = lines
        .iter()
        .map(|line| line.trim())
        .filter(|entry| !entry.is_empty())
        .collect();
    let mut steps = Vec::new();
    let mut index = 0;
    while index < meaningful.len() {
        assert_eq!(
            meaningful[index], "- bypassed: null",
            "unexpected pipeline step start '{}'",
            meaningful[index]
        );
        index += 1;
        if meaningful[index] == "channels:" {
            index += 1;
            let channel: usize = meaningful[index]
                .strip_prefix("- ")
                .unwrap_or_else(|| panic!("expected pipeline channel, got '{}'", meaningful[index]))
                .trim()
                .parse()
                .unwrap();
            index += 1;
            assert_eq!(meaningful[index], "names:", "expected pipeline names");
            index += 1;
            let mut names = Vec::new();
            while meaningful[index] != "type: Filter" {
                names.push(
                    meaningful[index]
                        .strip_prefix("- ")
                        .unwrap_or_else(|| {
                            panic!("expected pipeline filter name, got '{}'", meaningful[index])
                        })
                        .trim()
                        .to_string(),
                );
                index += 1;
            }
            index += 1;
            steps.push(PipelineStep::Filter { channel, names });
        } else if let Some(name) = meaningful[index].strip_prefix("name: ") {
            let name = name.trim().to_string();
            index += 1;
            assert_eq!(meaningful[index], "type: Mixer", "expected mixer step");
            index += 1;
            steps.push(PipelineStep::Mixer { name });
        } else {
            panic!("unexpected pipeline step body '{}'", meaningful[index]);
        }
    }
    steps
}

/// Transfer reconstructed from the rendered YAML document.
pub(super) fn realized_transfer(
    yaml: &str,
    sample_rate: f64,
    frequencies: &[f64],
    input_channels: &[String],
    output_channels: &[String],
    ir_registry: &HashMap<String, Vec<f64>>,
) -> RealizedDocument {
    let sections = document_sections(yaml);
    let filters = parse_filters(&sections["filters"]);
    let expand = parse_mixer_mapping(&sections["mixers"], "roomeq_route_matrix");
    let sum = parse_mixer_mapping(&sections["mixers"], "roomeq_route_sum");
    let steps = parse_pipeline(&sections["pipeline"]);

    let chain = |names: &[String]| -> Vec<Complex64> {
        frequencies
            .iter()
            .map(|frequency| {
                names
                    .iter()
                    .map(|name| {
                        filters
                            .get(name)
                            .unwrap_or_else(|| {
                                panic!("pipeline references unknown filter '{name}'")
                            })
                            .response(sample_rate, *frequency, ir_registry)
                    })
                    .product()
            })
            .collect()
    };

    // Walk the documented routed skeleton: pre-route filters, expand mixer,
    // per-route filters, sum mixer, post-route filters. Empty chains emit no
    // pipeline step and default to unity.
    let mut pre = vec![Vec::new(); input_channels.len()];
    let mut route = vec![Vec::new(); expand.len()];
    let mut post = vec![Vec::new(); output_channels.len()];
    let mut phase = 0;
    for step in &steps {
        match step {
            PipelineStep::Filter { channel, names } => match phase {
                0 => pre[*channel] = names.clone(),
                2 => route[*channel] = names.clone(),
                4 => post[*channel] = names.clone(),
                _ => panic!("filter step outside routed skeleton phase {phase}"),
            },
            PipelineStep::Mixer { name } if name == "roomeq_route_matrix" && phase == 0 => {
                phase = 2;
            }
            PipelineStep::Mixer { name } if name == "roomeq_route_sum" && phase == 2 => phase = 4,
            PipelineStep::Mixer { name } => panic!("unexpected mixer step '{name}'"),
        }
    }
    assert_eq!(phase, 4, "pipeline never reached the post-route stage");

    for (route_index, (dest, sources)) in expand.iter().enumerate() {
        assert_eq!(
            *dest, route_index,
            "expand mixer must list one bus per route"
        );
        assert_eq!(
            sources.len(),
            1,
            "expand mixer must map one source per route"
        );
    }
    for (dest_index, (dest, _)) in sum.iter().enumerate() {
        assert_eq!(*dest, dest_index, "sum mixer must cover every destination");
    }
    for (_, sources) in &sum {
        for source in sources {
            assert_eq!(source.gain_db, 0.0, "sum mixer must sum at unity");
            assert!(!source.inverted, "sum mixer must not invert");
        }
    }

    let pre_response: Vec<Vec<Complex64>> = pre.iter().map(|names| chain(names)).collect();
    let route_response: Vec<Vec<Complex64>> = route.iter().map(|names| chain(names)).collect();
    let post_response: Vec<Vec<Complex64>> = post.iter().map(|names| chain(names)).collect();

    let expand_signed: Vec<(usize, f64)> = expand
        .iter()
        .map(|(_, sources)| {
            let source = &sources[0];
            let sign = if source.inverted { -1.0 } else { 1.0 };
            (source.channel, sign * 10.0_f64.powf(source.gain_db / 20.0))
        })
        .collect();
    let sum_routes: Vec<Vec<usize>> = sum
        .iter()
        .map(|(_, sources)| sources.iter().map(|row| row.channel).collect())
        .collect();

    let mut transfer = HashMap::new();
    for (dest_index, destination) in output_channels.iter().enumerate() {
        let mut inputs = HashMap::new();
        for (source_index, source) in input_channels.iter().enumerate() {
            let response: Vec<Complex64> = frequencies
                .iter()
                .enumerate()
                .map(|(index, _)| {
                    let mut bus = Complex64::new(0.0, 0.0);
                    for (route_index, (route_source, gain)) in expand_signed.iter().enumerate() {
                        if *route_source != source_index {
                            continue;
                        }
                        if !sum_routes[dest_index].contains(&route_index) {
                            continue;
                        }
                        bus += Complex64::new(*gain, 0.0) * route_response[route_index][index];
                    }
                    post_response[dest_index][index] * pre_response[source_index][index] * bus
                })
                .collect();
            inputs.insert(source.clone(), response);
        }
        transfer.insert(destination.clone(), inputs);
    }
    RealizedDocument {
        transfer,
        pre: pre_response,
        post: post_response,
    }
}
