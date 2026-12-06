
use super::helpers::chain_response;
use super::helpers::crossover_response;
use super::helpers::routed_channel_plugins;
use num_complex::Complex64;
use roomeq_model::DspGraph;
use std::collections::HashMap;
use std::f64::consts::TAU;

/// Independent support calculation for the specified 129-tap delay kernel.
/// Every parallel stage includes its zero-delay branches. Do not read the
/// export's latency declaration to determine the expected padding.
pub(super) fn reference_padding_samples(graph: &DspGraph, rate: f64) -> f64 {
    let stage_padding = |delays: Vec<f64>| {
        delays
            .into_iter()
            .map(|ms| {
                let samples = ms * rate / 1000.0;
                if (samples - samples.round()).abs() <= 1e-9 {
                    0.0
                } else {
                    (64.0 - samples.floor()).max(0.0)
                }
            })
            .fold(0.0_f64, f64::max)
    };
    let chain_delay = |name: &String, stage: Option<&str>| {
        routed_channel_plugins(graph, name)
            .iter()
            .filter(|p| {
                p.plugin_type == "delay"
                    && stage.is_none_or(|s| p.parameters["room_eq_stage"].as_str() == Some(s))
            })
            .map(|p| p.parameters["delay_ms"].as_f64().unwrap())
            .sum::<f64>()
    };
    if let Some(routing) = graph
        .metadata
        .as_ref()
        .and_then(|m| m.bass_management.as_ref())
        .and_then(|b| b.routing_graph.as_ref())
        .filter(|r| !r.routes.is_empty())
    {
        stage_padding(
            routing
                .input_channels
                .iter()
                .map(|name| chain_delay(name, Some("pre_route")))
                .collect(),
        ) + stage_padding(routing.routes.iter().map(|r| r.delay_ms).collect())
            + stage_padding(
                routing
                    .output_channels
                    .iter()
                    .map(|name| chain_delay(name, Some("post_route")))
                    .collect(),
            )
    } else {
        stage_padding(
            graph
                .channels
                .keys()
                .map(|name| chain_delay(name, None))
                .collect(),
        )
    }
}

/// Reference graph transfer plus independently calculated common backend latency.
pub(super) fn reference_transfer(
    graph: &DspGraph,
    sample_rate: f64,
    frequencies: &[f64],
    ir_registry: &HashMap<String, Vec<f64>>,
) -> HashMap<String, HashMap<String, Vec<Complex64>>> {
    reference_transfer_with_delay_model(graph, sample_rate, frequencies, ir_registry, true)
}

/// Shape of the specified finite Blackman-windowed sinc relative to an ideal
/// delay. Independently evaluated here, without reading exported coefficients
/// or calling the production kernel. Integer delay and common support cancel
/// in this ratio. Ideal-delay acceptance remains a separate backend test.
pub(super) fn reference_delay_shape(delay_ms: f64, rate: f64, frequency: f64) -> Complex64 {
    let samples = delay_ms * rate / 1000.0;
    if (samples - samples.round()).abs() <= 1e-9 {
        return Complex64::new(1.0, 0.0);
    }
    let center = 64.0 + samples - samples.floor();
    let mut dc = 0.0;
    let mut response = Complex64::new(0.0, 0.0);
    for index in 0..129 {
        let distance = index as f64 - center;
        let angle = std::f64::consts::PI * distance;
        let coefficient = if distance.abs() > 64.0 {
            0.0
        } else {
            (angle.sin() / angle)
                * (0.42 + 0.5 * (angle / 64.0).cos() + 0.08 * (angle / 32.0).cos())
        };
        dc += coefficient;
        response += Complex64::from_polar(coefficient, -TAU * frequency * index as f64 / rate);
    }
    response / dc / Complex64::from_polar(1.0, -TAU * frequency * center / rate)
}

pub(super) fn reference_transfer_with_delay_model(
    graph: &DspGraph,
    sample_rate: f64,
    frequencies: &[f64],
    ir_registry: &HashMap<String, Vec<f64>>,
    finite_delay: bool,
) -> HashMap<String, HashMap<String, Vec<Complex64>>> {
    let shape = |delay, frequency| {
        if finite_delay {
            reference_delay_shape(delay, sample_rate, frequency)
        } else {
            Complex64::new(1.0, 0.0)
        }
    };
    let chain_delay = |name: &String, stage: &str| {
        routed_channel_plugins(graph, name)
            .iter()
            .filter(|p| {
                p.plugin_type == "delay" && p.parameters["room_eq_stage"].as_str() == Some(stage)
            })
            .map(|p| p.parameters["delay_ms"].as_f64().unwrap())
            .sum::<f64>()
    };
    let routing = graph
        .metadata
        .as_ref()
        .unwrap()
        .bass_management
        .as_ref()
        .unwrap()
        .routing_graph
        .as_ref()
        .unwrap();
    let mut transfer = HashMap::new();
    for destination in &routing.output_channels {
        let post: Vec<Complex64> = frequencies
            .iter()
            .map(|frequency| {
                chain_response(
                    &graph.channels[destination].plugins,
                    "post_route",
                    sample_rate,
                    *frequency,
                    ir_registry,
                )
            })
            .collect();
        let mut inputs = HashMap::new();
        for source in &routing.input_channels {
            let pre: Vec<Complex64> = frequencies
                .iter()
                .map(|frequency| {
                    chain_response(
                        routed_channel_plugins(graph, source),
                        "pre_route",
                        sample_rate,
                        *frequency,
                        ir_registry,
                    )
                })
                .collect();
            let response: Vec<Complex64> = frequencies
                .iter()
                .enumerate()
                .map(|(index, frequency)| {
                    let bus: Complex64 = routing
                        .routes
                        .iter()
                        .filter(|route| {
                            route.source_channel == *source && route.destination == *destination
                        })
                        .map(|route| {
                            let sign = if route.polarity_inverted { -1.0 } else { 1.0 };
                            let gain = sign * 10.0_f64.powf(route.gain_db / 20.0);
                            let branch = route
                                .high_pass_hz
                                .map(|fc| {
                                    crossover_response(
                                        &route.crossover_type,
                                        fc,
                                        "high",
                                        sample_rate,
                                        *frequency,
                                    )
                                })
                                .unwrap_or(Complex64::new(1.0, 0.0))
                                * route
                                    .low_pass_hz
                                    .map(|fc| {
                                        crossover_response(
                                            &route.crossover_type,
                                            fc,
                                            "low",
                                            sample_rate,
                                            *frequency,
                                        )
                                    })
                                    .unwrap_or(Complex64::new(1.0, 0.0));
                            let delay = Complex64::from_polar(
                                1.0,
                                -TAU * frequency * route.delay_ms / 1000.0,
                            );
                            Complex64::new(gain, 0.0)
                                * branch
                                * delay
                                * shape(route.delay_ms, *frequency)
                        })
                        .sum();
                    post[index]
                        * pre[index]
                        * bus
                        * shape(chain_delay(source, "pre_route"), *frequency)
                        * shape(chain_delay(destination, "post_route"), *frequency)
                        * Complex64::from_polar(
                            1.0,
                            -TAU * frequency * reference_padding_samples(graph, sample_rate)
                                / sample_rate,
                        )
                })
                .collect();
            inputs.insert(source.clone(), response);
        }
        transfer.insert(destination.clone(), inputs);
    }
    transfer
}
