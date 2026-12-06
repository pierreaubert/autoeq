
use roomeq_model::BassManagementRoute;
use roomeq_model::ChannelDspChain;
use std::collections::HashMap;

use super::helpers::COMPILE_PADDING_LABEL;
use super::helpers::scale_eq_gains_for_bound;
use super::standalone::correction_strength_for_electrical_ceiling;
use super::standalone::electrical_boost_bound_db;
use super::types::compile_graph_delays_causal;

fn delay_plugin(delay_ms: f64) -> roomeq_model::PluginConfigWrapper {
    roomeq_engine::output::create_delay_plugin(delay_ms)
}

fn staged_delay_plugin(delay_ms: f64, stage: &str) -> roomeq_model::PluginConfigWrapper {
    roomeq_engine::topology::mark_plugin_stage(delay_plugin(delay_ms), stage)
}

fn chain_with_drivers(plugin_delays: &[(f64, &str)], drivers: &[(&str, f64)]) -> ChannelDspChain {
    ChannelDspChain {
        physical_correction_target: None,
        channel: String::new(),
        plugins: plugin_delays
            .iter()
            .map(|(delay, stage)| staged_delay_plugin(*delay, stage))
            .collect(),
        drivers: Some(
            drivers
                .iter()
                .enumerate()
                .map(|(index, (name, delay))| roomeq_model::DriverDspChain {
                    measured_acoustics: None,
                    name: name.to_string(),
                    index,
                    plugins: vec![delay_plugin(*delay)],
                    initial_curve: None,
                    measured_band_hz: None,
                })
                .collect(),
        ),
        initial_curve: None,
        final_curve: None,
        eq_response: None,
        target_curve: None,
        pre_ir: None,
        post_ir: None,
        fir_temporal_masking: None,
        direct_early_late_correction: None,
        joint_sub: None,
        early_late_curves: None,
        early_reflections: None,
        waterfall: None,
        resonance_decays: None,
        wavelet: None,
        t60_octaves: None,
        speech_transmission: None,
    }
}

fn route(source: &str, destination: &str, delay_ms: f64) -> BassManagementRoute {
    BassManagementRoute {
        group_id: None,
        source_channel: source.to_string(),
        source_index: 0,
        destination: destination.to_string(),
        destination_index: 0,
        pre_chain_channel: None,
        post_chain_channel: None,
        route_kind: "test".to_string(),
        crossover_type: "LR24".to_string(),
        high_pass_hz: None,
        low_pass_hz: None,
        gain_db: 0.0,
        gain_linear: 1.0,
        matrix_gain: 1.0,
        delay_ms,
        polarity_inverted: false,
    }
}

fn all_delays(
    channels: &HashMap<String, ChannelDspChain>,
    routes: &[BassManagementRoute],
) -> Vec<f64> {
    let mut delays: Vec<f64> = routes.iter().map(|route| route.delay_ms).collect();
    let mut names: Vec<&String> = channels.keys().collect();
    names.sort();
    for name in names {
        let chain = &channels[name.as_str()];
        delays.extend(chain.plugins.iter().filter_map(|plugin| {
            (plugin.plugin_type == "delay")
                .then(|| plugin.parameters.get("delay_ms")?.as_f64())
                .flatten()
        }));
        if let Some(drivers) = chain.drivers.as_ref() {
            for driver in drivers {
                delays.extend(driver.plugins.iter().filter_map(|plugin| {
                    (plugin.plugin_type == "delay")
                        .then(|| plugin.parameters.get("delay_ms")?.as_f64())
                        .flatten()
                }));
            }
        }
    }
    delays
}

#[test]
fn sigberg3_advances_compile_causal_with_common_offset() {
    // Study F4 values: L sub -7.644 ms, R sub -0.701 ms, R main -17.051 ms.
    let mut channels = HashMap::from([
        ("L".to_string(), chain_with_drivers(&[], &[])),
        ("R".to_string(), chain_with_drivers(&[], &[])),
        (
            "Sub".to_string(),
            chain_with_drivers(&[], &[("L-sub", -7.644), ("R-sub", -0.701)]),
        ),
    ]);
    // R main advance on a second R driver.
    channels.get_mut("R").unwrap().drivers = Some(vec![roomeq_model::DriverDspChain {
        measured_acoustics: None,
        name: "R-main".to_string(),
        index: 0,
        plugins: vec![delay_plugin(-17.051)],
        initial_curve: None,
        measured_band_hz: None,
    }]);
    let mut routes = vec![
        route("L", "L-sub", 0.0),
        route("R", "R-sub", 0.0),
        route("R", "R-main", 0.0),
    ];
    let before: Vec<f64> = [-7.644, -0.701, -17.051]
        .into_iter()
        .chain(routes.iter().map(|route| route.delay_ms))
        .collect();
    let _ = before;
    let report = compile_graph_delays_causal(&mut channels, Some(&mut routes));
    assert!((report.common_latency_ms - 17.051).abs() < 1e-9);
    assert_eq!(report.branches, 3);
    assert!(!report.replay_diverged);
    for delay in all_delays(&channels, &routes) {
        assert!(delay >= 0.0, "negative delay remains: {delay}");
    }
    // Uniform shift: every branch total rose by exactly the offset.
    let totals: Vec<f64> = [0.0 - 7.644, 0.0 - 0.701, 0.0 - 17.051]
        .into_iter()
        .map(|total| total + report.common_latency_ms)
        .collect();
    assert!((totals[0] - 9.407).abs() < 1e-9);
    assert!((totals[1] - 16.35).abs() < 1e-9);
    assert!((totals[2] - 0.0).abs() < 1e-9);
    // Residuals landed on routes: drivers read zero.
    assert!((routes[0].delay_ms - 9.407).abs() < 1e-9);
    assert!((routes[1].delay_ms - 16.35).abs() < 1e-9);
    assert!((routes[2].delay_ms - 0.0).abs() < 1e-9);
}

#[test]
fn already_causal_graph_is_untouched() {
    let mut channels = HashMap::from([(
        "L".to_string(),
        chain_with_drivers(&[(2.5, "post_route")], &[("L-sub", 1.0)]),
    )]);
    let mut routes = vec![route("L", "L-sub", 3.0)];
    let report = compile_graph_delays_causal(&mut channels, Some(&mut routes));
    assert_eq!(report.common_latency_ms, 0.0);
    assert!(report.advisories.is_empty());
    assert!(!report.replay_diverged);
    assert_eq!(routes[0].delay_ms, 3.0);
}

#[test]
fn unreplayed_negative_delay_flags_replay_divergence() {
    // Routed input whose delay plugin carries no pre_route stage mark:
    // outside branch membership, so the causality net zeroes it and the
    // pre-compile splice verdict no longer transfers to playback.
    let mut input = chain_with_drivers(&[], &[]);
    input.plugins.push(delay_plugin(-2.0));
    let mut channels = HashMap::from([
        ("L".to_string(), input),
        (
            "Sub".to_string(),
            chain_with_drivers(&[], &[("L-sub", 1.0)]),
        ),
    ]);
    let mut routes = vec![route("L", "L-sub", 0.0)];
    let report = compile_graph_delays_causal(&mut channels, Some(&mut routes));
    assert!(report.replay_diverged);
    assert!(
        report
            .advisories
            .iter()
            .any(|advisory| advisory.contains("replay diverges from playback"))
    );
    assert_eq!(
        channels["L"].plugins[0].parameters["delay_ms"],
        serde_json::json!(0.0)
    );
}

#[test]
fn shared_channel_negative_compiles_uniformly() {
    // One negative channel plugin shared by two routes into Sub.
    let mut channels = HashMap::from([
        ("L".to_string(), chain_with_drivers(&[], &[])),
        ("R".to_string(), chain_with_drivers(&[], &[])),
        (
            "Sub".to_string(),
            chain_with_drivers(&[(-4.0, "post_route")], &[("L-sub", 1.0), ("R-sub", 2.0)]),
        ),
    ]);
    let mut routes = vec![route("L", "L-sub", 0.0), route("R", "R-sub", 0.0)];
    let report = compile_graph_delays_causal(&mut channels, Some(&mut routes));
    // Branch deficits: L: 4.0, R: 4.0 -> offset 4.0, residuals zero.
    assert!((report.common_latency_ms - 4.0).abs() < 1e-9);
    assert_eq!(routes[0].delay_ms, 0.0);
    assert_eq!(routes[1].delay_ms, 0.0);
    for delay in all_delays(&channels, &routes) {
        assert!(delay >= 0.0, "negative delay remains: {delay}");
    }
}

#[test]
fn nonrouted_branch_pads_without_route() {
    // L defines the offset; R needs residual padding without any route.
    let mut channels = HashMap::from([
        (
            "L".to_string(),
            chain_with_drivers(&[], &[("L-woofer", -5.0)]),
        ),
        (
            "R".to_string(),
            chain_with_drivers(&[], &[("R-woofer", -1.0)]),
        ),
    ]);
    let report = compile_graph_delays_causal(&mut channels, None);
    assert!((report.common_latency_ms - 5.0).abs() < 1e-9);
    assert_eq!(report.branches, 2);
    for delay in all_delays(&channels, &[]) {
        assert!(delay >= 0.0, "negative delay remains: {delay}");
    }
    // R's residual (5 - 1) lands on an appended channel plugin.
    let padding = channels["R"]
        .plugins
        .iter()
        .filter_map(|plugin| plugin.parameters.get("delay_ms")?.as_f64())
        .sum::<f64>();
    assert!((padding - 4.0).abs() < 1e-9);
    // The appended padding is marked so baseline restoration can strip
    // compile-derived timing from refused graphs.
    assert_eq!(channels["R"].plugins.len(), 1);
    assert_eq!(
        channels["R"].plugins[0]
            .parameters
            .get("label")
            .and_then(serde_json::Value::as_str),
        Some(COMPILE_PADDING_LABEL)
    );
    // L needed no residual: zeroing defined the whole shift.
    assert!(channels["L"].plugins.is_empty());
}

#[test]
fn compilation_is_idempotent() {
    let mut channels = HashMap::from([(
        "Sub".to_string(),
        chain_with_drivers(&[], &[("L-sub", -3.25)]),
    )]);
    let mut routes = vec![route("L", "L-sub", 1.0)];
    // Input chain L is absent: branch still resolves (no input delays).
    let first = compile_graph_delays_causal(&mut channels, Some(&mut routes));
    assert!(first.common_latency_ms > 0.0);
    let snapshot = all_delays(&channels, &routes);
    let second = compile_graph_delays_causal(&mut channels, Some(&mut routes));
    assert_eq!(second.common_latency_ms, 0.0);
    assert!(second.advisories.is_empty());
    assert_eq!(all_delays(&channels, &routes), snapshot);
}

fn gain_plugin(gain_db: f64) -> roomeq_model::PluginConfigWrapper {
    roomeq_model::PluginConfigWrapper {
        plugin_type: "gain".to_string(),
        parameters: serde_json::json!({"gain_db": gain_db}),
    }
}

fn eq_plugin(gains_db: &[f64]) -> roomeq_model::PluginConfigWrapper {
    roomeq_model::PluginConfigWrapper {
        plugin_type: "eq".to_string(),
        parameters: serde_json::json!({
            "filters": gains_db
                .iter()
                .map(|gain| serde_json::json!({"db_gain": gain}))
                .collect::<Vec<_>>(),
        }),
    }
}

fn stage_plugin(
    mut plugin: roomeq_model::PluginConfigWrapper,
    stage: &str,
) -> roomeq_model::PluginConfigWrapper {
    plugin.parameters["room_eq_stage"] = serde_json::json!(stage);
    plugin
}

fn convolution_plugin() -> roomeq_model::PluginConfigWrapper {
    roomeq_model::PluginConfigWrapper {
        plugin_type: "convolution".to_string(),
        parameters: serde_json::json!({"ir_file": "sidecar.wav"}),
    }
}

fn chain_with_gains(
    plugins: Vec<roomeq_model::PluginConfigWrapper>,
    drivers: &[(&str, Vec<roomeq_model::PluginConfigWrapper>)],
) -> ChannelDspChain {
    let mut chain = chain_with_drivers(&[], &[]);
    chain.plugins = plugins;
    chain.drivers = Some(
        drivers
            .iter()
            .enumerate()
            .map(|(index, (name, plugins))| roomeq_model::DriverDspChain {
                measured_acoustics: None,
                name: name.to_string(),
                index,
                plugins: plugins.clone(),
                initial_curve: None,
                measured_band_hz: None,
            })
            .collect(),
    );
    chain
}

#[test]
fn electrical_bound_sums_positive_branch_gains() {
    // Route +2, channel eq(+3,-2) + gain(+1.5), driver eq(+1) = 7.5.
    let channels = HashMap::from([
        ("L".to_string(), chain_with_gains(vec![], &[])),
        (
            "Sub".to_string(),
            chain_with_gains(
                vec![
                    stage_plugin(eq_plugin(&[3.0, -2.0]), "post_route"),
                    stage_plugin(gain_plugin(1.5), "post_route"),
                ],
                &[("L-sub", vec![stage_plugin(eq_plugin(&[1.0]), "post_route")])],
            ),
        ),
    ]);
    let routes = vec![route("L", "L-sub", 0.0)];
    let mut routes = routes;
    routes[0].gain_db = 2.0;
    let bound = electrical_boost_bound_db(&channels, Some(&routes), 0.0).unwrap();
    assert!((bound - 7.5).abs() < 1e-9, "bound was {bound}");
}

#[test]
fn correction_strength_respects_fixed_route_headroom_and_signed_eq_gains() {
    let channels = HashMap::from([
        ("L".to_string(), chain_with_gains(vec![], &[])),
        ("R".to_string(), chain_with_gains(vec![], &[])),
        (
            "Sub".to_string(),
            chain_with_gains(
                vec![
                    stage_plugin(eq_plugin(&[10.0, -6.0]), "post_route"),
                    stage_plugin(gain_plugin(2.0), "post_route"),
                ],
                &[
                    ("L-sub", vec![stage_plugin(eq_plugin(&[1.0]), "post_route")]),
                    ("R-sub", vec![stage_plugin(eq_plugin(&[1.0]), "post_route")]),
                ],
            ),
        ),
    ]);
    let mut routes = vec![route("L", "L-sub", 0.0), route("R", "R-sub", 0.0)];
    routes[1].gain_db = 5.0;

    // L allows (8 - fixed 2) / scaled 11 = 6/11. R's larger fixed
    // route trim allows only (8 - fixed 7) / scaled 11 = 1/11.
    let strength =
        correction_strength_for_electrical_ceiling(&channels, Some(&routes), 8.0, 0.0).unwrap();
    assert!(
        (strength - (1.0 / 11.0)).abs() < 1e-14,
        "strength was {strength}"
    );
    let mut candidate = channels.clone();
    scale_eq_gains_for_bound(&mut candidate, strength).unwrap();
    assert!(electrical_boost_bound_db(&candidate, Some(&routes), 0.0).unwrap() <= 8.0);

    let mut above = channels.clone();
    scale_eq_gains_for_bound(&mut above, strength.next_up()).unwrap();
    assert!(electrical_boost_bound_db(&above, Some(&routes), 0.0).unwrap() > 8.0);
}

#[test]
fn routed_electrical_bound_uses_each_self_route_stage_once() {
    let mut chain = chain_with_gains(
        vec![
            stage_plugin(eq_plugin(&[2.0, -1.0]), "pre_route"),
            stage_plugin(gain_plugin(0.5), "pre_route"),
            stage_plugin(eq_plugin(&[3.0]), "post_route"),
            stage_plugin(gain_plugin(0.25), "post_route"),
            stage_plugin(gain_plugin(9.0), "route_owned"),
        ],
        &[],
    );
    chain.channel = "L".into();
    let channels = HashMap::from([("L".to_string(), chain)]);
    let bound = electrical_boost_bound_db(&channels, Some(&[route("L", "L", 0.0)]), 0.0)
        .expect("tagged route bound");
    assert!((bound - 5.75).abs() < 1e-9, "bound was {bound}");
}

#[test]
fn routed_electrical_bound_uses_input_and_output_owners_and_route_gain_once() {
    let mut input = chain_with_gains(
        vec![
            stage_plugin(gain_plugin(0.5), "pre_route"),
            stage_plugin(eq_plugin(&[2.0]), "pre_route"),
            stage_plugin(eq_plugin(&[9.0]), "post_route"),
        ],
        &[],
    );
    input.channel = "L".into();
    let mut output = chain_with_gains(
        vec![
            stage_plugin(gain_plugin(8.0), "pre_route"),
            stage_plugin(gain_plugin(0.5), "post_route"),
            stage_plugin(eq_plugin(&[3.0]), "post_route"),
        ],
        &[],
    );
    output.channel = "Sub".into();
    let channels = HashMap::from([("L".to_string(), input), ("Sub".to_string(), output)]);
    let mut redirected = route("L", "Sub", 0.0);
    redirected.gain_db = 1.25;
    let bound =
        electrical_boost_bound_db(&channels, Some(&[redirected]), 0.0).expect("tagged route bound");
    assert!((bound - 7.25).abs() < 1e-9, "bound was {bound}");
}

#[test]
fn electrical_bound_excludes_applied_lfe_playback_calibration() {
    // LFE route gain 13 = +10 dB standardized playback calibration
    // (opted into the chain) + 3 dB sub output gain. Only the
    // non-calibration remainder counts toward the correction boost
    // backstop; redirected-bass routes keep counting their full gain.
    let mut input = chain_with_gains(vec![stage_plugin(eq_plugin(&[1.0]), "pre_route")], &[]);
    input.channel = "LFE".into();
    let mut output = chain_with_gains(vec![stage_plugin(eq_plugin(&[2.0]), "post_route")], &[]);
    output.channel = "Sub".into();
    let channels = HashMap::from([("LFE".to_string(), input), ("Sub".to_string(), output)]);
    let mut lfe = route("LFE", "Sub", 0.0);
    lfe.route_kind = "lfe_lowpass_to_sub".into();
    lfe.gain_db = 13.0;
    let with_calibration =
        electrical_boost_bound_db(&channels, Some(std::slice::from_ref(&lfe)), 10.0)
            .expect("lfe bound");
    assert!(
        (with_calibration - 6.0).abs() < 1e-9,
        "bound was {with_calibration}"
    );
    let without = electrical_boost_bound_db(&channels, Some(&[lfe]), 0.0).expect("lfe bound");
    assert!((without - 16.0).abs() < 1e-9, "bound was {without}");
}

#[test]
fn routed_electrical_bound_refuses_unknown_plugin_ownership() {
    let mut input = chain_with_gains(vec![gain_plugin(1.0)], &[]);
    input.channel = "L".into();
    let mut output = chain_with_gains(vec![stage_plugin(gain_plugin(1.0), "post_route")], &[]);
    output.channel = "Sub".into();
    let channels = HashMap::from([("L".to_string(), input), ("Sub".to_string(), output)]);
    assert_eq!(
        electrical_boost_bound_db(&channels, Some(&[route("L", "Sub", 0.0)]), 0.0),
        None
    );
}

#[test]
fn correction_strength_refuses_zero_strength_overage_and_keeps_safe_full_strength() {
    let fixed_overage = HashMap::from([(
        "L".to_string(),
        chain_with_gains(vec![gain_plugin(9.0), eq_plugin(&[2.0])], &[]),
    )]);
    assert_eq!(
        correction_strength_for_electrical_ceiling(&fixed_overage, None, 8.0, 0.0),
        None
    );

    let already_safe = HashMap::from([(
        "L".to_string(),
        chain_with_gains(vec![gain_plugin(1.0), eq_plugin(&[2.0, -5.0])], &[]),
    )]);
    assert_eq!(
        correction_strength_for_electrical_ceiling(&already_safe, None, 8.0, 0.0),
        Some(1.0)
    );
}

#[test]
fn electrical_bound_excludes_convolution_branches() {
    let channels = HashMap::from([
        (
            "L".to_string(),
            chain_with_gains(vec![convolution_plugin()], &[]),
        ),
        (
            "R".to_string(),
            chain_with_gains(vec![gain_plugin(4.0)], &[]),
        ),
    ]);
    // L unevaluable (taps), R bounds 4.0.
    let bound = electrical_boost_bound_db(&channels, None, 0.0).unwrap();
    assert!((bound - 4.0).abs() < 1e-9, "bound was {bound}");
    // All-convolution graphs report None rather than zero.
    let fir_only = HashMap::from([(
        "L".to_string(),
        chain_with_gains(vec![convolution_plugin()], &[]),
    )]);
    assert_eq!(electrical_boost_bound_db(&fir_only, None, 0.0), None);
}

#[test]
fn electrical_bound_takes_branch_maximum() {
    let channels = HashMap::from([
        (
            "L".to_string(),
            chain_with_gains(vec![gain_plugin(2.0)], &[]),
        ),
        (
            "R".to_string(),
            chain_with_gains(vec![gain_plugin(6.0)], &[]),
        ),
    ]);
    let bound = electrical_boost_bound_db(&channels, None, 0.0).unwrap();
    assert!((bound - 6.0).abs() < 1e-9, "bound was {bound}");
}
