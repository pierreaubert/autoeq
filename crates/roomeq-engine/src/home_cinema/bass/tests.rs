
use super::bass_management_report;
use super::bass_management_routing_graph;
use super::helpers::select_stereo_bass_candidate;
use super::simulate_bass_bus_headroom;

use super::*;
use roomeq_model::{
    BassManagementConfig, CrossoverConfig, SubwooferStrategy, SubwooferSystemConfig, SystemModel,
};

fn routed_home_cinema_config() -> RoomConfig {
    RoomConfig {
        system: Some(SystemConfig {
            model: SystemModel::HomeCinema,
            speakers: HashMap::from([
                ("L".to_string(), "left_measurement".to_string()),
                ("LFE".to_string(), "sub_measurement".to_string()),
            ]),
            subwoofers: Some(SubwooferSystemConfig {
                config: SubwooferStrategy::Single,
                crossover: Some("bass_xover".to_string().into()),
                routing: Default::default(),
                outputs: Vec::new(),
            }),
            bass_management: Some(BassManagementConfig::default()),
            ..SystemConfig::default()
        }),
        crossovers: Some(HashMap::from([(
            "bass_xover".to_string(),
            CrossoverConfig {
                crossover_type: "LR24".to_string(),
                frequency: None,
                frequencies: None,
                frequency_range: Some((60.0, 120.0)),
            },
        )])),
        ..RoomConfig::default()
    }
}

#[test]
fn dba_fallback_retains_array_roles_without_inventing_controls() {
    let mut config = routed_home_cinema_config();
    let source = roomeq_model::MeasurementSource::InMemory(roomeq_model::Curve {
        freq: ndarray::array![20.0, 80.0, 200.0],
        spl: ndarray::array![80.0, 80.0, 80.0],
        phase: Some(ndarray::array![0.0, 0.0, 0.0]),
        ..Default::default()
    });
    config.speakers.insert(
        "array".into(),
        roomeq_model::SpeakerConfig::Dba(roomeq_model::DBAConfig {
            name: "array".into(),
            speaker_name: None,
            front: vec![source.clone(); 2],
            rear: vec![source; 2],
        }),
    );
    let subwoofers = config.system.as_mut().unwrap().subwoofers.as_mut().unwrap();
    subwoofers.config = SubwooferStrategy::Dba;
    subwoofers.outputs = ["Sub1", "Sub10", "Sub2", "Sub3"]
        .into_iter()
        .map(|id| roomeq_model::SubwooferOutput {
            id: id.into(),
            speaker: "array".into(),
        })
        .collect();
    let report = bass_management_report(&config, None, false).unwrap();
    assert_eq!(report.sub_outputs.len(), 4);
    for output in report.sub_outputs {
        let expected = match output.output_role.as_str() {
            "Sub1" | "Sub10" => "dba_front",
            "Sub2" | "Sub3" => "dba_rear",
            other => panic!("unexpected physical output {other}"),
        };
        assert_eq!(output.strategy_source, expected, "{}", output.output_role);
        assert_eq!(output.gain_db, 0.0);
        assert_eq!(output.delay_ms, 0.0);
        assert!(!output.polarity_inverted);
    }
}

#[test]
fn lfe_playback_gain_is_reported_not_inserted_by_default() {
    let config = routed_home_cinema_config();
    let graph = bass_management_routing_graph(&config, None).expect("routing graph");
    let lfe_routes: Vec<_> = graph
        .routes
        .iter()
        .filter(|route| route.route_kind == "lfe_lowpass_to_sub")
        .collect();
    assert!(
        !lfe_routes.is_empty(),
        "fixture must route LFE to the sub output"
    );
    for route in &lfe_routes {
        assert_eq!(
            route.gain_db, 0.0,
            "default config reports LFE gain in metadata; inserting it would \
                 double it on top of downstream playback gain"
        );
    }

    let mut opted = config;
    opted
        .system
        .as_mut()
        .expect("system")
        .bass_management
        .as_mut()
        .expect("bass management")
        .apply_lfe_gain_to_chain = true;
    let graph = bass_management_routing_graph(&opted, None).expect("routing graph");
    for route in graph
        .routes
        .iter()
        .filter(|route| route.route_kind == "lfe_lowpass_to_sub")
    {
        // Matches the documented `default_lfe_playback_gain_db` (10 dB).
        assert_eq!(
            route.gain_db, 10.0,
            "explicit opt-in inserts the playback gain into the chain"
        );
    }
}

#[test]
fn common_bass_matching_gain_preserves_lfe_reference_and_relative_driver_controls() {
    let mut config = routed_home_cinema_config();
    let outputs = [6.0, 4.0]
        .into_iter()
        .enumerate()
        .map(|(index, gain_db)| BassManagementSubOutputReport {
            output_role: format!("sub{index}"),
            gain_db,
            delay_ms: index as f64,
            polarity_inverted: index == 1,
            strategy_source: "mso".into(),
            headroom_contribution_db: 0.0,
            selected_low_pass_hz: None,
        })
        .collect::<Vec<_>>();
    let optimization =
        crate::bass_management::joint_bass_management_report_from_parts(&[], &[], &outputs);
    for playback_gain in [0.0, 10.0] {
        config
            .system
            .as_mut()
            .unwrap()
            .bass_management
            .as_mut()
            .unwrap()
            .apply_lfe_gain_to_chain = playback_gain != 0.0;
        let graph = bass_management_routing_graph(&config, Some(&optimization)).unwrap();
        for (index, output) in outputs.iter().enumerate() {
            let lfe = graph
                .routes
                .iter()
                .find(|route| {
                    route.source_channel == "LFE" && route.destination == output.output_role
                })
                .unwrap();
            let redirected = graph
                .routes
                .iter()
                .find(|route| {
                    route.source_channel == "L" && route.destination == output.output_role
                })
                .unwrap();
            assert_eq!(lfe.gain_db, playback_gain - 2.0 * index as f64);
            assert_eq!(redirected.gain_db, output.gain_db);
            assert_eq!(lfe.delay_ms, output.delay_ms);
            assert_eq!(lfe.polarity_inverted, output.polarity_inverted);
            assert!((lfe.gain_linear - 10.0_f64.powf(lfe.gain_db / 20.0)).abs() < 1e-12);
        }
    }
}

#[test]
fn physical_sub_outputs_are_not_promoted_to_logical_inputs() {
    let config = routed_home_cinema_config();
    let outputs: Vec<_> = ["sub_a", "sub_b"]
        .into_iter()
        .map(|name| BassManagementSubOutputReport {
            output_role: name.into(),
            gain_db: 0.0,
            delay_ms: 0.0,
            polarity_inverted: false,
            strategy_source: "mso".into(),
            headroom_contribution_db: 0.0,
            selected_low_pass_hz: None,
        })
        .collect();
    let optimization =
        crate::bass_management::joint_bass_management_report_from_parts(&[], &[], &outputs);
    let graph = bass_management_routing_graph(&config, Some(&optimization)).unwrap();
    for name in ["sub_a", "sub_b"] {
        assert!(graph.output_channels.iter().any(|output| output == name));
        assert!(
            !graph.input_channels.iter().any(|input| input == name),
            "physical output {name} became a source with no playback branches"
        );
    }
    for route in &graph.routes {
        assert_eq!(
            graph.input_channels[route.source_index],
            route.source_channel
        );
        assert_eq!(
            graph.output_channels[route.destination_index],
            route.destination
        );
    }
    assert!(graph.input_channels.iter().all(|input| {
        graph
            .routes
            .iter()
            .any(|route| &route.source_channel == input)
    }));
}

#[test]
fn routing_graph_uses_per_source_route_alignment() {
    let config = routed_home_cinema_config();
    let groups = vec![BassManagementGroupReport {
        group_id: "lcr".to_string(),
        roles: vec!["L".to_string()],
        crossover_type: "LR24".to_string(),
        selected_crossover_hz: Some(80.0),
        configured_crossover_hz: Some(80.0),
        main_delay_ms: 1.0,
        bass_route_delay_ms: 2.0,
        polarity_inverted: false,
        trim_db: -1.0,
        objective_before: None,
        objective_after: None,
        selected_sub_low_pass_hz: Vec::new(),
        advisories: Vec::new(),
    }];
    let sources = vec![BassManagementSourceReport {
        source_channel: "L".to_string(),
        group_id: "lcr".to_string(),
        main_delay_ms: 3.0,
        bass_route_delay_ms: 4.0,
        polarity_inverted: true,
        trim_db: -5.0,
        objective_before: Some(2.0),
        objective_after: Some(1.0),
        accepted: true,
        safety_restored: false,
        advisories: Vec::new(),
    }];
    let outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".to_string(),
        gain_db: -2.0,
        delay_ms: 0.5,
        polarity_inverted: false,
        strategy_source: "single".to_string(),
        headroom_contribution_db: -2.0,
        selected_low_pass_hz: None,
    }];
    let optimization = crate::bass_management::joint_bass_management_report_from_parts(
        &groups, &sources, &outputs,
    );
    let graph = bass_management_routing_graph(&config, Some(&optimization)).unwrap();
    let main = graph
        .routes
        .iter()
        .find(|route| route.source_channel == "L" && route.route_kind == "main_highpass_to_self")
        .unwrap();
    let bass = graph
        .routes
        .iter()
        .find(|route| {
            route.source_channel == "L" && route.route_kind == "redirected_bass_lowpass_to_sub"
        })
        .unwrap();
    assert_eq!(main.delay_ms, 3.0);
    assert_eq!(bass.delay_ms, 4.5);
    assert_eq!(bass.gain_db, -7.0);
    assert!(bass.polarity_inverted);
}

#[test]
fn driver_low_pass_owns_redirected_cutoff_without_removing_lfe_low_pass() {
    let config = routed_home_cinema_config();
    let outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".into(),
        gain_db: 0.0,
        delay_ms: 0.0,
        polarity_inverted: false,
        strategy_source: "mso".into(),
        headroom_contribution_db: 0.0,
        selected_low_pass_hz: Some(95.0),
    }];
    let optimization =
        crate::bass_management::joint_bass_management_report_from_parts(&[], &[], &outputs);
    let graph = bass_management_routing_graph(&config, Some(&optimization)).unwrap();
    let bass = graph
        .routes
        .iter()
        .find(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
        .unwrap();
    let main = graph
        .routes
        .iter()
        .find(|route| route.route_kind == "main_highpass_to_self")
        .unwrap();
    let lfe = graph
        .routes
        .iter()
        .find(|route| route.route_kind == "lfe_lowpass_to_sub")
        .unwrap();
    assert_eq!(bass.low_pass_hz, None);
    assert!(main.high_pass_hz.is_some());
    assert_eq!(lfe.low_pass_hz, Some(120.0));
}

#[test]
fn routing_graph_uses_reverted_per_source_route_snapshot() {
    let config = routed_home_cinema_config();
    let groups = vec![BassManagementGroupReport {
        group_id: "lcr".to_string(),
        roles: vec!["L".to_string()],
        crossover_type: "LR24".to_string(),
        selected_crossover_hz: Some(80.0),
        configured_crossover_hz: Some(80.0),
        main_delay_ms: 1.0,
        bass_route_delay_ms: 2.0,
        polarity_inverted: false,
        trim_db: -1.0,
        objective_before: None,
        objective_after: None,
        selected_sub_low_pass_hz: Vec::new(),
        advisories: Vec::new(),
    }];
    let sources = vec![BassManagementSourceReport {
        source_channel: "L".to_string(),
        group_id: "lcr".to_string(),
        main_delay_ms: 3.0,
        bass_route_delay_ms: 4.0,
        polarity_inverted: true,
        trim_db: -5.0,
        objective_before: Some(1.0),
        objective_after: Some(2.0),
        accepted: false,
        safety_restored: false,
        advisories: vec!["source_route_candidate_rejected".to_string()],
    }];
    let outputs = vec![BassManagementSubOutputReport {
        output_role: "LFE".to_string(),
        gain_db: -2.0,
        delay_ms: 0.5,
        polarity_inverted: false,
        strategy_source: "single".to_string(),
        headroom_contribution_db: -2.0,
        selected_low_pass_hz: None,
    }];
    let optimization = crate::bass_management::joint_bass_management_report_from_parts(
        &groups, &sources, &outputs,
    );

    let graph = bass_management_routing_graph(&config, Some(&optimization)).unwrap();
    let main = graph
        .routes
        .iter()
        .find(|route| route.source_channel == "L" && route.route_kind == "main_highpass_to_self")
        .unwrap();
    let bass = graph
        .routes
        .iter()
        .find(|route| {
            route.source_channel == "L" && route.route_kind == "redirected_bass_lowpass_to_sub"
        })
        .unwrap();

    assert_eq!(main.delay_ms, 3.0);
    assert_eq!(bass.delay_ms, 4.5);
    assert_eq!(bass.gain_db, -7.0);
    assert!(bass.polarity_inverted);
}

#[test]
fn lfe_programme_cutoff_is_independent_from_speaker_crossover() {
    let config = routed_home_cinema_config();
    let graph = bass_management_routing_graph(&config, None).unwrap();
    let lfe_route = graph
        .routes
        .iter()
        .find(|route| route.route_kind == "lfe_lowpass_to_sub")
        .unwrap();
    let redirected_route = graph
        .routes
        .iter()
        .find(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
        .unwrap();

    assert_eq!(lfe_route.low_pass_hz, Some(120.0));
    assert_ne!(lfe_route.low_pass_hz, redirected_route.low_pass_hz);

    let report = bass_management_report(&config, None, false).unwrap();
    assert_eq!(report.lfe.unwrap().low_pass_hz, 120.0);
    assert_eq!(
        report
            .signal_flow
            .iter()
            .find(|entry| entry.source_channel == "LFE")
            .unwrap()
            .low_pass_hz,
        Some(120.0)
    );
}

#[test]
fn headroom_simulation_applies_logical_input_trims() {
    let config = routed_home_cinema_config();
    let mut graph = bass_management_routing_graph(&config, None).unwrap();
    let model = BassHeadroomModelConfig::default();
    let before = simulate_bass_bus_headroom(Some(&graph), &model, 6.0, 48_000.0).unwrap();

    graph.input_trim_db = graph
        .input_channels
        .iter()
        .map(|channel| (channel.clone(), -6.0))
        .collect();
    let after = simulate_bass_bus_headroom(Some(&graph), &model, 6.0, 48_000.0).unwrap();

    assert!((before.coherent_peak_gain_db - after.coherent_peak_gain_db - 6.0).abs() < 1e-9);
    assert!((before.rms_bus_gain_db - after.rms_bus_gain_db - 6.0).abs() < 1e-9);
}

#[test]
fn stereo_21_uses_headroom_safe_mono_fold_without_lfe_input() {
    let mut config = RoomConfig {
        system: Some(SystemConfig {
            model: SystemModel::Stereo,
            speakers: HashMap::from([
                ("L".to_string(), "left".to_string()),
                ("R".to_string(), "right".to_string()),
            ]),
            subwoofers: Some(SubwooferSystemConfig {
                config: SubwooferStrategy::Single,
                routing: Default::default(),
                outputs: vec![roomeq_model::SubwooferOutput {
                    id: "Sub1".to_string(),
                    speaker: "sub".to_string(),
                }],
                crossover: Some(roomeq_model::SubwooferCrossoverRef::PerSub(vec![
                    "bass_xover".to_string(),
                ])),
            }),
            bass_management: Some(BassManagementConfig::default()),
            ..SystemConfig::default()
        }),
        crossovers: Some(HashMap::from([(
            "bass_xover".to_string(),
            CrossoverConfig {
                crossover_type: "LR24".to_string(),
                frequency: Some(80.0),
                frequencies: None,
                frequency_range: None,
            },
        )])),
        ..RoomConfig::default()
    };
    config.version = "3.0.0".to_string();

    let graph = bass_management_routing_graph(&config, None).unwrap();
    assert_eq!(graph.input_channels, ["L", "R"]);
    assert!(!graph.input_channels.iter().any(|channel| channel == "LFE"));
    let bass_routes = graph
        .routes
        .iter()
        .filter(|route| route.route_kind == "redirected_bass_lowpass_to_sub")
        .collect::<Vec<_>>();
    assert_eq!(bass_routes.len(), 2);
    assert!(
        bass_routes
            .iter()
            .all(|route| (route.matrix_gain - 0.5).abs() < 1e-12)
    );
    let stereo = graph.stereo_routing.unwrap();
    assert_eq!(stereo.selected_topology, StereoBassTopology::DualMono);
    assert_eq!(stereo.matrix, vec![vec![0.5, 0.5]]);
}

#[test]
fn stereo_candidate_selection_uses_headroom_then_stable_topology_order() {
    let candidate = |topology, headroom_margin_db| StereoBassRoutingCandidateReport {
        topology,
        objective: Some(1.0),
        rejection_reason: None,
        headroom_margin_db,
        matrix: Vec::new(),
    };
    let candidates = vec![
        candidate(StereoBassTopology::DualMono, 5.0),
        candidate(StereoBassTopology::CrossedPair, 6.0),
        candidate(StereoBassTopology::DirectPair, 6.0),
    ];
    assert_eq!(
        select_stereo_bass_candidate(&candidates).unwrap().topology,
        StereoBassTopology::DirectPair
    );
}

#[test]
fn stereo_candidate_selection_accepts_each_objective_winner_and_skips_rejections() {
    let topologies = [
        StereoBassTopology::DirectPair,
        StereoBassTopology::CrossedPair,
        StereoBassTopology::DualMono,
    ];
    for winner in topologies {
        let candidates = topologies
            .into_iter()
            .map(|topology| StereoBassRoutingCandidateReport {
                topology,
                objective: Some(if topology == winner { 1.0 } else { 2.0 }),
                rejection_reason: (topology == winner
                    && topology == StereoBassTopology::CrossedPair)
                    .then(|| "synthetic_serialized_replay_rejection".to_string()),
                headroom_margin_db: 6.0,
                matrix: Vec::new(),
            })
            .collect::<Vec<_>>();
        let selected = select_stereo_bass_candidate(&candidates).unwrap();
        if winner == StereoBassTopology::CrossedPair {
            assert_eq!(selected.topology, StereoBassTopology::DirectPair);
        } else {
            assert_eq!(selected.topology, winner);
        }
    }

    let crossed_wins = topologies
        .into_iter()
        .map(|topology| StereoBassRoutingCandidateReport {
            topology,
            objective: Some(if topology == StereoBassTopology::CrossedPair {
                1.0
            } else {
                2.0
            }),
            rejection_reason: None,
            headroom_margin_db: 6.0,
            matrix: Vec::new(),
        })
        .collect::<Vec<_>>();
    assert_eq!(
        select_stereo_bass_candidate(&crossed_wins)
            .unwrap()
            .topology,
        StereoBassTopology::CrossedPair
    );
}
