#[test]
fn select_topology_route_stereo_2_0() {
    let speakers = stereo_speakers();
    let system = SystemConfig {
        model: SystemModel::Stereo,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
        ]),
        subwoofers: None,
        bass_management: None,
        ..Default::default()
    };
    let config = base_room_config(speakers, Some(system));
    let route = select_topology_route(&config, &observer_none()).unwrap();
    assert_eq!(route, TopologyRoute::Stereo2_0);
}

#[test]
fn select_topology_route_stereo_2_1() {
    let mut speakers = stereo_speakers();
    speakers.insert(
        "sub".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    let system = SystemConfig {
        model: SystemModel::Stereo,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
            ("Sub".to_string(), "sub".to_string()),
        ]),
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::Single,
            crossover: None,
            routing: Default::default(),
            outputs: vec![roomeq_model::SubwooferOutput {
                id: "sub".to_string(),
                speaker: "sub".to_string(),
            }],
        }),
        bass_management: None,
        ..Default::default()
    };
    let config = base_room_config(speakers, Some(system));
    let route = select_topology_route(&config, &observer_none()).unwrap();
    assert_eq!(route, TopologyRoute::Stereo2_1);
}

#[test]
fn select_topology_route_home_cinema_with_sub() {
    let mut speakers = stereo_speakers();
    speakers.insert(
        "center".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    speakers.insert(
        "lfe".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    let system = SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
            ("Center".to_string(), "center".to_string()),
        ]),
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::Single,
            crossover: None,
            routing: Default::default(),
            outputs: vec![roomeq_model::SubwooferOutput {
                id: "lfe".to_string(),
                speaker: "lfe".to_string(),
            }],
        }),
        bass_management: None,
        ..Default::default()
    };
    let config = base_room_config(speakers, Some(system));
    let route = select_topology_route(&config, &observer_none()).unwrap();
    assert_eq!(route, TopologyRoute::HomeCinema);
}

#[test]
fn select_topology_route_home_cinema_keeps_mso_bass_output_on_routed_path() {
    let mut speakers = stereo_speakers();
    speakers.insert(
        "center".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    speakers.insert(
        "lfe".to_string(),
        SpeakerConfig::MultiSub(roomeq_model::MultiSubGroup {
            name: "lfe_mso".to_string(),
            speaker_name: None,
            subwoofers: vec![
                MeasurementSource::InMemory(flat_curve()),
                MeasurementSource::InMemory(flat_curve()),
            ],
            allpass_optimization: false,
            joint_optimization: false,
        }),
    );
    let system = SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
            ("Center".to_string(), "center".to_string()),
        ]),
        subwoofers: Some(SubwooferSystemConfig {
            config: SubwooferStrategy::Mso,
            crossover: None,
            routing: Default::default(),
            outputs: vec![roomeq_model::SubwooferOutput {
                id: "lfe".to_string(),
                speaker: "lfe".to_string(),
            }],
        }),
        bass_management: None,
        ..Default::default()
    };
    let mut config = base_room_config(speakers, Some(system));

    let route = select_topology_route(&config, &observer_none()).unwrap();

    assert_eq!(route, TopologyRoute::HomeCinema);

    config.speakers.insert(
        "left".to_string(),
        SpeakerConfig::MultiSub(roomeq_model::MultiSubGroup {
            name: "invalid_multidriver_main".to_string(),
            speaker_name: None,
            subwoofers: vec![MeasurementSource::InMemory(flat_curve())],
            allpass_optimization: false,
            joint_optimization: false,
        }),
    );
    assert_eq!(
        select_topology_route(&config, &observer_none()).unwrap(),
        TopologyRoute::Generic,
        "only the designated home-cinema bass output may bypass the generic multi-driver route"
    );
}

#[test]
fn select_topology_route_home_cinema_without_sub() {
    let mut speakers = stereo_speakers();
    speakers.insert(
        "center".to_string(),
        SpeakerConfig::Single(MeasurementSource::InMemory(flat_curve())),
    );
    let system = SystemConfig {
        model: SystemModel::HomeCinema,
        speakers: HashMap::from([
            ("L".to_string(), "left".to_string()),
            ("R".to_string(), "right".to_string()),
            ("Center".to_string(), "center".to_string()),
        ]),
        subwoofers: None,
        bass_management: None,
        ..Default::default()
    };
    let config = base_room_config(speakers, Some(system));
    let route = select_topology_route(&config, &observer_none()).unwrap();
    assert_eq!(route, TopologyRoute::HomeCinema);
}

