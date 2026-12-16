use super::helpers::temporal_replay_inputs;
use super::helpers::without_common_post_eq;

#[test]
fn dedup_trial_parameters_keeps_first_occurrence() {
    let deduped = super::dedup_trial_parameters(vec![
        (0.75, 0.75, "output", 0.0),
        (0.5, 0.5, "output", 0.0),
        (0.75, 0.75, "output", 0.0),
        (0.75, 0.75, "common", 0.0),
    ]);
    assert_eq!(
        deduped,
        vec![
            (0.75, 0.75, "output", 0.0),
            (0.5, 0.5, "output", 0.0),
            (0.75, 0.75, "common", 0.0),
        ]
    );
}

#[test]
fn deployed_acceptance_comparison_detects_physical_target_mutation() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let curve = crate::test_fixtures::flat_curve();
    result
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target = Some(roomeq_model::PhysicalCorrectionTarget {
        curve: (&curve).into(),
        measurement_alignment_gain_db: 3.0,
    });
    let snapshot = configured_acceptance_graph(&result);
    let mut gain_changed = result.clone();
    gain_changed
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target
        .as_mut()
        .unwrap()
        .measurement_alignment_gain_db = -3.0;
    assert_ne!(configured_acceptance_graph(&gain_changed), snapshot);
    let mut target_changed = result.clone();
    target_changed
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target
        .as_mut()
        .unwrap()
        .curve
        .spl[1] += 1.0;
    assert_ne!(configured_acceptance_graph(&target_changed), snapshot);
    let mut removed = result.clone();
    removed
        .channels
        .get_mut("L")
        .unwrap()
        .physical_correction_target = None;
    assert_ne!(configured_acceptance_graph(&removed), snapshot);
    assert_eq!(configured_acceptance_graph(&result), snapshot);
}

use super::*;

#[test]
fn temporal_reuse_requires_unchanged_chain_measurement_and_fir() {
    let (result, _) = fixture();
    let original = temporal_replay_inputs(&result);
    let mut changed = result.clone();
    changed
        .channels
        .get_mut("L")
        .unwrap()
        .plugins
        .push(roomeq_engine::output::create_gain_plugin(-1.0));
    assert_ne!(original, temporal_replay_inputs(&changed));
    let mut changed = result.clone();
    changed
        .channel_results
        .get_mut("L")
        .unwrap()
        .initial_curve
        .spl[0] += 1.0;
    assert_ne!(original, temporal_replay_inputs(&changed));
    let mut changed = result.clone();
    changed.channel_results.get_mut("L").unwrap().fir_coeffs = Some(vec![0.5, 0.5]);
    assert_ne!(original, temporal_replay_inputs(&changed));
    let mut report_only = result.clone();
    report_only.metadata.stage_outcomes.clear();
    assert_eq!(original, temporal_replay_inputs(&report_only));
}

#[test]
fn without_post_eq_retains_prior_eq_routing_and_sub_correction() {
    let (mut result, mut config) = fixture();
    config.system = Some(
        serde_json::from_value(serde_json::json!({
            "model": "stereo", "speakers": {"L": "L", "R": "R"},
            "subwoofers": {"strategy": "mso", "crossover": "xo",
                "outputs": [{"id": "Sub1", "speaker": "sub"}]}
        }))
        .unwrap(),
    );
    config.crossovers = Some(
        serde_json::from_value(serde_json::json!({
            "xo": {"type": "LR24", "frequency": 80.0}
        }))
        .unwrap(),
    );
    result.metadata.bass_management =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false);
    assert!(
        result
            .metadata
            .bass_management
            .as_ref()
            .unwrap()
            .routing_graph
            .is_some()
    );
    let filter = math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        80.0,
        48_000.0,
        1.0,
        6.0,
    );
    let prior = roomeq_engine::topology::mark_plugin_stage(
        roomeq_engine::output::create_labeled_eq_plugin(
            std::slice::from_ref(&filter),
            "room_eq_correction",
        ),
        "pre_route",
    );
    let crossover = roomeq_engine::topology::mark_route_owned_plugin(
        roomeq_engine::output::create_crossover_plugin("LR24", 80.0, "high"),
    );
    let optional = roomeq_engine::topology::mark_plugin_stage(
        roomeq_engine::output::create_labeled_eq_plugin(std::slice::from_ref(&filter), "post_eq"),
        "pre_route",
    );
    let physical = roomeq_engine::topology::mark_plugin_stage(
        roomeq_engine::output::create_labeled_eq_plugin(std::slice::from_ref(&filter), "post_eq"),
        "post_route",
    );
    result.channels.get_mut("L").unwrap().plugins =
        vec![prior.clone(), crossover.clone(), optional, physical.clone()];
    result.channel_results.get_mut("L").unwrap().biquads = vec![filter];
    let before = serde_json::to_value(&result.channels).unwrap();
    let candidate =
        without_common_post_eq(&result).expect("common Post-EQ gets an explicit alternative");
    assert_eq!(
        serde_json::to_value(&candidate.channels["L"].plugins).unwrap(),
        serde_json::to_value(vec![prior, crossover, physical]).unwrap()
    );
    assert!(candidate.channel_results["L"].biquads.is_empty());
    assert_eq!(serde_json::to_value(&result.channels).unwrap(), before);
    assert!(without_common_post_eq(&candidate).is_none());
    result.metadata.bass_management = None;
    assert!(without_common_post_eq(&result).is_none());
}

#[test]
fn identity_definition_matches_primary_check_thresholds() {
    let mut metrics = roomeq_model::CorrectionMetricSummary {
        auditory_frequency_measure: "erb_rate".to_string(),
        pre_target_weighted_rms_db: 1.0,
        post_target_weighted_rms_db: 1.0,
        improvement_db: 0.0,
        improvement_ratio: 0.0,
        post_p95_abs_residual_db: 1.0,
        post_worst_abs_residual_db: 1.0,
        correction_rms_db: 0.0,
        max_abs_correction_db: 0.0,
    };
    assert!(super::is_identity_correction(&metrics));
    metrics.correction_rms_db = 1e-5;
    assert!(!super::is_identity_correction(&metrics));
    metrics.correction_rms_db = 0.0;
    metrics.max_abs_correction_db = 1e-5;
    assert!(!super::is_identity_correction(&metrics));
}

fn fixture() -> (RoomOptimizationResult, RoomConfig) {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let mut curve = result.channel_results["L"].initial_curve.clone();
    curve.freq = ndarray::Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 256);
    curve.spl = ndarray::Array1::from_elem(256, 80.0);
    curve.phase = Some(ndarray::Array1::zeros(256));
    let channel = result.channel_results.get_mut("L").unwrap();
    channel.initial_curve = curve.clone();
    channel.final_curve = curve.clone();
    let chain = result.channels.get_mut("L").unwrap();
    chain.initial_curve = Some((&curve).into());
    chain.final_curve = Some((&curve).into());
    chain.target_curve = Some((&curve).into());
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 20000.0;
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(MeasurementSource::InMemory(curve)),
    );
    (result, config)
}

pub(super) fn implicit_lfe_fixture() -> (RoomOptimizationResult, RoomConfig) {
    let (mut result, mut config) = fixture();
    result.channels.get_mut("L").unwrap().plugins.clear();
    let mut sub = result.channels["L"].clone();
    sub.channel = "Sub1".into();
    result.channels.insert("Sub1".into(), sub);
    config
        .speakers
        .insert("sub".into(), config.speakers["L"].clone());
    config.system = Some(roomeq_model::SystemConfig {
        model: roomeq_model::SystemModel::HomeCinema,
        speakers: HashMap::from([("L".into(), "L".into())]),
        subwoofers: Some(roomeq_model::SubwooferSystemConfig {
            config: roomeq_model::SubwooferStrategy::Single,
            routing: Default::default(),
            outputs: vec![roomeq_model::SubwooferOutput {
                id: "Sub1".into(),
                speaker: "sub".into(),
            }],
            crossover: Some("bass".to_string().into()),
        }),
        bass_management: Some(roomeq_model::BassManagementConfig::default()),
        ..Default::default()
    });
    config.crossovers = Some(HashMap::from([(
        "bass".into(),
        roomeq_model::CrossoverConfig {
            crossover_type: "LR24".into(),
            frequency: Some(80.0),
            frequencies: None,
            frequency_range: None,
        },
    )]));
    result.metadata.bass_management =
        roomeq_engine::home_cinema::bass_management_report(&config, None, false);
    assert!(result.metadata.bass_management.is_some());
    assert!(!result.channels.contains_key("LFE"));
    (result, config)
}

