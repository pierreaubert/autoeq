
use crate::room_optimization::seat_replay;
use ndarray::Array1;
use roomeq_model::ReportOutcome;
use roomeq_model::RoomConfig;
use roomeq_model::SpeakerConfig;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;

use super::evidence::evidence;
use super::location::apply;
use super::location::inventory;
use super::location::without;
use super::helpers::REPORT_KEY;
use super::helpers::processing;
use super::helpers::validate_trial;

#[test]
fn native_accepted_pruning_cannot_cross_configured_benefit_floor() {
    use math_audio_iir_fir::{Biquad, BiquadFilterType};
    let mut trial = crate::test_fixtures::single_channel_room_result("L");
    let mut target = trial.channel_results["L"].initial_curve.clone();
    target.freq = Array1::logspace(10.0, 20.0_f64.log10(), 20000.0_f64.log10(), 256);
    target.spl = Array1::from_elem(256, 80.0);
    target.phase = Some(Array1::zeros(256));
    let peak = Biquad::new(BiquadFilterType::Peak, 1000.0, 48000.0, 1.0, 6.0);
    let cut = Biquad::new(BiquadFilterType::Peak, 1000.0, 48000.0, 1.0, -6.0);
    let response =
        autoeq_core::response::compute_peq_complex_response(&[peak], &target.freq, 48000.0);
    let measured = autoeq_core::response::apply_complex_response(&target, &response);
    let channel = trial.channel_results.get_mut("L").unwrap();
    channel.initial_curve = measured.clone();
    channel.final_curve = target.clone();
    channel.biquads = vec![cut.clone()];
    let chain = trial.channels.get_mut("L").unwrap();
    chain.initial_curve = Some((&measured).into());
    chain.final_curve = Some((&target).into());
    chain.target_curve = Some((&target).into());
    chain.plugins = vec![roomeq_engine::output::create_eq_plugin(&[cut])];
    let mut config = RoomConfig::default();
    config.optimizer.min_freq = 20.0;
    config.optimizer.max_freq = 20000.0;
    config.speakers.insert(
        "L".into(),
        SpeakerConfig::Single(roomeq_model::MeasurementSource::InMemory(measured)),
    );
    let captures = seat_replay::capture_training(&config).unwrap();
    let mut f0 = trial.clone();
    seat_replay::restore_structural_baseline(&mut f0);
    let held = HashMap::new();
    let directory = tempfile::tempdir().unwrap();
    let comparison = seat_replay::ConfiguredComparison::new(
        &f0,
        &captures,
        &held,
        &config,
        48000.0,
        directory.path(),
    );
    validate_trial(
        &mut trial,
        &f0,
        &captures,
        &held,
        &config,
        48000.0,
        directory.path(),
        &comparison,
    )
    .unwrap();
    let actual = seat_replay::configured_selection_metrics(
        trial.metadata.correction_acceptance.as_ref().unwrap(),
    )
    .unwrap();
    assert!(actual.training_improvement_db > 0.25);
    // Keep the exact proposed graph and native gates, but raise the
    // configured benefit floor above its actual delivered improvement.
    drop(comparison);
    config.optimizer.finalization.min_primary_improvement_db =
        actual.training_improvement_db + 0.01;
    let comparison = seat_replay::ConfiguredComparison::new(
        &f0,
        &captures,
        &held,
        &config,
        48000.0,
        directory.path(),
    );
    let error = validate_trial(
        &mut trial,
        &f0,
        &captures,
        &held,
        &config,
        48000.0,
        directory.path(),
        &comparison,
    )
    .unwrap_err();
    assert!(
        error.contains("configured pruning benefit below minimum"),
        "{error}"
    );
    assert!(
        trial
            .metadata
            .correction_acceptance
            .as_ref()
            .unwrap()
            .accepted
    );
    assert!(error.contains("margin=0.010000000"), "{error}");
}

#[test]
fn qa_roomeq_pruning_conditions_correlated_cancellation_is_not_averaged_away() {
    let mut result = crate::test_fixtures::single_channel_room_result("L");
    let right = crate::test_fixtures::single_channel_room_result("R");
    result.channels.extend(right.channels);
    result.channel_results.extend(right.channel_results);
    let filters = [math_audio_iir_fir::Biquad::new(
        math_audio_iir_fir::BiquadFilterType::Peak,
        80.0,
        48000.0,
        1.0,
        0.1,
    )];
    let mut physical = BTreeMap::new();
    for (name, phase) in [("L", 0.0), ("R", 179.99)] {
        result.channels.get_mut(name).unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(&filters)];
        let mut curve = crate::test_fixtures::flat_curve();
        curve.phase = Some(Array1::from_elem(curve.freq.len(), phase));
        physical.insert(String::from(name), vec![curve]);
    }
    let mut config = RoomConfig::default();
    config.optimizer.pruning_budget = Some(roomeq_model::PruningBudget {
            evaluation: Some(serde_json::from_value(serde_json::json!({
                "version": "spectral-v1", "measurement_ids": ["seat-0"],
                "programmes": [{"id": "flat", "frequencies_hz": [20, 20000], "spectrum_db": [0, 0]}],
                "listening_levels_phon": [55]
            })).unwrap()),
            ..Default::default()
        });
    let directory = tempfile::tempdir().unwrap();
    let baseline = evidence(
        &result,
        &physical,
        &BTreeMap::new(),
        &config,
        48000.0,
        directory.path(),
        None,
    )
    .unwrap();
    let trial = without(&result, &inventory(&result), &BTreeSet::from([0]));
    let candidate = evidence(
        &trial,
        &physical,
        &BTreeMap::new(),
        &config,
        48000.0,
        directory.path(),
        Some(&baseline.frequencies),
    )
    .unwrap();
    let mut correlated_delta = 0.0_f64;
    let mut individual_delta = 0.0_f64;
    for (before, after) in baseline.conditions.iter().zip(&candidate.conditions) {
        assert_eq!(before.id, after.id);
        let delta = (&after.background_db - &before.background_db)
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        if before.id.contains("correlated-inputs") {
            correlated_delta = correlated_delta.max(delta);
        } else {
            individual_delta = individual_delta.max(delta);
        }
    }
    assert!(individual_delta < 0.11, "{individual_delta}");
    assert!(correlated_delta > 3.0, "{correlated_delta}");
}

#[test]
fn qa_roomeq_pruning_conditions_routed_missing_evidence_retains_f0() {
    for missing in ["declaration", "seat counts", "measured phase"] {
        let mut result = crate::test_fixtures::single_channel_room_result("L");
        let right = crate::test_fixtures::single_channel_room_result("R");
        result.channels.extend(right.channels);
        result.channel_results.extend(right.channel_results);
        let filters = [math_audio_iir_fir::Biquad::new(
            math_audio_iir_fir::BiquadFilterType::Peak,
            80.0,
            48000.0,
            1.0,
            0.01,
        )];
        result.channels.get_mut("L").unwrap().plugins =
            vec![roomeq_engine::output::create_eq_plugin(&filters)];
        let frozen = processing(&result);
        let mut config = RoomConfig::default();
        config.optimizer.filter_audibility = Some(roomeq_model::FilterAudibilityConfig {
            report_only: false,
            allow_enforcement_with_experimental_proxy: true,
            ..Default::default()
        });
        config.optimizer.pruning_budget = Some(roomeq_model::PruningBudget {
                evaluation: (missing != "declaration").then(|| serde_json::from_value(
                    serde_json::json!({
                        "version": "spectral-v1", "measurement_ids": ["seat-0", "seat-1"],
                        "programmes": [{"id": "flat", "frequencies_hz": [20, 20000], "spectrum_db": [0, 0]}],
                        "listening_levels_phon": [55]
                    })
                ).unwrap()),
                ..Default::default()
            });
        for name in ["L", "R"] {
            config.speakers.insert(
                String::from(name),
                SpeakerConfig::Single(roomeq_model::MeasurementSource::InMemoryMultiple(vec![
                            crate::test_fixtures::flat_curve();
                            if missing == "seat counts" { 1 } else { 2 }
                        ])),
            );
        }
        let captures = seat_replay::capture_training(&config).unwrap();
        let directory = tempfile::tempdir().unwrap();
        apply(
            &mut result,
            &captures,
            &HashMap::new(),
            &config,
            48000.0,
            directory.path(),
        );
        assert_eq!(processing(&result), frozen);
        let report = &result.metadata.veto_adjudication.as_ref().unwrap()[REPORT_KEY];
        assert!(!report.enforced);
        assert!(report.removed_filter_indices.is_empty());
        let verdicts = &result.metadata.audibility_veto.as_ref().unwrap()[REPORT_KEY];
        assert_eq!(verdicts.len(), 1);
        assert_eq!(
            verdicts[0].acceptance.outcome,
            ReportOutcome::InsufficientEvidence
        );
        assert!(
            verdicts[0].acceptance.reason.contains(missing),
            "{verdicts:#?}"
        );
    }
}
