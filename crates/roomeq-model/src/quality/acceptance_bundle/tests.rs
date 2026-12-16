use super::assess::assess_routed_headroom;
use super::derive_::derive_dsp_dispositions;
use super::helpers::DIGITAL_CEILING_DBFS;
use super::helpers::step_response;
use super::types::AcceptanceBundle;
use super::types::AmbientNoiseView;
use super::types::CalibratedLevel;
use super::types::DecayView;
use super::types::DspDispositionView;
use super::types::EtcBand;
use super::types::EtcView;
use super::types::HeadroomTrial;
use super::types::IrStepView;
use super::types::MagnitudeView;
use super::types::OutputHeadroomInput;
use super::types::ViewProvenance;
use super::types::evaluate_bundle_gate;
use super::view_settings::ViewSettings;

fn provenance() -> ViewProvenance {
    ViewProvenance {
        measurement_ids: vec!["seat-loop".to_string()],
        graph_identity: crate::decision_ledger::canonical_graph_identity(&fixture_graph())
            .fingerprint,
        sample_rate_hz: 48000.0,
        calibration: "calibrated".to_string(),
        processing_chain: "rectangular identical".to_string(),
    }
}

fn magnitude_view(settings: &ViewSettings) -> MagnitudeView {
    MagnitudeView {
        provenance: provenance(),
        settings_hash: settings.settings_hash(),
        freqs: vec![30.0, 60.0, 120.0],
        pre_db: vec![80.0, 84.0, 80.0],
        post_db: vec![80.0, 81.0, 80.0],
    }
}

fn full_bundle() -> AcceptanceBundle {
    let settings = ViewSettings::default();
    let hash = settings.settings_hash();
    let times_ms: Vec<f64> = (0..8)
        .map(|i| i as f64 * 1000.0 / settings.sample_rate_hz)
        .collect();
    let ir = vec![1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125];
    AcceptanceBundle {
        required_output_ids: vec![String::from("sub1")],
        magnitude: Some(magnitude_view(&settings)),
        ir_step: Some(IrStepView {
            provenance: provenance(),
            settings_hash: hash.clone(),
            times_ms,
            common_reference: "t=0 at IR peak".to_string(),
            pre_ir: ir.clone(),
            post_ir: ir.clone(),
            pre_step: step_response(&ir),
            post_step: step_response(&ir),
        }),
        etc: Some(EtcView {
            provenance: provenance(),
            settings_hash: hash.clone(),
            bands: settings
                .etc_bands_hz
                .iter()
                .map(|center| EtcBand {
                    center_hz: *center,
                    times_ms: (0..=1920).map(|index| index as f64 / 48.0).collect(),
                    pre_db: (0..=1920)
                        .map(|index| -(index as f64) / 1920.0 * 6.0)
                        .collect(),
                    post_db: (0..=1920)
                        .map(|index| -(index as f64) / 1920.0 * 9.0)
                        .collect(),
                })
                .collect(),
            lr_similarity_db: 1.0,
        }),
        decay: Some(DecayView {
            provenance: provenance(),
            settings_hash: hash.clone(),
            center_freqs: vec![1000.0],
            absolute_tail_db: vec![-20.0],
            normalized_tail_db: vec![-20.0],
            t20_s: (0.4, 0.99),
            t30_s: (0.4, 0.99),
            valid_range_hz: [500.0, 4000.0],
            playback_tail_change_db: -3.0,
            passive_room_rt_s: 0.4,
        }),
        ambient_noise: Some(AmbientNoiseView {
            provenance: provenance(),
            settings_hash: hash.clone(),
            freqs: vec![100.0, 1000.0],
            noise_spl_db: vec![30.0, 25.0],
            calibration: "calibrated".to_string(),
        }),
        headroom: Some(assess_routed_headroom(
            provenance(),
            hash,
            DIGITAL_CEILING_DBFS,
            0.0,
            vec![safe_output("sub1")],
        )),
        disposition: Some(fixture_disposition(&settings)),
        settings,
    }
}

fn fixture_graph() -> crate::DspGraph {
    use crate::Plugin;
    let mut graph = crate::DspGraph::new("test");
    graph.add_channel(
        "left",
        vec![
            Plugin {
                kind: "gain".to_string(),
                parameters: serde_json::json!({"gain_db": -3.0, "invert": true}),
            },
            Plugin {
                kind: "delay".to_string(),
                parameters: serde_json::json!({"delay_ms": 2.5}),
            },
            Plugin {
                kind: "convolution".to_string(),
                parameters: serde_json::json!({"ir_file": "left.wav"}),
            },
        ],
    );
    graph.add_channel(
        "right",
        vec![Plugin {
            kind: "gain".to_string(),
            parameters: serde_json::json!({"gain_db": 1.5}),
        }],
    );
    graph
}

fn fixture_disposition(settings: &ViewSettings) -> DspDispositionView {
    derive_dsp_dispositions(&fixture_graph(), provenance(), settings.settings_hash())
        .expect("fixture graph derives dispositions")
}

#[test]
fn bundle_empty_fails_with_all_views_missing() {
    let gate = evaluate_bundle_gate(&AcceptanceBundle::default());
    assert!(!gate.passed);
    assert_eq!(gate.missing_views.len(), 7);
}

#[test]
fn bundle_full_passes_with_matched_settings() {
    let bundle = full_bundle();
    let gate = evaluate_bundle_gate(&bundle);
    assert!(gate.passed, "failures: {:?}", gate.failures);
}

#[test]
fn roadmap_correction_bundle_rejects_empty_magnitude_despite_matching_hash() {
    let mut bundle = full_bundle();
    let view = bundle.magnitude.as_mut().unwrap();
    view.freqs.clear();
    view.pre_db.clear();
    view.post_db.clear();
    assert!(
        !evaluate_bundle_gate(&bundle).passed,
        "empty traces must not establish acceptance"
    );
}

#[test]
fn roadmap_correction_bundle_rejects_mixed_graph_provenance() {
    let mut bundle = full_bundle();
    bundle.ir_step.as_mut().unwrap().provenance.graph_identity = "different-graph".into();
    assert!(
        !evaluate_bundle_gate(&bundle).passed,
        "matching settings cannot bind different processing graphs"
    );
}

#[test]
fn roadmap_correction_bundle_rejects_invalid_trace_and_provenance_fields() {
    type Mutation = fn(&mut AcceptanceBundle);
    let cases: &[(&str, Mutation)] = &[
        ("magnitude length", |b| {
            b.magnitude.as_mut().unwrap().post_db.pop();
        }),
        ("magnitude NaN", |b| {
            b.magnitude.as_mut().unwrap().pre_db[0] = f64::NAN
        }),
        ("magnitude frequency order", |b| {
            b.magnitude.as_mut().unwrap().freqs.swap(0, 1)
        }),
        ("magnitude outside band", |b| {
            b.magnitude.as_mut().unwrap().freqs[0] = 1.0
        }),
        ("IR sampling rate", |b| {
            b.ir_step.as_mut().unwrap().times_ms[1] += 1.0
        }),
        ("IR reference", |b| {
            b.ir_step.as_mut().unwrap().common_reference.clear()
        }),
        ("step not integral", |b| {
            b.ir_step.as_mut().unwrap().post_step[2] += 0.1
        }),
        ("ETC band missing", |b| {
            b.etc.as_mut().unwrap().bands.pop();
        }),
        ("ETC band duplicate", |b| {
            b.etc.as_mut().unwrap().bands[1].center_hz = 500.0
        }),
        ("ETC window", |b| {
            b.etc.as_mut().unwrap().bands[0].times_ms[1920] = 39.0
        }),
        ("ETC NaN", |b| {
            b.etc.as_mut().unwrap().bands[0].post_db[0] = f64::NAN
        }),
        ("decay fit quality", |b| {
            b.decay.as_mut().unwrap().t20_s.1 = 1.1
        }),
        ("decay negative time", |b| {
            b.decay.as_mut().unwrap().t30_s.0 = -1.0
        }),
        ("decay missing band", |b| {
            b.decay.as_mut().unwrap().center_freqs.clear()
        }),
        ("decay nonfinite", |b| {
            b.decay.as_mut().unwrap().passive_room_rt_s = f64::INFINITY
        }),
        ("noise calibration mismatch", |b| {
            b.ambient_noise.as_mut().unwrap().calibration = "another-calibration".into()
        }),
        ("noise NaN", |b| {
            b.ambient_noise.as_mut().unwrap().noise_spl_db[0] = f64::NAN
        }),
        ("no measurement IDs", |b| {
            b.ir_step
                .as_mut()
                .unwrap()
                .provenance
                .measurement_ids
                .clear()
        }),
        ("blank measurement ID", |b| {
            b.etc.as_mut().unwrap().provenance.measurement_ids[0] = " ".into()
        }),
        ("duplicate measurement ID", |b| {
            b.decay
                .as_mut()
                .unwrap()
                .provenance
                .measurement_ids
                .push("seat-loop".into())
        }),
        ("sample-rate mismatch", |b| {
            b.decay.as_mut().unwrap().provenance.sample_rate_hz = 44100.0
        }),
        ("missing processing provenance", |b| {
            b.magnitude
                .as_mut()
                .unwrap()
                .provenance
                .processing_chain
                .clear()
        }),
        ("missing calibration status", |b| {
            b.magnitude.as_mut().unwrap().provenance.calibration.clear()
        }),
        ("missing graph", |b| {
            b.headroom
                .as_mut()
                .unwrap()
                .provenance
                .graph_identity
                .clear()
        }),
        ("missing output plan", |b| b.required_output_ids.clear()),
        ("unassessed required output", |b| {
            b.required_output_ids.push("sub2".into())
        }),
        ("duplicate output plan", |b| {
            b.required_output_ids.push("sub1".into())
        }),
        ("duplicate assessed output", |b| {
            let v = b.headroom.as_mut().unwrap();
            v.outputs.push(v.outputs[0].clone());
        }),
        ("empty disposition", |b| {
            b.disposition.as_mut().unwrap().channels.clear()
        }),
        ("duplicate disposition", |b| {
            let v = b.disposition.as_mut().unwrap();
            v.channels.push(v.channels[1].clone());
        }),
        ("negative delivered delay", |b| {
            b.disposition.as_mut().unwrap().channels[0].delay_ms = -1.0
        }),
        ("invalid settings rate", |b| b.settings.sample_rate_hz = 0.0),
        ("invalid settings reference", |b| {
            b.settings.reference_level_db = f64::NAN
        }),
    ];
    for (name, mutate) in cases {
        let mut bundle = full_bundle();
        mutate(&mut bundle);
        // Rebinding the settings hash is not a substitute for validation.
        let hash = bundle.settings.settings_hash();
        bundle.magnitude.as_mut().unwrap().settings_hash = hash.clone();
        bundle.ir_step.as_mut().unwrap().settings_hash = hash.clone();
        bundle.etc.as_mut().unwrap().settings_hash = hash.clone();
        bundle.decay.as_mut().unwrap().settings_hash = hash.clone();
        bundle.ambient_noise.as_mut().unwrap().settings_hash = hash.clone();
        bundle.headroom.as_mut().unwrap().settings_hash = hash.clone();
        bundle.disposition.as_mut().unwrap().settings_hash = hash;
        let gate = evaluate_bundle_gate(&bundle);
        assert!(
            !gate.passed && !gate.failures.is_empty(),
            "{name} must fail on content, not only missing views or hash mismatch"
        );
    }
}

/// Shared safe output: digital peak below the ceiling and physical
/// demand inside both limits under one calibration and trial.
fn safe_output(name: &str) -> OutputHeadroomInput {
    let level = |value_db_spl: f64| CalibratedLevel {
        value_db_spl,
        calibration_id: "spl-cal-94db".to_string(),
        trial: HeadroomTrial::SmallSignal,
    };
    OutputHeadroomInput {
        output_name: name.to_string(),
        true_peak_dbfs: Some(-3.0),
        demand_db_spl: Some(level(100.0)),
        amplifier_limit_db_spl: Some(level(106.0)),
        driver_limit_db_spl: Some(level(103.0)),
    }
}

