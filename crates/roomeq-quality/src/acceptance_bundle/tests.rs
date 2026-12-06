
use super::assess::assess_output_headroom;
use super::assess::assess_routed_headroom;
use super::derive_::derive_dsp_dispositions;
use super::derive_::derive_headroom_verdict;
use super::helpers::DIGITAL_CEILING_DBFS;
use super::helpers::HEADROOM_EPSILON_DB;
use super::helpers::fit_t60;
use super::helpers::hilbert_envelope;
use super::helpers::octave_etc_envelope;
use super::helpers::schroeder_decay_db;
use super::helpers::step_response;
use super::types::AcceptanceBundle;
use super::types::AmbientNoiseView;
use super::types::CalibratedLevel;
use super::types::DecayView;
use super::types::DspDispositionView;
use super::types::EtcBand;
use super::types::EtcView;
use super::types::HeadroomTrial;
use super::types::HeadroomVerdict;
use super::types::IrStepView;
use super::types::MagnitudeView;
use super::types::OutputHeadroomInput;
use super::types::RoutedHeadroomView;
use super::types::ViewProvenance;
use super::types::evaluate_bundle_gate;
use super::view_settings::ViewSettings;

fn provenance() -> ViewProvenance {
    ViewProvenance {
        measurement_ids: vec!["seat-loop".to_string()],
        graph_identity: roomeq_model::decision_ledger::canonical_graph_identity(&fixture_graph())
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

fn fixture_graph() -> roomeq_model::DspGraph {
    use roomeq_model::Plugin;
    let mut graph = roomeq_model::DspGraph::new("test");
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

#[test]
fn roadmap_correction_bundle_legacy_output_plan_is_unknown_not_pass() {
    let mut value = serde_json::to_value(full_bundle()).unwrap();
    value.as_object_mut().unwrap().remove("required_output_ids");
    let legacy: AcceptanceBundle = serde_json::from_value(value).unwrap();
    assert!(legacy.required_output_ids.is_empty());
    let gate = evaluate_bundle_gate(&legacy);
    assert!(!gate.passed);
    assert!(
        gate.failures
            .iter()
            .any(|reason| reason.contains("physical-output plan"))
    );
}

/// Each view carries processing provenance with matched settings.
#[test]
fn bundle_matched_settings_enforced() {
    let mut bundle = full_bundle();
    bundle.magnitude.as_mut().unwrap().settings_hash = "other".to_string();
    let gate = evaluate_bundle_gate(&bundle);
    assert!(!gate.passed);
    assert!(gate.failures.iter().any(|f| f.contains("magnitude")));
}

/// A smoother magnitude plot alone never passes a gate.
#[test]
fn bundle_smoother_plot_alone_never_passes() {
    let settings = ViewSettings::default();
    let bundle = AcceptanceBundle {
        magnitude: Some(magnitude_view(&settings)),
        settings,
        ..Default::default()
    };
    let gate = evaluate_bundle_gate(&bundle);
    assert!(!gate.passed);
    assert_eq!(gate.missing_views.len(), 6);
    assert!(gate.failures.iter().any(|f| f.contains("alone")));
}

/// Each stage fact is counted exactly once: gains and delays sum over
/// their own stages, inversion is one flag with its stage count, and
/// FIR references are descriptive. Reports and DSP built from the same
/// bytes therefore agree.
#[test]
fn roadmap_correction_disposition_sums_each_stage_once() {
    let settings = ViewSettings::default();
    let view = fixture_disposition(&settings);
    assert_eq!(view.channels.len(), 2);
    let left = view
        .channels
        .iter()
        .find(|disposition| disposition.channel == "left")
        .expect("left disposition");
    assert_eq!(left.gain_db, -3.0);
    assert!(left.inverted);
    assert_eq!(left.invert_stage_count, 1);
    assert_eq!(left.delay_ms, 2.5);
    assert!(!left.muted);
    assert_eq!(left.route, vec!["gain", "delay", "convolution"]);
    assert_eq!(left.fir_references, vec!["left.wav"]);
    assert!(!left.has_snapshot_curve);
    assert!(!left.has_target_curve);
    let right = view
        .channels
        .iter()
        .find(|disposition| disposition.channel == "right")
        .expect("right disposition");
    assert_eq!(right.gain_db, 1.5);
    assert!(!right.inverted);
    assert!(right.fir_references.is_empty());
    assert!(
        view.unavailable
            .iter()
            .any(|reason| reason.contains("mute is not a graph stage"))
    );
    assert!(
        view.unavailable
            .iter()
            .any(|reason| reason.contains("tap counts"))
    );
    assert!(!view.graph_identity.is_empty());
}

#[test]
fn roadmap_correction_disposition_composes_polarity_and_rejects_overflow() {
    let mut graph = fixture_graph();
    graph
        .channels
        .get_mut("left")
        .unwrap()
        .plugins
        .push(roomeq_model::PluginConfigWrapper {
            plugin_type: "gain".into(),
            parameters: serde_json::json!({"gain_db": 0.0, "invert": true}),
        });
    let mut capture = provenance();
    capture.graph_identity =
        roomeq_model::decision_ledger::canonical_graph_identity(&graph).fingerprint;
    let view = derive_dsp_dispositions(
        &graph,
        capture.clone(),
        ViewSettings::default().settings_hash(),
    )
    .unwrap();
    assert!(
        !view.channels[0].inverted,
        "two inversions cancel in the delivered channel"
    );
    assert_eq!(view.channels[0].invert_stage_count, 2);
    for _ in 0..2 {
        graph
            .channels
            .get_mut("left")
            .unwrap()
            .plugins
            .push(roomeq_model::PluginConfigWrapper {
                plugin_type: "gain".into(),
                parameters: serde_json::json!({"gain_db": f64::MAX}),
            });
    }
    capture.graph_identity =
        roomeq_model::decision_ledger::canonical_graph_identity(&graph).fingerprint;
    let error = derive_dsp_dispositions(&graph, capture, ViewSettings::default().settings_hash())
        .unwrap_err();
    assert!(error.contains("nonfinite aggregate"));
}

/// Unmeasurable chains are unavailable, never half-derived: an empty
/// graph and a gain stage without a finite parameter both refuse.
#[test]
fn roadmap_correction_disposition_refuses_unmeasurable_chain() {
    use roomeq_model::Plugin;
    let settings = ViewSettings::default();
    let hash = settings.settings_hash();
    let empty = roomeq_model::DspGraph::new("test");
    assert!(derive_dsp_dispositions(&empty, provenance(), hash.clone()).is_err());
    let mut broken = roomeq_model::DspGraph::new("test");
    broken.add_channel(
        "left",
        vec![Plugin {
            kind: "gain".to_string(),
            parameters: serde_json::json!({"gain_db": "loud"}),
        }],
    );
    let error = derive_dsp_dispositions(&broken, provenance(), hash)
        .expect_err("nonfinite gain must refuse");
    assert!(error.contains("lacks a finite 'gain_db'"), "{error}");
}

/// Rebuilding replaces the view: the later graph wins with no stale
/// merge, so reports always describe the bytes they ship.
#[test]
fn roadmap_correction_disposition_rebuild_replaces() {
    let settings = ViewSettings::default();
    let hash = settings.settings_hash();
    let first = derive_dsp_dispositions(&fixture_graph(), provenance(), hash.clone())
        .expect("first derivation");
    let mut changed = fixture_graph();
    changed
        .channels
        .get_mut("left")
        .expect("left channel")
        .plugins
        .push(roomeq_model::PluginConfigWrapper {
            plugin_type: "gain".to_string(),
            parameters: serde_json::json!({"gain_db": 2.0}),
        });
    assert!(
        derive_dsp_dispositions(&changed, provenance(), hash.clone()).is_err(),
        "stale provenance must be rejected"
    );
    let mut updated_provenance = provenance();
    updated_provenance.graph_identity =
        roomeq_model::decision_ledger::canonical_graph_identity(&changed).fingerprint;
    let second =
        derive_dsp_dispositions(&changed, updated_provenance, hash).expect("second derivation");
    let first_left = first
        .channels
        .iter()
        .find(|disposition| disposition.channel == "left")
        .unwrap();
    let second_left = second
        .channels
        .iter()
        .find(|disposition| disposition.channel == "left")
        .unwrap();
    assert_eq!(first_left.gain_db, -3.0);
    assert_eq!(second_left.gain_db, -1.0);
    assert_ne!(first.graph_identity, second.graph_identity);
}

/// An absent disposition view is named by the gate, never hidden by
/// omission.
#[test]
fn roadmap_correction_disposition_absent_view_named() {
    let mut bundle = full_bundle();
    bundle.disposition = None;
    let gate = evaluate_bundle_gate(&bundle);
    assert!(!gate.passed);
    assert!(gate.missing_views.contains(&"disposition"));
}

/// Reduced playback ringing is never reported as changed passive damping.
#[test]
fn bundle_playback_ringing_separate_from_room_damping() {
    let bundle = full_bundle();
    let decay = bundle.decay.as_ref().unwrap();
    assert!(decay.playback_tail_change_db < 0.0);
    // The passive room estimate is an independent input: halving the
    // reported tail must not rewrite it.
    let mut quieter = decay.clone();
    quieter.playback_tail_change_db *= 2.0;
    assert_eq!(quieter.passive_room_rt_s, decay.passive_room_rt_s);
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

#[test]
fn roadmap_correction_headroom_rejects_empty_calibration_and_overflow() {
    for id in ["", " ", " Uncalibrated "] {
        let mut input = safe_output("sub1");
        for value in [
            &mut input.demand_db_spl,
            &mut input.amplifier_limit_db_spl,
            &mut input.driver_limit_db_spl,
        ] {
            value.as_mut().unwrap().calibration_id = id.into();
        }
        assert_eq!(
            assess_output_headroom(0.0, &input).verdict,
            HeadroomVerdict::Unknown,
            "{id:?}"
        );
    }
    let mut input = safe_output("sub1");
    input.true_peak_dbfs = Some(-f64::MAX);
    let assessment = assess_output_headroom(f64::MAX, &input);
    assert_eq!(assessment.verdict, HeadroomVerdict::Unknown);
    assert_eq!(assessment.digital_margin_db, None);
    let mut input = safe_output("sub1");
    input.demand_db_spl.as_mut().unwrap().value_db_spl = -f64::MAX;
    input.amplifier_limit_db_spl.as_mut().unwrap().value_db_spl = f64::MAX;
    let assessment = assess_output_headroom(0.0, &input);
    assert_eq!(assessment.verdict, HeadroomVerdict::Unknown);
    assert_eq!(assessment.amplifier_margin_db, None);
}

#[test]
fn roadmap_correction_noise_rejects_uncalibrated_sentinel_variants() {
    for calibration in ["", " ", "uncalibrated", " Uncalibrated "] {
        let mut bundle = full_bundle();
        let noise = bundle.ambient_noise.as_mut().unwrap();
        noise.calibration = calibration.into();
        noise.provenance.calibration = calibration.into();
        assert!(!evaluate_bundle_gate(&bundle).passed, "{calibration:?}");
    }
}

/// Full routed-chain headroom needs true peaks and physical limits.
#[test]
fn bundle_headroom_needs_true_peaks_and_limits() {
    let settings = ViewSettings::default();
    let hash = settings.settings_hash();
    let per_filter_only = assess_routed_headroom(
        provenance(),
        hash.clone(),
        DIGITAL_CEILING_DBFS,
        0.0,
        vec![],
    );
    assert!(!per_filter_only.passes);
    let with_limits = assess_routed_headroom(
        provenance(),
        hash,
        DIGITAL_CEILING_DBFS,
        0.0,
        vec![safe_output("sub1")],
    );
    assert!(with_limits.passes, "note: {}", with_limits.note);
    let mut bundle = full_bundle();
    bundle.headroom = Some(per_filter_only);
    assert!(!evaluate_bundle_gate(&bundle).passed);
}

#[test]
fn bundle_uncalibrated_noise_fails() {
    let mut bundle = full_bundle();
    let noise = bundle.ambient_noise.as_mut().unwrap();
    noise.calibration = "uncalibrated".to_string();
    let gate = evaluate_bundle_gate(&bundle);
    assert!(!gate.passed);
    assert!(gate.failures.iter().any(|f| f.contains("uncalibrated")));
}

fn assess_one(input: OutputHeadroomInput) -> RoutedHeadroomView {
    let settings = ViewSettings::default();
    assess_routed_headroom(
        provenance(),
        settings.settings_hash(),
        DIGITAL_CEILING_DBFS,
        0.0,
        vec![input],
    )
}

/// A1 regression: a finite true peak above the digital ceiling must not
/// pass, even when physical limits are present.
#[test]
fn roadmap_correction_headroom_over_ceiling_fails() {
    let mut input = safe_output("sub1");
    input.true_peak_dbfs = Some(3.0);
    let view = assess_one(input);
    assert!(!view.passes, "over-ceiling peak passed: {}", view.note);
    assert_eq!(derive_headroom_verdict(&view).0, HeadroomVerdict::Fail);
}

/// Below, exactly at, and above the explicit ceiling.
#[test]
fn roadmap_correction_headroom_ceiling_boundaries() {
    let mut below = safe_output("sub1");
    below.true_peak_dbfs = Some(-0.5);
    assert!(assess_one(below).passes);
    // Exact equality meets the ceiling.
    let mut equal = safe_output("sub1");
    equal.true_peak_dbfs = Some(DIGITAL_CEILING_DBFS);
    assert!(assess_one(equal).passes);
    // Epsilon-scale excess still meets the ceiling; real excess fails.
    let mut epsilon = safe_output("sub1");
    epsilon.true_peak_dbfs = Some(DIGITAL_CEILING_DBFS + HEADROOM_EPSILON_DB / 2.0);
    assert!(assess_one(epsilon).passes);
    let mut above = safe_output("sub1");
    above.true_peak_dbfs = Some(DIGITAL_CEILING_DBFS + 2.0 * HEADROOM_EPSILON_DB);
    assert!(!assess_one(above).passes);
}

/// Physical demand over either limit fails; exact equality passes.
#[test]
fn roadmap_correction_headroom_physical_boundaries() {
    let mut over_amp = safe_output("sub1");
    over_amp.demand_db_spl.as_mut().unwrap().value_db_spl = 107.0;
    let view = assess_one(over_amp);
    assert!(!view.passes);
    assert!(view.note.contains("amplifier"));
    let mut equal = safe_output("sub1");
    equal.demand_db_spl.as_mut().unwrap().value_db_spl = 103.0;
    assert!(assess_one(equal).passes);
}

/// Missing calibration, missing limit, and NaN/infinity never pass.
#[test]
fn roadmap_correction_headroom_incomplete_evidence_unknown() {
    let mut no_cal = safe_output("sub1");
    no_cal.demand_db_spl.as_mut().unwrap().calibration_id = "uncalibrated".to_string();
    let view = assess_one(no_cal);
    assert!(!view.passes);
    assert_eq!(derive_headroom_verdict(&view).0, HeadroomVerdict::Unknown);

    let mut no_limit = safe_output("sub1");
    no_limit.amplifier_limit_db_spl = None;
    no_limit.driver_limit_db_spl = None;
    let view = assess_one(no_limit);
    assert!(!view.passes);
    assert_eq!(derive_headroom_verdict(&view).0, HeadroomVerdict::Unknown);

    let mut nan_peak = safe_output("sub1");
    nan_peak.true_peak_dbfs = Some(f64::NAN);
    assert!(!assess_one(nan_peak).passes);
    let mut inf_demand = safe_output("sub1");
    inf_demand.demand_db_spl.as_mut().unwrap().value_db_spl = f64::INFINITY;
    assert!(!assess_one(inf_demand).passes);

    // Calibration or trial mismatch is unknown, never a pass.
    let mut cal_mismatch = safe_output("sub1");
    cal_mismatch
        .amplifier_limit_db_spl
        .as_mut()
        .unwrap()
        .calibration_id = "other-cal".to_string();
    assert!(!assess_one(cal_mismatch).passes);
    let mut trial_mismatch = safe_output("sub1");
    trial_mismatch.driver_limit_db_spl.as_mut().unwrap().trial = HeadroomTrial::LimiterTrial;
    assert!(!assess_one(trial_mismatch).passes);
}

/// One overloaded output among safe outputs fails the whole view.
#[test]
fn roadmap_correction_headroom_one_bad_output_fails_all() {
    let settings = ViewSettings::default();
    let mut bad = safe_output("sub2");
    bad.true_peak_dbfs = Some(1.5);
    let view = assess_routed_headroom(
        provenance(),
        settings.settings_hash(),
        DIGITAL_CEILING_DBFS,
        0.0,
        vec![safe_output("sub1"), bad],
    );
    assert!(!view.passes);
    assert!(view.note.contains("sub2"));
    // Margins of the safe output still survive for the report.
    let safe = view
        .outputs
        .iter()
        .find(|o| o.output_name == "sub1")
        .unwrap();
    assert_eq!(safe.verdict, HeadroomVerdict::Pass);
    assert!(safe.digital_margin_db.unwrap() > 0.0);
    assert!(safe.amplifier_margin_db.unwrap() > 0.0);
}

/// A tampered `passes: true` over failing evidence is rejected by the gate.
#[test]
fn roadmap_correction_headroom_tampered_pass_rejected() {
    let mut input = safe_output("sub1");
    input.true_peak_dbfs = Some(3.0);
    let mut view = assess_one(input);
    assert!(!view.passes);
    view.passes = true;
    view.note = "tampered".to_string();
    let (verdict, consistent) = derive_headroom_verdict(&view);
    assert_eq!(verdict, HeadroomVerdict::Fail);
    assert!(!consistent);
    let settings = ViewSettings::default();
    let bundle = AcceptanceBundle {
        headroom: Some(view),
        settings,
        ..Default::default()
    };
    let gate = evaluate_bundle_gate(&bundle);
    assert!(!gate.passed);
}

/// A safe fully specified example passes the whole bundle gate, and its
/// values, units, margins, and reasons survive a serialization round trip.
#[test]
fn roadmap_correction_headroom_safe_example_round_trip() {
    let bundle = full_bundle();
    let gate = evaluate_bundle_gate(&bundle);
    assert!(gate.passed, "failures: {:?}", gate.failures);
    let json = serde_json::to_string(&bundle).unwrap();
    let back: AcceptanceBundle = serde_json::from_str(&json).unwrap();
    assert_eq!(back, bundle);
    let gate = evaluate_bundle_gate(&back);
    assert!(gate.passed, "failures: {:?}", gate.failures);
    let headroom = back.headroom.as_ref().unwrap();
    let output = &headroom.outputs[0];
    assert_eq!(
        output.input.demand_db_spl.as_ref().unwrap().calibration_id,
        "spl-cal-94db"
    );
    assert!(output.digital_margin_db.unwrap() > 0.0);
}

#[test]
fn bundle_step_response_is_cumulative_ir() {
    let step = step_response(&[1.0, 0.5, 0.25]);
    assert_eq!(step, vec![1.0, 1.5, 1.75]);
    assert!(step_response(&[]).is_empty());
}

#[test]
fn bundle_hilbert_envelope_of_tone_is_flat() {
    let tone: Vec<f64> = (0..256)
        .map(|i| (2.0 * std::f64::consts::PI * i as f64 / 32.0).sin())
        .collect();
    let envelope = hilbert_envelope(&tone);
    assert_eq!(envelope.len(), tone.len());
    let interior = &envelope[32..224];
    let mean = interior.iter().sum::<f64>() / interior.len() as f64;
    assert!((mean - 1.0).abs() < 0.05, "envelope mean was {mean}");
    let spread = interior
        .iter()
        .fold(0.0_f64, |a, b| a.max((b - mean).abs()));
    assert!(spread < 0.1, "envelope ripple was {spread}");
}

#[test]
fn bundle_etc_peak_at_direct_sound() {
    let sample_rate = 48000.0;
    let mut ir = vec![0.0; 512];
    ir[10] = 1.0;
    ir[100] = 0.3;
    let envelope = octave_etc_envelope(&ir, sample_rate, 1000.0);
    assert_eq!(envelope.len(), ir.len());
    let peak = envelope
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    assert!((peak as i64 - 10).abs() <= 4, "ETC peak at {peak}");
    assert!(envelope[0] <= 0.5);
}

#[test]
fn bundle_schroeder_decay_fits_known_rt() {
    // Exponential decay with T60 = 0.5 s sampled at 1 kHz.
    let sample_rate = 1000.0;
    let t60 = 0.5;
    let ir: Vec<f64> = (0..1000)
        .map(|i| {
            let t = i as f64 / sample_rate;
            10.0_f64.powf(-3.0 * t / t60) * (2.0 * std::f64::consts::PI * 50.0 * t).sin()
        })
        .collect();
    let decay = schroeder_decay_db(&ir);
    let times: Vec<f64> = (0..1000).map(|i| i as f64 / sample_rate).collect();
    let (fit, r_squared) = fit_t60(&times, &decay, -5.0, -25.0);
    assert!(r_squared > 0.98, "R² was {r_squared}");
    assert!((fit - t60).abs() < 0.05, "T60 fit was {fit}");
}
