use super::build::PerDriverLowPass;
use super::build::build_cardioid_dsp_chain_with_curves;
use super::build::build_channel_dsp_chain;
use super::build::build_channel_dsp_chain_with_curves;
use super::build::build_dba_dsp_chain;
use super::build::build_dba_dsp_chain_with_curves;
use super::build::build_mixed_mode_crossover_chain;
use super::build::build_multidriver_dsp_chain;
use super::build::build_multidriver_dsp_chain_with_curves;
use super::build::build_multisub_dsp_chain;
use super::build::build_multisub_dsp_chain_advanced;
use super::build::build_multisub_dsp_chain_with_allpass;
use super::build::build_multisub_dsp_chain_with_curves;
use super::build::build_supporting_source_dsp_chains;
use super::build::driver_low_pass;
use super::build::stamp_per_driver_low_passes;
use super::create::add_delay_plugin;
use super::create::create_band_merge_plugin;
use super::create::create_band_split_plugin;
use super::create::create_convolution_plugin;
use super::create::create_crossover_plugin;
use super::create::create_delay_plugin;
use super::create::create_dsp_chain_output;
use super::create::create_eq_plugin;
use super::create::create_gain_plugin;
use super::create::create_gain_plugin_with_invert;
use super::create::create_labeled_eq_plugin;
use super::create::create_sparse_matrix_plugin;
use super::create::create_warped_eq_plugin;
use super::helpers::extend_curve_to_full_range;
use super::helpers::get_driver_name;
use math_audio_iir_fir::Biquad;
use math_audio_iir_fir::BiquadFilterType;
use ndarray::Array1;
use roomeq_model::{
    ChannelDspChain, MixedModeConfig, OptimizationMetadata, SupportingSourceConfig,
    SupportingSourceDecorrelation,
};
use std::collections::HashMap;

#[test]
fn test_create_gain_plugin() {
    let plugin = create_gain_plugin(-3.5);
    assert_eq!(plugin.plugin_type, "gain");
    assert_eq!(
        plugin.parameters.get("gain_db").unwrap().as_f64().unwrap(),
        -3.5
    );
}

#[test]
fn supporting_source_restores_peak_normalization_gain_before_convolution() {
    let (_, support) = build_supporting_source_dsp_chains(
        "Left",
        "Left_support",
        2.0,
        6.0,
        "left_support.wav",
        None,
        None,
        None,
    );
    assert_eq!(support.plugins[0].plugin_type, "gain");
    assert!((support.plugins[0].parameters["gain_db"].as_f64().unwrap() - 6.0).abs() < 1e-12);
    assert_eq!(support.plugins[1].plugin_type, "delay");
    assert_eq!(support.plugins[2].plugin_type, "convolution");

    // A peak-normalized unity FIR followed by the emitted gain must retain
    // the requested broadband +6 dB level at deployment.
    let normalized_fir_peak = 1.0_f64;
    let deployed_peak = normalized_fir_peak
        * 10.0_f64.powf(support.plugins[0].parameters["gain_db"].as_f64().unwrap() / 20.0);
    assert!((20.0 * deployed_peak.log10() - 6.0).abs() < 1e-12);
}

#[test]
fn computed_supporting_filter_gain_is_recovered_by_emitted_chain() {
    let freq = Array1::logspace(10.0, 20.0_f64.log10(), 20_000.0_f64.log10(), 128);
    let curve = |spl| crate::Curve {
        freq: freq.clone(),
        spl: Array1::from_elem(128, spl),
        ..Default::default()
    };
    let config = SupportingSourceConfig {
        fir_taps: 256,
        decorrelation: SupportingSourceDecorrelation::None,
        ..Default::default()
    };
    let filter = crate::supporting_source::compute_supporting_source_filter(
        &curve(80.0),
        &curve(80.0),
        &curve(86.0),
        &config,
        48_000.0,
    )
    .unwrap();
    assert!(filter.normalization_gain_db.abs() > 1e-6);
    let (_, chain) = build_supporting_source_dsp_chains(
        "L",
        "L_support",
        0.0,
        filter.normalization_gain_db,
        "support.wav",
        None,
        None,
        None,
    );
    let deployed_gain_db = chain
        .plugins
        .iter()
        .find(|plugin| plugin.plugin_type == "gain")
        .and_then(|plugin| plugin.parameters["gain_db"].as_f64())
        .unwrap();
    assert!((deployed_gain_db - filter.normalization_gain_db).abs() < 1e-12);
    let normalized_peak = filter
        .taps
        .iter()
        .map(|tap| tap.abs())
        .fold(0.0_f64, f64::max);
    let recovered_peak = normalized_peak * 10.0_f64.powf(deployed_gain_db / 20.0);
    assert!((20.0 * recovered_peak.log10() - filter.normalization_gain_db).abs() < 1e-9);
}

#[test]
fn test_create_gain_plugin_with_invert() {
    let plugin = create_gain_plugin_with_invert(-2.0, true);
    assert_eq!(plugin.plugin_type, "gain");
    assert_eq!(
        plugin.parameters.get("gain_db").unwrap().as_f64().unwrap(),
        -2.0
    );
    assert!(plugin.parameters.get("invert").unwrap().as_bool().unwrap());

    let plugin_no_invert = create_gain_plugin_with_invert(1.5, false);
    assert!(
        !plugin_no_invert
            .parameters
            .get("invert")
            .unwrap()
            .as_bool()
            .unwrap()
    );
}

#[test]
fn test_create_eq_plugin() {
    let sample_rate = 48000.0;
    let filters = vec![
        Biquad::new(BiquadFilterType::Peak, 1000.0, sample_rate, 2.0, -3.0),
        Biquad::new(BiquadFilterType::Peak, 4000.0, sample_rate, 1.5, 2.0),
    ];

    let plugin = create_eq_plugin(&filters);
    assert_eq!(plugin.plugin_type, "eq");

    let filters_arr = plugin
        .parameters
        .get("filters")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(filters_arr.len(), 2);

    let first_filter = &filters_arr[0];
    assert_eq!(first_filter.get("freq").unwrap().as_f64().unwrap(), 1000.0);
    assert_eq!(first_filter.get("q").unwrap().as_f64().unwrap(), 2.0);
    assert_eq!(first_filter.get("db_gain").unwrap().as_f64().unwrap(), -3.0);
}

#[test]
fn test_create_warped_eq_plugin() {
    let sample_rate = 48000.0;
    let standard_filters = vec![Biquad::new(
        BiquadFilterType::Highpass,
        20.0,
        sample_rate,
        0.707,
        0.0,
    )];
    let warped_filters = vec![Biquad::new(
        BiquadFilterType::Peak,
        80.0,
        sample_rate,
        4.0,
        -5.0,
    )];

    let plugin = create_warped_eq_plugin(&standard_filters, &warped_filters, Some(0.75));
    let filters = plugin
        .parameters
        .get("filters")
        .unwrap()
        .as_array()
        .unwrap();

    assert_eq!(filters.len(), 2);
    assert!(filters[0].get("topology").is_none());
    assert_eq!(
        filters[1].get("topology").unwrap().as_str().unwrap(),
        "warped_biquad"
    );
    assert_eq!(filters[1].get("lambda").unwrap().as_f64().unwrap(), 0.75);
}

#[test]
fn test_create_crossover_plugin() {
    let plugin = create_crossover_plugin("LR24", 2500.0, "low");
    assert_eq!(plugin.plugin_type, "crossover");
    assert_eq!(
        plugin.parameters.get("type").unwrap().as_str().unwrap(),
        "LR24"
    );
    assert_eq!(
        plugin
            .parameters
            .get("frequency")
            .unwrap()
            .as_f64()
            .unwrap(),
        2500.0
    );
    assert_eq!(
        plugin.parameters.get("output").unwrap().as_str().unwrap(),
        "low"
    );
}

#[test]
fn test_create_delay_plugin() {
    let plugin = create_delay_plugin(15.5);
    assert_eq!(plugin.plugin_type, "delay");
    assert_eq!(
        plugin.parameters.get("delay_ms").unwrap().as_f64().unwrap(),
        15.5
    );
}

#[test]
fn test_create_convolution_plugin() {
    let plugin = create_convolution_plugin("left_fir.wav");
    assert_eq!(plugin.plugin_type, "convolution");
    assert_eq!(
        plugin.parameters.get("ir_file").unwrap().as_str().unwrap(),
        "left_fir.wav"
    );
    assert_eq!(plugin.parameters["room_eq_stage"], "post_route");
}

#[test]
fn test_build_channel_dsp_chain_with_gain_and_eq() {
    let sample_rate = 48000.0;
    let filters = vec![Biquad::new(
        BiquadFilterType::Peak,
        1000.0,
        sample_rate,
        2.0,
        -3.0,
    )];

    let chain = build_channel_dsp_chain("left", Some(-2.5), Vec::new(), &filters);

    assert_eq!(chain.channel, "left");
    assert_eq!(chain.plugins.len(), 2); // gain + eq
    assert_eq!(chain.plugins[0].plugin_type, "gain");
    assert_eq!(chain.plugins[1].plugin_type, "eq");
    assert!(chain.drivers.is_none());
}

#[test]
fn test_build_channel_dsp_chain_zero_gain_not_added() {
    // Gain of 0.0 should not add gain plugin
    let chain = build_channel_dsp_chain("test", Some(0.0), Vec::new(), &[]);
    assert!(!chain.plugins.iter().any(|p| p.plugin_type == "gain"));
}

#[test]
fn test_build_channel_dsp_chain_small_gain_not_added() {
    // Gain < 0.01 should not be added
    let chain = build_channel_dsp_chain("test", Some(0.005), Vec::new(), &[]);
    assert!(!chain.plugins.iter().any(|p| p.plugin_type == "gain"));
}

#[test]
fn test_build_multidriver_dsp_chain_2way() {
    let gains = vec![-3.0, 0.0];
    let delays = vec![2.5, 0.0];
    let crossover_freqs = vec![2500.0];

    let chain = build_multidriver_dsp_chain(
        "left",
        &gains,
        &delays,
        None,
        &crossover_freqs,
        "LR24",
        &[],
        None,
    );

    assert_eq!(chain.channel, "left");
    assert!(chain.drivers.is_some());

    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers.len(), 2);

    // Verify woofer (index 0)
    let woofer = &drivers[0];
    assert_eq!(woofer.name, "woofer");
    assert_eq!(woofer.index, 0);
    // Woofer should have: gain, delay, lowpass crossover
    assert!(woofer.plugins.iter().any(|p| p.plugin_type == "gain"));
    assert!(woofer.plugins.iter().any(|p| p.plugin_type == "delay"));
    assert!(woofer.plugins.iter().any(|p| {
        p.plugin_type == "crossover"
            && p.parameters.get("output").unwrap().as_str().unwrap() == "low"
    }));

    // Verify tweeter (index 1)
    let tweeter = &drivers[1];
    assert_eq!(tweeter.name, "tweeter");
    assert_eq!(tweeter.index, 1);
    // Tweeter should have highpass crossover (no gain since it's 0)
    assert!(tweeter.plugins.iter().any(|p| {
        p.plugin_type == "crossover"
            && p.parameters.get("output").unwrap().as_str().unwrap() == "high"
    }));
}

#[test]
fn test_build_multidriver_dsp_chain_3way() {
    let gains = vec![0.0, -2.0, 1.0];
    let delays = vec![0.0, 1.0, 2.0];
    let crossover_freqs = vec![500.0, 3000.0];

    let chain = build_multidriver_dsp_chain(
        "center",
        &gains,
        &delays,
        None,
        &crossover_freqs,
        "LR24",
        &[],
        None,
    );

    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers.len(), 3);

    assert_eq!(drivers[0].name, "woofer");
    assert_eq!(drivers[1].name, "midrange");
    assert_eq!(drivers[2].name, "tweeter");

    // Midrange should have both highpass (from woofer) and lowpass (to tweeter)
    let midrange = &drivers[1];
    let has_highpass = midrange.plugins.iter().any(|p| {
        p.plugin_type == "crossover"
            && p.parameters.get("output").unwrap().as_str().unwrap() == "high"
    });
    let has_lowpass = midrange.plugins.iter().any(|p| {
        p.plugin_type == "crossover"
            && p.parameters.get("output").unwrap().as_str().unwrap() == "low"
    });
    assert!(has_highpass, "Midrange should have highpass crossover");
    assert!(has_lowpass, "Midrange should have lowpass crossover");
}

#[test]
fn test_build_multisub_dsp_chain() {
    let gains = vec![-2.0, 0.0, 1.0];
    let delays = vec![0.0, 5.0, 10.0];

    let chain = build_multisub_dsp_chain("lfe", "subs", 3, &gains, &delays, &[]);

    assert_eq!(chain.channel, "lfe");
    assert!(chain.drivers.is_some());

    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers.len(), 3);

    assert_eq!(drivers[0].name, "subs_1");
    assert_eq!(drivers[1].name, "subs_2");
    assert_eq!(drivers[2].name, "subs_3");

    // Sub 1 should have delay (5ms)
    assert!(drivers[1].plugins.iter().any(|p| p.plugin_type == "delay"));
}

#[test]
fn test_build_dba_dsp_chain() {
    let gains = vec![0.0, -3.0];
    let delays = vec![0.0, 5.0];

    let chain = build_dba_dsp_chain("dba", &gains, &delays, &[]);

    assert_eq!(chain.channel, "dba");
    assert!(chain.drivers.is_some());

    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers.len(), 2);

    // Front array
    let front = &drivers[0];
    assert_eq!(front.name, "Front Array");
    assert_eq!(front.index, 0);

    // Rear array should have invert flag
    let rear = &drivers[1];
    assert_eq!(rear.name, "Rear Array");
    assert_eq!(rear.index, 1);

    let rear_gain = rear
        .plugins
        .iter()
        .find(|p| p.plugin_type == "gain")
        .expect("Rear should have gain plugin");
    assert!(
        rear_gain
            .parameters
            .get("invert")
            .unwrap()
            .as_bool()
            .unwrap(),
        "Rear should be inverted"
    );

    // Rear should have delay
    assert!(rear.plugins.iter().any(|p| p.plugin_type == "delay"));
}

#[test]
fn test_add_delay_plugin() {
    let mut chain = ChannelDspChain {
        physical_correction_target: None,
        channel: "test".to_string(),
        plugins: vec![create_gain_plugin(-3.0)],
        drivers: None,
        initial_curve: None,
        final_curve: None,
        eq_response: None,
        pre_ir: None,
        post_ir: None,
        fir_temporal_masking: None,
        direct_early_late_correction: None,
        joint_sub: None,
        early_reflections: None,
        t60_octaves: None,
        speech_transmission: None,
        waterfall: None,
        resonance_decays: None,
        wavelet: None,
        target_curve: None,
        early_late_curves: None,
    };

    add_delay_plugin(&mut chain, 10.0);

    // Delay should be inserted at the beginning
    assert_eq!(chain.plugins.len(), 2);
    assert_eq!(chain.plugins[0].plugin_type, "delay");
    assert_eq!(chain.plugins[1].plugin_type, "gain");
}

#[test]
fn test_create_dsp_chain_output() {
    let mut channels = HashMap::new();
    channels.insert(
        "left".to_string(),
        build_channel_dsp_chain("left", Some(-2.0), Vec::new(), &[]),
    );

    let metadata = OptimizationMetadata {
        pre_score: 5.0,
        post_score: 2.0,
        algorithm: "cobyla".to_string(),
        loss_type: Some("flat".to_string()),
        iterations: 1000,
        timestamp: "2025-01-01T00:00:00Z".to_string(),
        inter_channel_deviation: None,
        epa_per_channel: None,
        epa_multichannel: None,
        group_delay: None,
        mixed_phase_per_channel: None,
        perceptual_metrics: None,
        home_cinema_layout: None,
        multi_seat_coverage: None,
        multi_seat_correction: None,
        bass_management: None,
        timing_diagnostics: None,
        ctc: None,
        perceptual_policy: None,
        bootstrap_uncertainty: None,
        validation_bundle: None,
        final_convolution_sha256: None,
        supporting_source: None,
        correction_acceptance: None,
        audibility_veto: None,
        veto_adjudication: None,
        optimizer_evidence: None,
        stage_outcomes: Vec::new(),
        qa_seed_distribution: None,
        effective_config: None,
        t60_flatness_tolerance_s: None,
        operation_gates: None,

        provisional_decisions: Vec::new(),
        epa_provenance: None,
        playback_summary: None,
        ..Default::default()
    };

    let output = create_dsp_chain_output(channels, Some(metadata));

    assert!(output.channels.contains_key("left"));
    assert!(output.metadata.is_some());

    let meta = output.metadata.unwrap();
    assert_eq!(meta.pre_score, 5.0);
    assert_eq!(meta.post_score, 2.0);
}

#[test]
fn test_create_dsp_chain_output_adds_ctc_global_xtc_plugin() {
    let mut channels = HashMap::new();
    channels.insert(
        "left".to_string(),
        build_channel_dsp_chain("left", Some(-2.0), Vec::new(), &[]),
    );

    let metadata = OptimizationMetadata {
        pre_score: 5.0,
        post_score: 2.0,
        algorithm: "cobyla".to_string(),
        loss_type: Some("flat".to_string()),
        iterations: 1000,
        timestamp: "2025-01-01T00:00:00Z".to_string(),
        inter_channel_deviation: None,
        epa_per_channel: None,
        epa_multichannel: None,
        group_delay: None,
        mixed_phase_per_channel: None,
        perceptual_metrics: None,
        home_cinema_layout: None,
        multi_seat_coverage: None,
        multi_seat_correction: None,
        bass_management: None,
        timing_diagnostics: None,
        ctc: Some(roomeq_model::CtcReport {
            enabled: true,
            source: "measured".to_string(),
            artifact: "/tmp/recommended_xtc_matrix.json".to_string(),
            speakers: vec!["L".to_string(), "R".to_string(), "C".to_string()],
            ears: vec!["left_ear".to_string(), "right_ear".to_string()],
            head_positions: 2,
            fir_taps: 64,
            latency_samples: 32,
            latency_ms: 0.667,
            max_filter_gain_db: 12.0,
            max_condition_number: 25.0,
            mean_reconstruction_error: 0.12,
            worst_position_error: 0.2,
            mean_crosstalk_residual_db: -18.0,
            max_electrical_sum_gain_db: 9.0,
            driver_headroom_limited: true,
            room_eq_correction_applied: true,
            room_eq_correction_channels: vec!["left".to_string(), "right".to_string()],
            delivered_response: Some(roomeq_model::CtcDeliveredResponseMetrics {
                mean_target_error: 0.05,
                worst_target_error: 0.08,
                mean_crosstalk_db: -24.0,
                worst_crosstalk_db: -18.0,
                mean_channel_balance_db: 0.5,
            }),
            binaural_diagnostics: None,
        }),
        perceptual_policy: None,
        bootstrap_uncertainty: None,
        validation_bundle: None,
        final_convolution_sha256: None,
        supporting_source: None,
        correction_acceptance: None,
        audibility_veto: None,
        veto_adjudication: None,
        optimizer_evidence: None,
        stage_outcomes: Vec::new(),
        qa_seed_distribution: None,
        effective_config: None,
        t60_flatness_tolerance_s: None,
        operation_gates: None,

        provisional_decisions: Vec::new(),
        epa_provenance: None,
        playback_summary: None,
        ..Default::default()
    };

    let output = create_dsp_chain_output(channels, Some(metadata));
    let xtc = output
        .global_plugins
        .iter()
        .find(|plugin| plugin.plugin_type == "xtc")
        .expect("ctc metadata should export an xtc global plugin");

    assert_eq!(xtc.parameters["source_mode"], "roomeq_recommended");
    assert_eq!(
        xtc.parameters["recommended_matrix_file"],
        "/tmp/recommended_xtc_matrix.json"
    );
    assert_eq!(xtc.parameters["auto_gain_enabled"], false);
    assert_eq!(xtc.parameters["metadata"]["speakers"][2], "C");
    assert_eq!(xtc.parameters["metadata"]["head_positions"], 2);
    assert_eq!(xtc.parameters["metadata"]["driver_headroom_limited"], true);
    assert_eq!(
        xtc.parameters["metadata"]["room_eq_correction_channels"][0],
        "left"
    );
    assert_eq!(
        xtc.parameters["metadata"]["delivered_response"]["mean_crosstalk_db"],
        -24.0
    );
}

#[test]
fn test_get_driver_name() {
    // 2-way
    assert_eq!(get_driver_name(0, 2), "woofer");
    assert_eq!(get_driver_name(1, 2), "tweeter");

    // 3-way
    assert_eq!(get_driver_name(0, 3), "woofer");
    assert_eq!(get_driver_name(1, 3), "midrange");
    assert_eq!(get_driver_name(2, 3), "tweeter");

    // 4-way
    assert_eq!(get_driver_name(0, 4), "woofer");
    assert_eq!(get_driver_name(1, 4), "lower_midrange");
    assert_eq!(get_driver_name(2, 4), "upper_midrange");
    assert_eq!(get_driver_name(3, 4), "tweeter");

    // Fallback
    assert_eq!(get_driver_name(5, 8), "driver_5");
}

#[test]
fn test_extend_curve_to_full_range_already_full() {
    // Curve already covers 20 Hz – 20 kHz → returned as-is
    let curve = crate::Curve {
        freq: Array1::from(vec![20.0, 100.0, 1000.0, 10000.0, 20000.0]),
        spl: Array1::from(vec![0.0, 1.0, 2.0, 1.0, 0.0]),
        phase: None,
        ..Default::default()
    };
    let extended = extend_curve_to_full_range(&curve);
    assert_eq!(extended.freq.len(), curve.freq.len());
}

#[test]
fn test_extend_curve_to_full_range_narrow() {
    // Curve only covers 100 Hz – 500 Hz → extended to 20 Hz – 20 kHz
    let curve = crate::Curve {
        freq: Array1::from(vec![100.0, 200.0, 300.0, 400.0, 500.0]),
        spl: Array1::from(vec![-5.0, -3.0, 0.0, -2.0, -4.0]),
        phase: None,
        ..Default::default()
    };
    let extended = extend_curve_to_full_range(&curve);

    // Should have more points than the original
    assert!(extended.freq.len() > curve.freq.len());

    // First frequency should be ~20 Hz
    assert!(extended.freq[0] < 25.0);
    assert!(extended.freq[0] >= 20.0);

    // Last frequency should be ~20 kHz
    let last = *extended.freq.last().unwrap();
    assert!(last > 19000.0);
    assert!(last <= 20000.0);

    // SPL at extended low end should follow the local low-frequency slope.
    assert!(extended.spl[0] < -5.0);

    // SPL at extended high end should follow the local high-frequency slope.
    assert!(*extended.spl.last().unwrap() < -4.0);

    // Original data points should be preserved in the middle
    let orig_start = extended.freq.iter().position(|&f| f == 100.0).unwrap();
    assert_eq!(extended.spl[orig_start], -5.0);
}

#[test]
fn test_extend_curve_to_full_range_preserves_phase() {
    // Deployed-route replay coherently sums extended driver curves; the
    // extension must not destroy measured phase (regression: stereo 2.2 MSO
    // replay panicked in complex_sum_mains on phaseless extended drivers).
    let curve = crate::Curve {
        freq: Array1::from(vec![100.0, 200.0, 400.0]),
        spl: Array1::from(vec![70.0, 71.0, 72.0]),
        phase: Some(Array1::from(vec![10.0, 20.0, 30.0])),
        ..Default::default()
    };
    let extended = extend_curve_to_full_range(&curve);
    let phase = extended.phase.expect("extended curve must keep phase");
    assert_eq!(phase.len(), extended.freq.len());
    // Extended low edge holds the first measured phase; high edge the last.
    assert_eq!(phase[0], 10.0);
    assert_eq!(*phase.last().unwrap(), 30.0);
    // In-band points keep their measured phase.
    let at_100 = extended.freq.iter().position(|&f| f == 100.0).unwrap();
    assert_eq!(phase[at_100], 10.0);
    let at_400 = extended.freq.iter().position(|&f| f == 400.0).unwrap();
    assert_eq!(phase[at_400], 30.0);
}

#[test]
fn test_extend_curve_to_full_range_empty() {
    let curve = crate::Curve {
        freq: Array1::from(vec![]),
        spl: Array1::from(vec![]),
        phase: None,
        ..Default::default()
    };
    let extended = extend_curve_to_full_range(&curve);
    assert!(extended.freq.is_empty());
}

#[test]
fn extend_curve_to_full_range_preserves_malformed_curve_without_panicking() {
    let curve = crate::Curve {
        freq: Array1::from(vec![100.0]),
        spl: Array1::from(vec![]),
        phase: None,
        ..Default::default()
    };

    let extended = extend_curve_to_full_range(&curve);
    assert_eq!(extended.freq, curve.freq);
    assert_eq!(extended.spl, curve.spl);
}

#[test]
fn test_multisub_allpass_chain_has_eq_plugin_per_sub() {
    let chain = build_multisub_dsp_chain_with_allpass(
        "LFE",
        "subs",
        2,
        &[0.0, -3.0],
        &[0.0, 2.0],
        &[],
        None,
        None,
        None,
        Some(&[(60.0, 1.5), (80.0, 2.0)]),
        96000.0,
    );

    // Each sub should have an EQ plugin (the all-pass filter)
    let drivers = chain.drivers.unwrap();
    assert_eq!(drivers.len(), 2);

    // Sub 0: gain=0 (skipped), delay=0 (skipped), allpass → 1 plugin
    assert_eq!(
        drivers[0].plugins.len(),
        1,
        "Sub 0 should have 1 plugin (allpass), got {}",
        drivers[0].plugins.len()
    );
    assert_eq!(drivers[0].plugins[0].plugin_type, "eq");

    // Sub 1: gain=-3 (added), delay=2 (added), allpass → 3 plugins
    assert_eq!(
        drivers[1].plugins.len(),
        3,
        "Sub 1 should have 3 plugins (gain+delay+allpass), got {}",
        drivers[1].plugins.len()
    );
}

#[test]
fn test_multisub_advanced_chain_exports_per_sub_peq_polarity_and_multi_allpass() {
    let sample_rate = 48000.0;
    let sub_filters = vec![
        vec![Biquad::new(
            BiquadFilterType::Peak,
            45.0,
            sample_rate,
            2.0,
            -4.0,
        )],
        vec![Biquad::new(
            BiquadFilterType::Peak,
            70.0,
            sample_rate,
            1.5,
            -3.0,
        )],
    ];
    let allpass = vec![vec![(50.0, 1.2), (85.0, 2.0)], vec![(60.0, 1.4)]];
    let chain = build_multisub_dsp_chain_advanced(
        "LFE",
        "subs",
        2,
        &[0.0, -2.0],
        &[0.0, 3.0],
        &[],
        None,
        None,
        None,
        Some(&sub_filters),
        Some(&[true, false]),
        Some(&allpass),
        sample_rate,
    );

    let drivers = chain.drivers.unwrap();
    assert_eq!(drivers.len(), 2);
    assert_eq!(drivers[0].plugins[0].plugin_type, "eq");
    assert_eq!(drivers[0].plugins[1].plugin_type, "gain");
    assert!(
        drivers[0].plugins[1]
            .parameters
            .get("invert")
            .unwrap()
            .as_bool()
            .unwrap()
    );
    assert_eq!(drivers[0].plugins[2].plugin_type, "eq");
    assert_eq!(
        drivers[0].plugins[2]
            .parameters
            .get("filters")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(drivers[1].plugins.iter().any(|p| p.plugin_type == "delay"));
}

#[test]
fn test_same_frequency_grid_true() {
    use super::helpers::same_frequency_grid;
    let a = vec![100.0, 200.0, 400.0];
    let b = vec![100.0, 200.0, 400.0];
    assert!(same_frequency_grid(&a, &b));
}

#[test]
fn test_same_frequency_grid_false() {
    use super::helpers::same_frequency_grid;
    let a = vec![100.0, 200.0, 400.0];
    let b = vec![100.0, 250.0, 400.0];
    assert!(!same_frequency_grid(&a, &b));
}

#[test]
fn test_extend_curve_to_full_range_ignores_noisy_last_bin() {
    // Regression (measured 2.2_sigberg3 right_sub): a subwoofer measured to
    // 200 Hz whose dense linear tail ends one noisy bin higher reached
    // 1004 dB at 20 kHz under single-pair slope extrapolation. The edge
    // octave trend stays near the flat measured level instead.
    let mut freq: Vec<f64> =
        ndarray::Array1::logspace(10.0, 10.0_f64.log10(), 190.0_f64.log10(), 48).to_vec();
    freq.extend([192.0, 194.0, 196.0, 198.0, 199.0, 199.5, 200.0]);
    let len = freq.len();
    let mut spl = vec![53.0; len];
    spl[len - 1] = 53.8;
    let curve = crate::Curve {
        freq: ndarray::Array1::from_vec(freq),
        spl: ndarray::Array1::from_vec(spl),
        phase: Some(ndarray::Array1::zeros(len)),
        ..Default::default()
    };
    let extended = extend_curve_to_full_range(&curve);
    let last = *extended.freq.last().unwrap();
    assert!((19900.0..=20000.0).contains(&last));
    let max = extended
        .spl
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        max < 90.0,
        "noisy edge bin must not invent out-of-band level, got {max}"
    );
    let tail = *extended.spl.last().unwrap();
    assert!(
        (tail - 53.8).abs() < 30.0,
        "extended tail must stay near the measured edge, got {tail}"
    );
    // Original measurement points are preserved.
    let at_200 = extended
        .freq
        .iter()
        .position(|&f| f == 200.0)
        .expect("measured edge must survive");
    assert!((extended.spl[at_200] - 53.8).abs() < 1e-12);
}

#[test]
fn test_extend_curve_to_full_range_prepends_and_appends() {
    let curve = crate::Curve {
        freq: Array1::from_vec(vec![100.0, 200.0, 400.0]),
        spl: Array1::from_vec(vec![80.0, 80.0, 80.0]),
        phase: None,
        ..Default::default()
    };
    let extended = extend_curve_to_full_range(&curve);
    assert!(extended.freq[0] <= 21.0);
    assert!(*extended.freq.last().unwrap() >= 19900.0);
}

#[test]
fn test_get_driver_name_known_configs() {
    assert_eq!(super::helpers::get_driver_name(0, 2), "woofer");
    assert_eq!(super::helpers::get_driver_name(1, 2), "tweeter");
    assert_eq!(super::helpers::get_driver_name(1, 3), "midrange");
    assert_eq!(super::helpers::get_driver_name(2, 4), "upper_midrange");
}

#[test]
fn test_get_driver_name_fallback() {
    assert_eq!(super::helpers::get_driver_name(5, 6), "driver_5");
}

#[test]
fn test_compute_eq_response() {
    use roomeq_model::CurveData;
    let initial = CurveData {
        freq: vec![100.0, 200.0],
        spl: vec![80.0, 80.0],
        phase: None,
        norm_range: None,
        ..Default::default()
    };
    let final_curve = CurveData {
        freq: vec![100.0, 200.0],
        spl: vec![82.0, 79.0],
        phase: None,
        norm_range: None,
        ..Default::default()
    };
    let eq = super::compute::compute_eq_response(&initial, &final_curve);
    assert_eq!(eq.spl[0], 2.0);
    assert_eq!(eq.spl[1], -1.0);
}

#[test]
fn multichannel_epa_aligns_initial_and_final_channel_grids() {
    let curve = |freq: Vec<f64>| crate::Curve {
        spl: Array1::zeros(freq.len()),
        freq: Array1::from(freq),
        ..Default::default()
    };
    let left = curve(vec![20.0, 100.0, 1000.0, 5000.0, 20000.0]);
    let right = curve(vec![20.0, 80.0, 800.0, 8000.0, 20000.0]);
    let right_post = curve(vec![20.0, 60.0, 600.0, 6000.0, 20000.0]);
    let mut channels = HashMap::new();
    channels.insert(
        "Left".into(),
        build_channel_dsp_chain_with_curves("Left", None, vec![], &[], Some(&left), Some(&left)),
    );
    channels.insert(
        "Right".into(),
        build_channel_dsp_chain_with_curves(
            "Right",
            None,
            vec![],
            &[],
            Some(&right),
            Some(&right_post),
        ),
    );
    let aligned = super::compute::compute_epa_multichannel(&channels, &Default::default()).unwrap();
    let common = curve(vec![
        20.0, 60.0, 80.0, 100.0, 600.0, 800.0, 1000.0, 5000.0, 6000.0, 8000.0, 20000.0,
    ]);
    for chain in channels.values_mut() {
        chain.initial_curve = Some(roomeq_model::CurveData {
            freq: common.freq.to_vec(),
            spl: common.spl.to_vec(),
            phase: None,
            norm_range: None,
            ..Default::default()
        });
        chain.final_curve = chain.initial_curve.clone();
    }
    let reference =
        super::compute::compute_epa_multichannel(&channels, &Default::default()).unwrap();
    // Legacy scores use the union grid. Level-matched scores deliberately retain
    // the original baseline grid, so changing that baseline changes its receipt.
    assert_eq!(
        serde_json::to_value(&aligned.pre).unwrap(),
        serde_json::to_value(&reference.pre).unwrap()
    );
    assert_eq!(
        serde_json::to_value(&aligned.post).unwrap(),
        serde_json::to_value(&reference.post).unwrap()
    );
    assert_eq!(aligned.standard, reference.standard);
    let aligned_match = aligned.level_matched.unwrap();
    let reference_match = reference.level_matched.unwrap();
    assert_ne!(
        aligned_match.frequency_grid_sha256,
        reference_match.frequency_grid_sha256
    );
    assert_eq!(aligned_match.preference_delta, 0.0);
    assert_eq!(reference_match.preference_delta, 0.0);
}

#[test]
fn multichannel_epa_ignores_mismatched_zero_weight_lfe_grid() {
    let main = crate::Curve {
        freq: Array1::from(vec![20.0, 100.0, 1000.0, 5000.0, 20000.0]),
        spl: Array1::zeros(5),
        ..Default::default()
    };
    let lfe = crate::Curve {
        freq: Array1::from(vec![20.0, 80.0, 200.0]),
        spl: Array1::zeros(3),
        ..Default::default()
    };
    let mut channels = HashMap::new();
    channels.insert(
        "Left".to_string(),
        build_channel_dsp_chain_with_curves("Left", None, vec![], &[], Some(&main), Some(&main)),
    );
    channels.insert(
        "LFE".to_string(),
        build_channel_dsp_chain_with_curves("LFE", None, vec![], &[], Some(&lfe), Some(&lfe)),
    );

    assert!(
        super::compute::compute_epa_multichannel(&channels, &Default::default()).is_some(),
        "zero-weight LFE must not invalidate aggregation of full-range channels"
    );
}

#[test]
fn multichannel_and_per_channel_epa_anchor_raw_80db_spl_without_double_lifting() {
    let freqs = vec![20.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0, 20000.0];
    let raw_80 = crate::Curve {
        freq: Array1::from(freqs.clone()),
        spl: Array1::from_elem(freqs.len(), 80.0),
        ..Default::default()
    };
    let rel_0 = crate::Curve {
        freq: Array1::from(freqs),
        spl: Array1::zeros(7),
        ..Default::default()
    };
    let mut ch_raw = HashMap::new();
    ch_raw.insert(
        "L".to_string(),
        build_channel_dsp_chain_with_curves("L", None, vec![], &[], Some(&raw_80), Some(&raw_80)),
    );
    ch_raw.insert(
        "R".to_string(),
        build_channel_dsp_chain_with_curves("R", None, vec![], &[], Some(&raw_80), Some(&raw_80)),
    );
    let mut ch_rel = HashMap::new();
    ch_rel.insert(
        "L".to_string(),
        build_channel_dsp_chain_with_curves("L", None, vec![], &[], Some(&rel_0), Some(&rel_0)),
    );
    ch_rel.insert(
        "R".to_string(),
        build_channel_dsp_chain_with_curves("R", None, vec![], &[], Some(&rel_0), Some(&rel_0)),
    );

    let mc_raw = super::compute::compute_epa_multichannel(&ch_raw, &Default::default()).unwrap();
    let mc_rel = super::compute::compute_epa_multichannel(&ch_rel, &Default::default()).unwrap();
    assert!(
        (mc_raw.pre.total_loudness_sone - mc_rel.pre.total_loudness_sone).abs() < 1e-9,
        "raw 80 dB SPL curves must not double-lift sones: raw={} vs rel={}",
        mc_raw.pre.total_loudness_sone,
        mc_rel.pre.total_loudness_sone
    );
    assert!(
        mc_raw.pre.total_loudness_sone < 120.0,
        "75 phon stereo programme loudness must stay in realistic ~50-80 sone range, got {}",
        mc_raw.pre.total_loudness_sone
    );
}

#[test]
fn test_build_channel_dsp_chain_with_curves() {
    let freq = Array1::from(vec![100.0, 1000.0, 10000.0]);
    let initial = crate::Curve {
        freq: freq.clone(),
        spl: Array1::from(vec![0.0, 1.0, 2.0]),
        phase: None,
        ..Default::default()
    };
    let final_curve = crate::Curve {
        freq,
        spl: Array1::from(vec![2.0, 1.0, 0.0]),
        phase: None,
        ..Default::default()
    };

    let chain = build_channel_dsp_chain_with_curves(
        "center",
        Some(0.005),
        Vec::new(),
        &[],
        Some(&initial),
        Some(&final_curve),
    );

    assert_eq!(chain.channel, "center");
    assert!(chain.plugins.is_empty());
    assert!(chain.initial_curve.is_some());
    assert!(chain.final_curve.is_some());
    let initial_data = chain.initial_curve.unwrap();
    assert_eq!(initial_data.spl[0], 0.0);
    assert_eq!(initial_data.spl[2], 2.0);
}

#[test]
fn test_build_multidriver_dsp_chain_with_curves() {
    let sample_rate = 48000.0;
    let driver_curves: Vec<crate::Curve> = (0..2)
        .map(|i| crate::Curve {
            freq: Array1::from(vec![100.0, 1000.0]),
            spl: Array1::from(vec![80.0 + i as f64, 75.0 + i as f64]),
            phase: None,
            ..Default::default()
        })
        .collect();
    let initial = crate::Curve {
        freq: Array1::from(vec![100.0, 1000.0]),
        spl: Array1::from(vec![0.0, 0.0]),
        phase: None,
        ..Default::default()
    };
    let final_curve = crate::Curve {
        freq: Array1::from(vec![100.0, 1000.0]),
        spl: Array1::from(vec![1.0, -1.0]),
        phase: None,
        ..Default::default()
    };
    let eq = vec![Biquad::new(
        BiquadFilterType::Peak,
        800.0,
        sample_rate,
        1.5,
        -2.0,
    )];
    let driver_eqs: Vec<Vec<Biquad>> = vec![
        vec![Biquad::new(
            BiquadFilterType::Peak,
            200.0,
            sample_rate,
            1.0,
            1.0,
        )],
        vec![],
    ];

    let chain = build_multidriver_dsp_chain_with_curves(
        "left",
        &[0.0, -2.0],
        &[0.0, 0.5],
        None,
        &[2000.0],
        "LR24",
        &eq,
        Some(&driver_eqs),
        Some(&initial),
        Some(&final_curve),
        Some(&driver_curves),
    );

    assert_eq!(chain.channel, "left");
    assert!(chain.initial_curve.is_some());
    assert!(chain.final_curve.is_some());
    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers.len(), 2);
    assert!(drivers[0].initial_curve.is_some());
    assert!(drivers[1].initial_curve.is_some());
    assert!(drivers[0].plugins.iter().any(|p| p.plugin_type == "eq"));
    assert!(chain.plugins.iter().any(|p| p.plugin_type == "eq"));
}

#[test]
fn test_build_topology_chain_records_driver_measured_bands() {
    use super::build::build_topology_dsp_chain_with_curves;
    let driver_curves: Vec<crate::Curve> = vec![
        crate::Curve {
            freq: Array1::from(vec![10.0, 100.0, 200.0, 20000.0]),
            spl: Array1::from(vec![60.0, 61.0, 62.0, 63.0]),
            phase: None,
            ..Default::default()
        },
        crate::Curve {
            freq: Array1::from(vec![10.0, 100.0, 20000.0]),
            spl: Array1::from(vec![65.0, 66.0, 64.0]),
            phase: None,
            ..Default::default()
        },
    ];
    let names = vec!["left_sub".to_string(), "left_main".to_string()];
    let bands = [[10.0, 199.951172], [10.0, 19964.99]];
    let chain = build_topology_dsp_chain_with_curves(
        "L",
        &names,
        &[0, 1],
        &[0.0, 0.0],
        &[0.0, 0.0],
        &[false, false],
        &[100.0],
        "LR24",
        &[],
        &[vec![], vec![]],
        &driver_curves,
        Some(&bands),
    );
    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers.len(), 2);
    assert_eq!(drivers[0].measured_band_hz, Some([10.0, 199.951172]));
    assert_eq!(drivers[1].measured_band_hz, Some([10.0, 19964.99]));
    // Without bands the field stays absent for backward compatibility.
    let chain = build_topology_dsp_chain_with_curves(
        "L",
        &names,
        &[0, 1],
        &[0.0, 0.0],
        &[0.0, 0.0],
        &[false, false],
        &[100.0],
        "LR24",
        &[],
        &[vec![], vec![]],
        &driver_curves,
        None,
    );
    let drivers = chain.drivers.as_ref().unwrap();
    assert!(
        drivers
            .iter()
            .all(|driver| driver.measured_band_hz.is_none())
    );
}

#[test]
fn test_build_multisub_dsp_chain_with_curves() {
    let freq = Array1::from(vec![50.0, 100.0]);
    let sub_curves: Vec<crate::Curve> = (0..2)
        .map(|i| crate::Curve {
            freq: freq.clone(),
            spl: Array1::from(vec![80.0 + i as f64, 78.0 + i as f64]),
            phase: None,
            ..Default::default()
        })
        .collect();
    let initial = crate::Curve {
        freq: freq.clone(),
        spl: Array1::from(vec![0.0, 0.0]),
        phase: None,
        ..Default::default()
    };
    let final_curve = crate::Curve {
        freq,
        spl: Array1::from(vec![0.0, 0.0]),
        phase: None,
        ..Default::default()
    };

    let chain = build_multisub_dsp_chain_with_curves(
        "lfe",
        "subs",
        2,
        &[0.0, -1.0],
        &[0.0, 2.0],
        &[],
        Some(&initial),
        Some(&final_curve),
        Some(&sub_curves),
    );

    assert_eq!(chain.channel, "lfe");
    assert!(chain.initial_curve.is_some());
    assert!(chain.final_curve.is_some());
    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers.len(), 2);
    assert_eq!(drivers[0].name, "subs_1");
    assert_eq!(drivers[1].name, "subs_2");
    assert!(drivers[1].plugins.iter().any(|p| p.plugin_type == "delay"));
}

#[test]
fn test_build_dba_dsp_chain_with_curves() {
    let driver_curves: Vec<crate::Curve> = (0..2)
        .map(|i| crate::Curve {
            freq: Array1::from(vec![50.0, 100.0]),
            spl: Array1::from(vec![80.0 + i as f64, 78.0 + i as f64]),
            phase: None,
            ..Default::default()
        })
        .collect();

    let chain = build_dba_dsp_chain_with_curves(
        "dba",
        &[0.0, -3.0],
        &[0.0, 2.5],
        &[],
        None,
        None,
        Some(&driver_curves),
    );

    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers[0].name, "Front Array");
    assert_eq!(drivers[1].name, "Rear Array");
    assert!(drivers[0].initial_curve.is_some());
    assert!(drivers[1].initial_curve.is_some());
    let rear_gain = drivers[1]
        .plugins
        .iter()
        .find(|p| p.plugin_type == "gain")
        .unwrap();
    assert!(rear_gain.parameters["invert"].as_bool().unwrap());
}

#[test]
fn test_build_cardioid_dsp_chain_with_curves() {
    let driver_curves: Vec<crate::Curve> = (0..2)
        .map(|i| crate::Curve {
            freq: Array1::from(vec![50.0, 100.0]),
            spl: Array1::from(vec![80.0 + i as f64, 78.0 + i as f64]),
            phase: None,
            ..Default::default()
        })
        .collect();

    let chain = build_cardioid_dsp_chain_with_curves(
        "sub",
        &[0.0, -6.0],
        &[0.0, 3.0],
        &[],
        None,
        None,
        Some(&driver_curves),
    );

    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(drivers[0].name, "Front Sub");
    assert_eq!(drivers[1].name, "Rear Sub");
    assert!(drivers[0].initial_curve.is_some());
    let rear_gain = drivers[1]
        .plugins
        .iter()
        .find(|p| p.plugin_type == "gain")
        .unwrap();
    assert!(rear_gain.parameters["invert"].as_bool().unwrap());
}

#[test]
fn test_build_mixed_mode_crossover_chain_fir_low() {
    let sample_rate = 48000.0;
    let mixed_config = MixedModeConfig {
        crossover_freq: 300.0,
        crossover_type: "LR24".to_string(),
        fir_band: "low".to_string(),
    };
    let eq = vec![Biquad::new(
        BiquadFilterType::Peak,
        1000.0,
        sample_rate,
        1.0,
        -2.0,
    )];
    let initial = crate::Curve {
        freq: Array1::from(vec![100.0, 1000.0]),
        spl: Array1::from(vec![0.0, 0.0]),
        phase: None,
        ..Default::default()
    };

    let chain = build_mixed_mode_crossover_chain(
        "left",
        &mixed_config,
        &eq,
        "fir.wav",
        true,
        42.0,
        Some(&initial),
    );

    assert_eq!(chain.plugins.len(), 5);
    assert_eq!(chain.plugins[0].plugin_type, "band_split");
    assert_eq!(chain.plugins[1].plugin_type, "convolution");
    assert_eq!(
        chain.plugins[1].parameters["channels"],
        serde_json::json!([0, 1])
    );
    assert_eq!(chain.plugins[2].plugin_type, "delay");
    assert_eq!(
        chain.plugins[2].parameters["channels"],
        serde_json::json!([2, 3])
    );
    assert_eq!(chain.plugins[2].parameters["delay_ms"], 42.0);
    assert_eq!(chain.plugins[3].plugin_type, "eq");
    assert_eq!(
        chain.plugins[3].parameters["channels"],
        serde_json::json!([2, 3])
    );
    assert_eq!(chain.plugins[4].plugin_type, "band_merge");
    assert!(chain.plugins.iter().all(|plugin| {
        plugin.parameters[crate::topology::CORRECTION_STAGE_PARAMETER].as_str()
            == Some(crate::topology::HYBRID_CROSSOVER_CORRECTION_STAGE)
    }));
    assert!(chain.initial_curve.is_some());
}

#[test]
fn test_build_mixed_mode_crossover_chain_fir_high() {
    let sample_rate = 48000.0;
    let mixed_config = MixedModeConfig {
        crossover_freq: 500.0,
        crossover_type: "LR48".to_string(),
        fir_band: "high".to_string(),
    };
    let eq = vec![Biquad::new(
        BiquadFilterType::Peak,
        2000.0,
        sample_rate,
        1.0,
        -2.0,
    )];

    let chain = build_mixed_mode_crossover_chain(
        "right",
        &mixed_config,
        &eq,
        "hfir.wav",
        false,
        21.0,
        None,
    );

    assert_eq!(chain.plugins.len(), 5);
    assert_eq!(chain.plugins[0].plugin_type, "band_split");
    assert_eq!(chain.plugins[1].plugin_type, "convolution");
    assert_eq!(
        chain.plugins[1].parameters["channels"],
        serde_json::json!([2, 3])
    );
    assert_eq!(chain.plugins[2].plugin_type, "delay");
    assert_eq!(
        chain.plugins[2].parameters["channels"],
        serde_json::json!([0, 1])
    );
    assert_eq!(chain.plugins[2].parameters["delay_ms"], 21.0);
    assert_eq!(chain.plugins[3].plugin_type, "eq");
    assert_eq!(
        chain.plugins[3].parameters["channels"],
        serde_json::json!([0, 1])
    );
    assert_eq!(chain.plugins[4].plugin_type, "band_merge");
    assert!(chain.plugins.iter().all(|plugin| {
        plugin.parameters[crate::topology::CORRECTION_STAGE_PARAMETER].as_str()
            == Some(crate::topology::HYBRID_CROSSOVER_CORRECTION_STAGE)
    }));
}

#[test]
fn test_create_band_split_plugin() {
    let plugin = create_band_split_plugin(200.0, "LR24");
    assert_eq!(plugin.plugin_type, "band_split");
    assert_eq!(plugin.parameters["frequency"].as_f64().unwrap(), 200.0);
    assert_eq!(plugin.parameters["type"].as_str().unwrap(), "LR24");
}

#[test]
fn test_create_band_merge_plugin() {
    let plugin = create_band_merge_plugin(3);
    assert_eq!(plugin.plugin_type, "band_merge");
    assert_eq!(plugin.parameters["bands"].as_u64().unwrap(), 3);
}

#[test]
fn test_create_sparse_matrix_plugin() {
    let metadata = serde_json::json!({"role": "lfe"});
    let plugin = create_sparse_matrix_plugin(
        vec![0, 1],
        vec![2],
        vec![0.5_f32, 0.5],
        "home_cinema_bass_management",
        metadata.clone(),
    );
    assert_eq!(plugin.plugin_type, "matrix");
    assert_eq!(
        plugin.parameters["label"].as_str().unwrap(),
        "home_cinema_bass_management"
    );
    assert_eq!(
        plugin.parameters["input_channel_map"],
        serde_json::json!([0, 1])
    );
    assert_eq!(
        plugin.parameters["output_channel_map"],
        serde_json::json!([2])
    );
    assert_eq!(plugin.parameters["matrix"], serde_json::json!([0.5, 0.5]));
    assert_eq!(plugin.parameters["metadata"], metadata);
}

#[test]
fn test_create_crossover_plugin_linearphase_includes_fir_taps() {
    let plugin = create_crossover_plugin("linearphase", 100.0, "low");
    assert_eq!(plugin.plugin_type, "crossover");
    assert!(
        plugin.parameters.get("fir_taps").is_some(),
        "linearphase crossover should include fir_taps"
    );
}

#[test]
fn per_driver_low_pass_stamps_one_crossover_per_sub() {
    let mut chain = build_multisub_dsp_chain("lfe", "subs", 2, &[0.0, -1.0], &[0.0, 2.0], &[]);
    let plans = vec![
        Some(PerDriverLowPass {
            frequency_hz: 80.0,
            crossover_type: "LR24".to_string(),
        }),
        Some(PerDriverLowPass {
            frequency_hz: 95.5,
            crossover_type: "LR24".to_string(),
        }),
    ];
    stamp_per_driver_low_passes(chain.drivers.as_mut().unwrap(), &plans, None);

    let drivers = chain.drivers.as_ref().unwrap();
    assert_eq!(driver_low_pass(&drivers[0]).unwrap().0, 80.0);
    assert_eq!(driver_low_pass(&drivers[1]).unwrap().0, 95.5);
    for driver in drivers {
        let low_passes: Vec<_> = driver
            .plugins
            .iter()
            .filter(|plugin| {
                plugin.plugin_type == "crossover"
                    && plugin.parameters.get("output").and_then(|v| v.as_str()) == Some("low")
            })
            .collect();
        assert_eq!(
            low_passes.len(),
            1,
            "driver '{}' must carry exactly one low-pass",
            driver.name
        );
        assert_eq!(
            low_passes[0]
                .parameters
                .get("type")
                .and_then(|v| v.as_str()),
            Some("LR24")
        );
    }
}

#[test]
fn per_driver_low_pass_skips_unset_and_invalid_entries() {
    let mut chain = build_multisub_dsp_chain("lfe", "subs", 2, &[0.0, 0.0], &[0.0, 0.0], &[]);
    let plugin_count = chain.drivers.as_ref().unwrap()[1].plugins.len();
    let plans = vec![
        None,
        Some(PerDriverLowPass {
            frequency_hz: f64::NAN,
            crossover_type: "LR24".to_string(),
        }),
    ];
    stamp_per_driver_low_passes(chain.drivers.as_mut().unwrap(), &plans, None);

    let drivers = chain.drivers.as_ref().unwrap();
    assert!(driver_low_pass(&drivers[0]).is_none());
    assert!(driver_low_pass(&drivers[1]).is_none());
    assert_eq!(drivers[1].plugins.len(), plugin_count);
}

#[test]
fn per_driver_low_pass_stage_tag_is_applied_when_requested() {
    let mut chain = build_multisub_dsp_chain("lfe", "subs", 1, &[0.0], &[0.0], &[]);
    let plans = vec![Some(PerDriverLowPass {
        frequency_hz: 80.0,
        crossover_type: "LR24".to_string(),
    })];
    stamp_per_driver_low_passes(chain.drivers.as_mut().unwrap(), &plans, Some("post_route"));

    let drivers = chain.drivers.as_ref().unwrap();
    let plugin = drivers[0]
        .plugins
        .iter()
        .find(|plugin| plugin.plugin_type == "crossover")
        .unwrap();
    assert_eq!(
        plugin
            .parameters
            .get("room_eq_stage")
            .and_then(|v| v.as_str()),
        Some("post_route")
    );
}

#[test]
fn per_driver_low_pass_empty_plan_keeps_legacy_chain_identical() {
    let mut chain = build_multisub_dsp_chain("lfe", "subs", 2, &[1.5, -1.0], &[0.5, 2.0], &[]);
    let before = serde_json::to_value(&chain).unwrap();
    stamp_per_driver_low_passes(chain.drivers.as_mut().unwrap(), &[], None);
    assert_eq!(serde_json::to_value(&chain).unwrap(), before);
}

#[test]
fn test_create_labeled_eq_plugin() {
    let sample_rate = 48000.0;
    let filters = vec![Biquad::new(
        BiquadFilterType::Peak,
        1000.0,
        sample_rate,
        2.0,
        -3.0,
    )];
    let plugin = create_labeled_eq_plugin(&filters, "room_eq_correction");
    assert_eq!(plugin.plugin_type, "eq");
    assert_eq!(
        plugin.parameters["label"].as_str().unwrap(),
        "room_eq_correction"
    );
    let filter_arr = plugin.parameters["filters"].as_array().unwrap();
    assert_eq!(filter_arr.len(), 1);
}
