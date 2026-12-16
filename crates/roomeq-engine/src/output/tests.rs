use super::build::build_supporting_source_dsp_chains;
use super::create::create_eq_plugin;
use super::create::create_gain_plugin;
use super::create::create_gain_plugin_with_invert;
use math_audio_iir_fir::Biquad;
use math_audio_iir_fir::BiquadFilterType;
use ndarray::Array1;
use roomeq_model::{
    SupportingSourceConfig,
    SupportingSourceDecorrelation,
};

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

