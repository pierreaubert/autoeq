//! Property-based tests for `roomeq-workflow` export conformance, WAV round-trips, and stereo power averaging.

use autoeq_core::Curve;
use autoeq_core::curve_transforms::create_log_frequency_grid;
use ndarray::Array1;
use proptest::prelude::*;
use roomeq_model::{DspGraph, Plugin};
use roomeq_workflow::export_formats::roundtrip::{
    encode_mono_f32_wav, verify_biquad_json_roundtrip,
};
use roomeq_workflow::export_formats::{ExportFormat, parse_biquad_filter_type, render_dsp_graph};
use roomeq_workflow::topology::power_averaged_stereo_curve;
use std::io::Cursor;

fn proptest_cfg() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(64);
    ProptestConfig::with_cases(cases)
}

fn export_format_strategy() -> impl Strategy<Value = ExportFormat> {
    prop_oneof![
        Just(ExportFormat::CamillaDsp),
        Just(ExportFormat::EqualizerApo),
        Just(ExportFormat::EasyEffects),
        Just(ExportFormat::Wavelet),
        Just(ExportFormat::PipeWire),
        Just(ExportFormat::RoonDsp),
        Just(ExportFormat::Rew),
        Just(ExportFormat::BiquadCoefficients),
    ]
}

fn simple_eq_graph(channels: &[&str], freq_hz: f64, q: f64, gain_db: f64) -> DspGraph {
    let eq_plugin = Plugin {
        kind: "eq".to_string(),
        parameters: serde_json::json!({
            "filters": [{
                "filter_type": "peak",
                "freq": freq_hz,
                "q": q,
                "db_gain": gain_db
            }]
        }),
    };
    let mut graph = DspGraph::new("1.0.0");
    for &ch in channels {
        graph.add_channel(ch, vec![eq_plugin.clone()]);
    }
    graph
}

proptest! {
    #![proptest_config(proptest_cfg())]

    #[test]
    fn encode_mono_f32_wav_roundtrips_samples_exactly(
        samples in prop::collection::vec(-1.0_f32..=1.0_f32, 1..=256),
        srate in prop_oneof![Just(44_100_u32), Just(48_000_u32), Just(96_000_u32)],
    ) {
        let bytes = encode_mono_f32_wav(&samples, srate);
        let mut reader = hound::WavReader::new(Cursor::new(bytes)).expect("valid wav");
        let spec = reader.spec();
        prop_assert_eq!(spec.channels, 1);
        prop_assert_eq!(spec.sample_rate, srate);
        let decoded: Vec<f32> = reader
            .samples::<f32>()
            .map(|r| r.expect("sample"))
            .collect();
        prop_assert_eq!(decoded.len(), samples.len());
        for (&a, &b) in samples.iter().zip(&decoded) {
            prop_assert!((a - b).abs() < 1e-6, "WAV mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn export_render_is_deterministic_across_all_formats(
        fmt in export_format_strategy(),
        freq_hz in 40.0_f64..12_000.0,
        q in 0.5_f64..8.0,
        gain_db in -10.0_f64..6.0,
    ) {
        let channels: &[&str] = match fmt {
            ExportFormat::Rew | ExportFormat::Wavelet => &["L"],
            _ => &["L", "R"],
        };
        let graph = simple_eq_graph(channels, freq_hz, q, gain_db);
        let a = render_dsp_graph(&graph, fmt, 48_000.0).expect("render a");
        let b = render_dsp_graph(&graph, fmt, 48_000.0).expect("render b");
        prop_assert_eq!(&a, &b, "non-deterministic export for {:?}", fmt);
        prop_assert!(!a.is_empty());
        prop_assert!(!fmt.default_extension().is_empty());
        prop_assert!(!fmt.default_file_name().is_empty());
    }

    #[test]
    fn biquad_json_roundtrip_passes_for_valid_peq_graph(
        freq_hz in 40.0_f64..12_000.0,
        q in 0.5_f64..8.0,
        gain_db in -10.0_f64..6.0,
    ) {
        let graph = simple_eq_graph(&["L", "R"], freq_hz, q, gain_db);
        let report = verify_biquad_json_roundtrip(&graph, 48_000.0, 1e-6)
            .expect("biquad roundtrip passes");
        prop_assert!(report.max_abs_coefficient_error <= 1e-6);
    }

    #[test]
    fn power_averaged_stereo_curve_is_symmetric_and_bounded(
        l_vals in prop::collection::vec(60.0_f64..95.0, 16),
        r_vals in prop::collection::vec(60.0_f64..95.0, 16),
    ) {
        let freq = create_log_frequency_grid(16, 20.0, 20_000.0);
        let left = Curve { freq: freq.clone(), spl: Array1::from_vec(l_vals.clone()), phase: None, ..Default::default() };
        let right = Curve { freq, spl: Array1::from_vec(r_vals.clone()), phase: None, ..Default::default() };
        let avg_lr = power_averaged_stereo_curve(&left, &right);
        let avg_rl = power_averaged_stereo_curve(&right, &left);

        for i in 0..16 {
            let lo = l_vals[i].min(r_vals[i]);
            let hi = l_vals[i].max(r_vals[i]);
            prop_assert!((avg_lr.spl[i] - avg_rl.spl[i]).abs() < 1e-9, "not symmetric");
            prop_assert!(avg_lr.spl[i] >= lo - 1e-9 && avg_lr.spl[i] <= hi + 1e-9,
                "power average {} outside [{}, {}]", avg_lr.spl[i], lo, hi);
        }
    }
}

#[test]
fn parse_biquad_filter_type_accepts_known_names() {
    for name in ["peak", "lowshelf", "highshelf", "lowpass", "highpass"] {
        assert!(
            parse_biquad_filter_type(name).is_ok(),
            "failed to parse {name}"
        );
    }
}
