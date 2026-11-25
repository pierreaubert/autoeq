use super::{
    ExportFormat, PluginConfigWrapper, benchmark, case_directory, channel, output_with_plugins,
    render_dsp_chain, save_and_render,
};
use serde_json::json;
use std::path::PathBuf;

fn delay(ms: f64) -> PluginConfigWrapper {
    PluginConfigWrapper {
        plugin_type: "delay".into(),
        parameters: json!({"delay_ms":ms}),
    }
}

#[test]
fn fractional_delay_note_uses_the_playback_clock_and_keeps_the_requested_time() {
    let graph = output_with_plugins(vec![delay(0.25), delay(0.25)]);
    let preset = |hz| render_dsp_chain(&graph, ExportFormat::EqualizerApo, hz).unwrap();
    assert!(!preset(48_000.0).contains("whole samples"));
    assert!(preset(44_100.0).contains("Fractional delay at 44100 Hz (22.05 samples requested)"));
    assert!(preset(44_100.0).contains("Delay: 0.500000000 ms"));
    assert!(render_dsp_chain(&graph, ExportFormat::EqualizerApo, f64::NAN).is_err());
    let tiny = output_with_plugins(vec![delay(1e-10)]);
    let text = render_dsp_chain(&tiny, ExportFormat::EqualizerApo, 48_000.0).unwrap();
    assert!(text.contains("whole samples"));
    let ms = text
        .lines()
        .find_map(|l| l.strip_prefix("Delay: "))
        .unwrap()
        .strip_suffix(" ms")
        .unwrap();
    assert_eq!(ms.parse::<f64>().unwrap(), 1e-10);
}

#[test]
#[ignore = "requires Equalizer APO Benchmark.exe"]
fn equalizer_apo_benchmark_processes_real_pcm_fractional_delays() {
    // These two measured-room settings lie on opposite sides of half a sample at 48 kHz.
    let times = [0.1134499358116432, 0.6633912956023105];
    let mut graph = output_with_plugins(vec![delay(times[0])]);
    graph
        .channels
        .insert("right".into(), channel("right", vec![delay(times[1])]));
    let command = std::env::var("ROOMEQ_EQUALIZER_APO_PCM_CMD").unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let root = std::env::var_os("ROOMEQ_EQUALIZER_APO_EVIDENCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| scratch.path().to_owned());
    let mut input = vec![[0.0; 2]; 4096];
    input[128][0] = 0.25;
    input[256][1] = -0.25;
    for (rate, expected_samples) in [(44_100, [5, 29]), (48_000, [5, 32]), (96_000, [11, 64])] {
        let dir = case_directory(&root, &format!("{rate}-fractional-delay"));
        let preset = save_and_render(&dir, &graph, rate);
        assert_eq!(preset.matches("plays whole samples").count(), 2);
        let frames = benchmark(&command, &dir, &preset, &input, rate);
        let mut channels = Vec::new();
        for (ch, side, at, expected_peak) in [(0, "L", 128, 8192), (1, "R", 256, -8192)] {
            let (peak_frame, peak) = frames
                .iter()
                .enumerate()
                .max_by_key(|(_, f)| f[ch].unsigned_abs())
                .unwrap();
            let other = frames
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != peak_frame)
                .map(|(_, f)| f[ch].unsigned_abs())
                .max()
                .unwrap();
            channels.push(json!({"channel":side, "requested_ms":times[ch],
                "requested_samples":times[ch]*f64::from(rate)/1000.0, "input_frame":at, "output_peak_frame":peak_frame,
                "signed_peak_pcm16":peak[ch], "largest_other_sample_pcm16":other}));
            assert_eq!(
                peak_frame,
                at + expected_samples[ch],
                "APO delay on channel {ch} at {rate} Hz"
            );
            assert!(
                (i32::from(peak[ch]) - expected_peak).abs() <= 1 && other <= 1,
                "APO signed impulse on channel {ch}"
            );
        }
        std::fs::write(
            dir.join("result.json"),
            serde_json::to_vec_pretty(&json!({
                "sample_rate_hz":rate, "channels":channels
            }))
            .unwrap(),
        )
        .unwrap();
    }
}
