use roomeq_workflow::export_formats::ExportFormat;
use roomeq_model::DspGraph;
use serde_json::json;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn wav(path: &Path, taps: [i32; 2]) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 48_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).unwrap();
    for tap in taps {
        writer.write_sample(tap).unwrap();
    }
    writer.finalize().unwrap();
}

fn play(package: &Path, pcm: &Path) -> Output {
    Command::new(std::env::var("ROOMEQ_CAMILLADSP_BIN").expect("CamillaDSP is required"))
        .current_dir(package)
        .arg("room.yaml")
        .stdin(Stdio::from(std::fs::File::open(pcm).unwrap()))
        .output()
        .unwrap()
}

fn max_errors(output: &Output, frames: usize) -> [f64; 3] {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout.len(), frames * 3 * 4);
    let mut errors = [0.0_f64; 3];
    for (index, bytes) in output.stdout.as_chunks::<4>().0.iter().enumerate() {
        let frame = index / 3;
        let channel = index % 3;
        let start = 128 * (channel + 1);
        let taps = if channel == 1 {
            [-0.5, 0.125]
        } else {
            [0.75, -0.25]
        };
        let expected = match frame.checked_sub(start) {
            Some(0) => taps[0] * f64::from(1 << 27),
            Some(1) => taps[1] * f64::from(1 << 27),
            _ => 0.0,
        };
        let actual = i32::from_le_bytes(*bytes) as f64;
        errors[channel] = errors[channel].max((actual - expected).abs());
    }
    errors
}

#[test]
#[ignore = "requires ROOMEQ_CAMILLADSP_BIN"]
fn tool_contract_camilladsp_relocated_colliding_sidecars() {
    let root = tempfile::tempdir().unwrap();
    let source = root.path().join("source");
    let published = root.path().join("published");
    std::fs::create_dir(&published).unwrap();
    let a = [1_610_612_736, -536_870_912];
    let b = [-1_073_741_824, 268_435_456];
    for (dir, taps) in [("a", a), ("b", b), ("c", a)] {
        wav(&source.join(dir).join("ir.wav"), taps);
    }
    let a_bytes = std::fs::read(source.join("a/ir.wav")).unwrap();
    let graph: DspGraph = serde_json::from_value(json!({
        "version": "1.3.0",
        "channels": {
            "left": {"channel": "left", "plugins": [{"plugin_type": "convolution", "parameters": {"ir_file": "a/ir.wav"}}]},
            "right": {"channel": "right", "plugins": [{"plugin_type": "convolution", "parameters": {"ir_file": "b/ir.wav"}}]},
            "center": {"channel": "center", "plugins": [{"plugin_type": "convolution", "parameters": {"ir_file": "c/ir.wav"}}]}
        }
    })).unwrap();
    let destination = published.join("room.yaml");
    let publish = || {
        roomeq_workflow::export_dsp_chain_with_convolution_sidecars(
            &graph,
            ExportFormat::CamillaDsp,
            &destination,
            48_000.0,
            &source,
        )
    };
    publish().unwrap();
    let mut before: Vec<_> = std::fs::read_dir(&published)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            (
                path.file_name().unwrap().to_owned(),
                std::fs::read(path).unwrap(),
            )
        })
        .collect();
    before.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        before.len(),
        3,
        "one config and two distinct FIR files expected"
    );

    std::fs::remove_file(source.join("b/ir.wav")).unwrap();
    assert!(publish().is_err(), "missing source must reject publication");
    let mut after: Vec<_> = std::fs::read_dir(&published)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            (
                path.file_name().unwrap().to_owned(),
                std::fs::read(path).unwrap(),
            )
        })
        .collect();
    after.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(before, after, "failed publication changed prior package");

    let relocated = root.path().join("relocated");
    std::fs::rename(&published, &relocated).unwrap();
    std::fs::remove_dir_all(&source).unwrap();
    let frames = 8192;
    let mut input = vec![0_i32; frames * 3];
    for channel in 0..3 {
        input[128 * (channel + 1) * 3 + channel] = 1 << 27;
    }
    let pcm = root.path().join("input.pcm");
    std::fs::write(
        &pcm,
        input
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let good = max_errors(&play(&relocated, &pcm), frames);
    assert!(
        good.iter().all(|error| *error <= 4.0),
        "relocated PCM errors: {good:?}"
    );

    let b_file = before
        .iter()
        .find(|(_, bytes)| bytes.starts_with(b"RIFF") && *bytes != a_bytes)
        .unwrap();
    let b_path = relocated.join(&b_file.0);
    std::fs::write(&b_path, &a_bytes).unwrap();
    let wrong = max_errors(&play(&relocated, &pcm), frames);
    assert!(
        wrong[1] > 4.0,
        "wrong but valid FIR escaped PCM oracle: {wrong:?}"
    );
    std::fs::remove_file(&b_path).unwrap();
    let missing = play(&relocated, &pcm);
    assert!(
        !missing.status.success(),
        "backend accepted missing sidecar"
    );
    println!(
        "relocated PCM max errors {good:?}; wrong valid FIR errors {wrong:?}; missing FIR exit {}",
        missing.status
    );
}
