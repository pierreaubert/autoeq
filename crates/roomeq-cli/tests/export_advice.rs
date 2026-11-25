use std::process::Command;

#[test]
fn dry_run_reports_target_capabilities_and_protection() {
    let dir = tempfile::tempdir().unwrap();
    let mut config: serde_json::Value =
        serde_json::from_str(include_str!("../schemas/test_config_2_1.json")).unwrap();
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/data/roomeq/test_speaker_right.csv");
    for speaker in ["left", "right", "sub"] {
        config["speakers"][speaker]["path"] = fixture.to_string_lossy().into_owned().into();
    }
    config["optimizer"]["finalization"]["subwoofer_limiter"] = true.into();
    let path = dir.path().join("room.json");
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    for (format, expected) in [
        (
            "camilladsp",
            "can represent standard bass-management routing",
        ),
        ("wavelet", "cannot represent routed bass-management graphs"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
            .args([
                "--config",
                path.to_str().unwrap(),
                "--output",
                dir.path().join("out.json").to_str().unwrap(),
                "--dry-run",
                "--export-format",
                format,
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(stdout.contains(expected), "{stdout}");
        assert!(
            stdout.contains("native playback with protection"),
            "{stdout}"
        );
        assert!(
            stdout.contains("realized graph, operating rate, and convolution resources"),
            "{stdout}"
        );
        assert_eq!(
            stdout.contains("Wavelet normalizes imported profiles"),
            format == "wavelet",
            "{stdout}"
        );
        assert!(!stdout.contains("requires a serial graph"), "{stdout}");
    }

    // A rejected optimization still presents the advice before the solve.
    config["optimizer"]["max_iter"] = 0.into();
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_roomeq"))
        .args([
            "--config",
            path.to_str().unwrap(),
            "--output",
            dir.path().join("out.json").to_str().unwrap(),
            "--export-format",
            "camilladsp",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("Export preflight:"), "{stderr}");
    assert!(
        stderr.contains("native playback with protection"),
        "{stderr}"
    );
}
