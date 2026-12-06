use std::fs;
use std::process::Command;

#[test]
fn requested_report_is_written_or_the_command_fails() {
    let dir = tempfile::tempdir().unwrap();
    let curve = dir.path().join("curve.csv");
    fs::write(
        &curve,
        "frequency,spl\n20,0\n50,0\n100,0\n500,1\n1000,0\n5000,0\n10000,0\n20000,0\n",
    )
    .unwrap();
    let run = |output: &str| {
        Command::new(env!("CARGO_BIN_EXE_autoeq"))
            .current_dir(dir.path())
            .env("RUST_LOG", "info")
            .args(["--curve", curve.to_str().unwrap()])
            .args(["--num-filters", "1", "--maxeval", "100", "--seed", "42"])
            .args(["--no-parallel", "--output", output])
            .output()
            .unwrap()
    };

    let success = run("report.png");
    assert!(
        success.status.success(),
        "{}",
        String::from_utf8_lossy(&success.stderr)
    );
    let html = fs::read_to_string(dir.path().join("report.html")).unwrap();
    assert!(html.contains("IIR Filter Optimization Results"));
    assert!(String::from_utf8_lossy(&success.stderr).contains("report.html"));

    fs::create_dir(dir.path().join("blocked.html")).unwrap();
    let failure = run("blocked.png");
    assert!(!failure.status.success());
    assert!(
        String::from_utf8_lossy(&failure.stderr).contains("failed to generate requested report")
    );
    assert!(dir.path().join("blocked.html").is_dir());
}

#[test]
fn multi_driver_requested_report_failure_returns_nonzero() {
    let dir = tempfile::tempdir().unwrap();
    let curve = dir.path().join("driver.csv");
    fs::write(
        &curve,
        "frequency,spl,phase_deg\n20,0,0\n50,0,0\n100,0,0\n500,1,0\n1000,0,0\n5000,0,0\n10000,0,0\n20000,0,0\n",
    )
    .unwrap();
    fs::create_dir(dir.path().join("blocked.html")).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_autoeq"))
        .current_dir(dir.path())
        .args(["--loss", "drivers-flat", "--driver1"])
        .arg(&curve)
        .arg("--driver2")
        .arg(&curve)
        .args([
            "--maxeval",
            "100",
            "--seed",
            "42",
            "--output",
            "blocked.png",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("failed to generate requested report")
    );
    assert!(dir.path().join("blocked.html").is_dir());
}
