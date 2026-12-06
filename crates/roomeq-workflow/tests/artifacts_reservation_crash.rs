use roomeq_workflow::artifacts::roomeq::{ConvolutionArtifactKind, reserve_convolution_artifact};
use std::fs;
use std::process::{Child, Command};
use std::time::{Duration, Instant};

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn killed_reservation_is_skipped_by_concurrent_and_retry_writers() {
    const CHILD_DIR: &str = "AUTOEQ_ARTIFACT_CRASH_TEST_DIR";
    const PARTIAL: &str = "AUTOEQ_ARTIFACT_CRASH_TEST_PARTIAL";
    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        let dir = std::path::PathBuf::from(dir);
        let reservation =
            reserve_convolution_artifact(&dir, "left", ConvolutionArtifactKind::Fir, 48_000.0)
                .unwrap();
        if std::env::var_os(PARTIAL).is_some() {
            fs::write(reservation.path(), b"partial WAV").unwrap();
        }
        fs::write(dir.join("ready"), reservation.filename()).unwrap();
        loop {
            std::thread::park();
        }
    }

    for partial in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("user-data"), b"preserve me").unwrap();
        let mut child = ChildGuard(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "killed_reservation_is_skipped_by_concurrent_and_retry_writers",
                ])
                .env(CHILD_DIR, dir.path())
                .env_remove(PARTIAL)
                .envs(partial.then_some((PARTIAL, "1")))
                .spawn()
                .unwrap(),
        );
        let ready = dir.path().join("ready");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !ready.exists() {
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "reservation child exited early"
            );
            assert!(
                Instant::now() < deadline,
                "reservation child did not become ready"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        let first = fs::read_to_string(&ready).unwrap();
        let mut concurrent = reserve_convolution_artifact(
            dir.path(),
            "left",
            ConvolutionArtifactKind::Fir,
            48_000.0,
        )
        .unwrap();
        assert_ne!(concurrent.filename(), first);
        concurrent.persist_bytes(b"concurrent artifact").unwrap();
        child.0.kill().unwrap();
        let status = child.0.wait().unwrap();
        assert!(!status.success());
        assert_eq!(
            fs::read(dir.path().join(&first)).unwrap(),
            if partial {
                b"partial WAV".as_slice()
            } else {
                b"".as_slice()
            },
        );

        let mut retry = reserve_convolution_artifact(
            dir.path(),
            "left",
            ConvolutionArtifactKind::Fir,
            48_000.0,
        )
        .unwrap();
        assert_ne!(retry.filename(), first);
        assert_ne!(retry.filename(), concurrent.filename());
        retry.persist_bytes(b"retried artifact").unwrap();
        assert_eq!(fs::read(retry.path()).unwrap(), b"retried artifact");
        assert_eq!(fs::read(concurrent.path()).unwrap(), b"concurrent artifact");
        assert_eq!(
            fs::read(dir.path().join("user-data")).unwrap(),
            b"preserve me"
        );
    }
}
