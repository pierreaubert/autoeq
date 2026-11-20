//! Binary execution seam for integration tests.
//!
//! Integration tests need to spawn compiled binaries (`autoeq`, `roomeq`, ...).
//! [`BinaryRunner`] abstracts that operation so tests can later be run against
//! an in-process implementation or a deterministic fake without rewriting every
//! test case.

#![allow(dead_code)]

use std::path::PathBuf;
use std::process::{Command, Output};

/// Abstraction over running a named binary with CLI arguments.
pub trait BinaryRunner {
    /// Run `binary_name` with `args` and return the captured output.
    fn run(&self, binary_name: &str, args: &[&str]) -> std::io::Result<Output>;
}

/// Default runner that spawns real processes from the cargo target directory.
///
/// The binary directory is derived from the running test executable. Both CLI
/// owners use the same profile directory under Cargo and nextest.
#[derive(Debug, Clone)]
pub struct ProcessBinaryRunner {
    bin_dir: PathBuf,
}

impl ProcessBinaryRunner {
    /// Create a runner pointing at the cargo target binary directory.
    pub fn new() -> Self {
        let executable = std::env::current_exe().expect("test executable path");
        let directory = executable.parent().expect("test executable directory");
        let profile = if directory.file_name().is_some_and(|name| name == "deps") {
            directory.parent().expect("Cargo profile directory")
        } else {
            directory
        };
        Self {
            bin_dir: profile.to_path_buf(),
        }
    }

    /// Convenience: run the `autoeq` binary.
    pub fn run_autoeq(&self, args: &[&str]) -> Output {
        self.run("autoeq", args)
            .expect("failed to execute autoeq binary")
    }

    /// Convenience: run the `roomeq` binary.
    pub fn run_roomeq(&self, args: &[&str]) -> Output {
        self.run("roomeq", args)
            .expect("failed to execute roomeq binary")
    }
}

impl Default for ProcessBinaryRunner {
    fn default() -> Self {
        Self::new()
    }
}

/// Resolve a CLI binary built alongside the running test executable.
///
/// Cargo records the exact binary path at compile time in
/// `CARGO_BIN_EXE_<name>`; that stays correct across target layouts
/// (plain `target/<profile>/deps` and per-target `build/<crate>/<hash>/out`
/// artifact dirs alike), so it wins when the recorded file still exists.
/// The fallback walks up from the test executable to the first ancestor
/// directory containing the binary, covering runners that relocate test
/// executables after compilation.
fn resolve_binary_path(binary_name: &str) -> Option<PathBuf> {
    let compiled = match binary_name {
        "autoeq" => option_env!("CARGO_BIN_EXE_autoeq"),
        "roomeq" => option_env!("CARGO_BIN_EXE_roomeq"),
        _ => None,
    };
    if let Some(path) = compiled.map(PathBuf::from)
        && path.is_file()
    {
        return Some(path);
    }
    let file = format!("{binary_name}{}", std::env::consts::EXE_SUFFIX);
    let executable = std::env::current_exe().ok()?;
    executable
        .ancestors()
        .skip(1)
        .take(10)
        .map(|ancestor| ancestor.join(&file))
        .find(|candidate| candidate.is_file())
}

#[test]
fn resolves_owning_cli_binary_in_this_build_layout() {
    let binary_name = if option_env!("CARGO_BIN_EXE_autoeq").is_some() {
        "autoeq"
    } else {
        "roomeq"
    };
    let path = resolve_binary_path(binary_name)
        .unwrap_or_else(|| panic!("{binary_name} binary must resolve next to the test executable"));
    assert!(
        path.is_file(),
        "resolved binary must exist: {}",
        path.display()
    );
}

impl BinaryRunner for ProcessBinaryRunner {
    fn run(&self, binary_name: &str, args: &[&str]) -> std::io::Result<Output> {
        let path = resolve_binary_path(binary_name).unwrap_or_else(|| {
            self.bin_dir
                .join(format!("{binary_name}{}", std::env::consts::EXE_SUFFIX))
        });
        Command::new(path).args(args).output()
    }
}

/// Deterministic fake runner for tests that do not need real binary execution.
///
/// Configure it with a map from `(binary_name, args)` to a pre-canned output.
/// Any unconfigured invocation returns an error output so tests fail visibly.
#[derive(Debug, Default, Clone)]
pub struct MockBinaryRunner {
    /// Key: binary name. Value: list of (argument list, desired output).
    pub responses: std::collections::HashMap<String, Vec<(Vec<String>, std::process::Output)>>,
}

impl MockBinaryRunner {
    /// Register a response for a given binary and argument list.
    pub fn when(
        mut self,
        binary_name: impl Into<String>,
        args: &[&str],
        output: std::process::Output,
    ) -> Self {
        self.responses
            .entry(binary_name.into())
            .or_default()
            .push((args.iter().map(|s| (*s).to_string()).collect(), output));
        self
    }
}

impl BinaryRunner for MockBinaryRunner {
    fn run(&self, binary_name: &str, args: &[&str]) -> std::io::Result<Output> {
        match self.responses.get(binary_name) {
            Some(list) => {
                let needle: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
                for (stored_args, output) in list {
                    if stored_args == &needle {
                        return Ok(output.clone());
                    }
                }
                Ok(std::process::Output {
                    status: std::process::ExitStatus::default(),
                    stdout: vec![],
                    stderr: format!(
                        "MockBinaryRunner: no response registered for {} {:?}",
                        binary_name, args
                    )
                    .into_bytes(),
                })
            }
            None => Ok(std::process::Output {
                status: std::process::ExitStatus::default(),
                stdout: vec![],
                stderr: format!(
                    "MockBinaryRunner: no responses registered for {}",
                    binary_name
                )
                .into_bytes(),
            }),
        }
    }
}

/// Convenience: run the `autoeq` binary using the default process runner.
pub fn run_autoeq(args: &[&str]) -> Output {
    ProcessBinaryRunner::new().run_autoeq(args)
}

/// Convenience: run the `roomeq` binary using the default process runner.
pub fn run_roomeq(args: &[&str]) -> Output {
    ProcessBinaryRunner::new().run_roomeq(args)
}
