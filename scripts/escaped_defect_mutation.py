"""Run a registered fault and its exact regression in an isolated Cargo build."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile

try:
    from .escaped_defect_ownership import ROOT, execute_regression, rebased_scope, replacement_source
except ImportError:
    from escaped_defect_ownership import ROOT, execute_regression, rebased_scope, replacement_source


def require_single_mutant(discovery):
    if not isinstance(discovery, list) or len(discovery) != 1:
        raise ValueError("mutation discovery must select exactly one preregistered mutant")


def require_caught(report):
    if any(report.get(key) != value for key, value in {
        "total_mutants": 1, "caught": 1, "missed": 0, "timeout": 0, "unviable": 0,
    }.items()):
        raise ValueError("expected exactly one caught mutant; survivor, timeout, unviable or empty runs fail")
    baselines = [o for o in report.get("outcomes", []) if o.get("scenario") == "Baseline"]
    if len(baselines) != 1 or baselines[0].get("summary") != "Success":
        raise ValueError("mutation evidence requires a successful unmutated baseline")
    mutants = [o for o in report.get("outcomes", []) if isinstance(o.get("scenario"), dict)
               and "Mutant" in o["scenario"]]
    if len(mutants) != 1 or mutants[0].get("summary") != "CaughtMutant":
        raise ValueError("missing caught mutant execution outcome")
    phases = {p["phase"]: p["process_status"] for p in mutants[0].get("phase_results", [])}
    if phases.get("Build") != "Success" or phases.get("Test") != {"Failure": 101}:
        raise ValueError("mutant must build successfully and fail its Rust regression test")


def require_regression_log(log, name, expected):
    """Bind a successful baseline/caught status to the selected test's execution."""
    executions = re.findall(r"^test (\S+) \.\.\. (ok|FAILED|ignored)$", log, re.MULTILINE)
    if executions != [(name, expected)]:
        raise ValueError(f"expected only registered regression {name!r} with status {expected}; got {executions!r}")
    summaries = re.findall(r"test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored;", log)
    totals = tuple(sum(int(summary[i]) for summary in summaries) for i in range(3))
    wanted = (1, 0, 0) if expected == "ok" else (0, 1, 0)
    if totals != wanted:
        raise ValueError(f"regression log has unexpected execution totals: {totals}")


def verify_execution_logs(report, directory, name):
    hashes = {}
    for outcome in report["outcomes"]:
        path = (directory / outcome["log_path"]).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError("mutation log path escapes its artifact directory")
        expected = "ok" if outcome["scenario"] == "Baseline" else "FAILED"
        require_regression_log(path.read_text(), name, expected)
        hashes[outcome["log_path"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def prepare_scope_diff(scope, source, output, source_name):
    """Rebase a registered single-line scope by its unique exact source text."""
    resolved = output / "scope.diff"
    resolved.write_text(rebased_scope(scope, source, source_name))
    return resolved


def mutation_outcomes(output, result):
    (output / "runner.stderr").write_text(result.stderr)
    path = output / "mutants.out" / "outcomes.json"
    if not path.is_file():
        raise ValueError(f"cargo-mutants exited {result.returncode} without producing outcomes\n"
                         f"{result.stderr.strip() or 'No diagnostic on standard error.'}")
    return json.loads(path.read_text())


def run(manifest_path, *, workspace_factory=None):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["mutation"].get("kind") == "source_replacement":
        return run_source_replacement(manifest, workspace=workspace_factory() if workspace_factory else None)
    regression = execute_regression(manifest["regression_test"])
    parent = ROOT / "target/qa/escaped-defects"
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=manifest["id"] + "-", dir=parent))
    # cargo-mutants creates its own source copy. Keep its scratch files and
    # both of Cargo's output directories within this invocation.
    environment = dict(os.environ, TMPDIR=str(output),
                       CARGO_TARGET_DIR=str(output / "cargo-target"),
                       CARGO_BUILD_BUILD_DIR=str(output / "cargo-build"))
    mutation = manifest["mutation"]
    source = (ROOT / mutation["file"]).resolve()
    test_source = (ROOT / manifest["test_source"]).resolve()
    if not source.is_relative_to(ROOT) or not test_source.is_relative_to(ROOT):
        raise ValueError("mutation source paths must stay in the repository")
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (source, test_source)}
    command = [
        "cargo", "mutants", "--no-config", "--test-tool", "cargo",
        "--package", mutation["package"], "--test-package", manifest["regression_test"]["package"],
        "--file", mutation["file"], "--re", mutation["selector"],
        "--baseline", "run", "--timeout", "120", "--build-timeout", "600",
        "--cargo-arg=--lib", "--cargo-arg=--package=" + manifest["regression_test"]["package"],
        "-o", str(output),
    ]
    # cargo-mutants 25.x forwards arguments following `--` to `cargo test`.
    # Keep discovery flags before this separator, or `--list --json` would be
    # forwarded to the test binary instead of selecting exactly one mutant.
    test_args = ["--", manifest["regression_test"]["name"], "--", "--exact"]
    if "scope_diff" in mutation:
        scope = (ROOT / mutation["scope_diff"]).resolve()
        if not scope.is_relative_to(ROOT):
            raise ValueError("mutation scope must stay in the repository")
        hashes[str(scope.relative_to(ROOT))] = hashlib.sha256(scope.read_bytes()).hexdigest()
        resolved_scope = prepare_scope_diff(scope, source, output, mutation["file"])
        hashes[str(resolved_scope.relative_to(ROOT))] = hashlib.sha256(resolved_scope.read_bytes()).hexdigest()
        command.extend(["--in-diff", str(resolved_scope)])
    discovery = subprocess.run(command + ["--list", "--json"] + test_args, cwd=ROOT,
                               text=True, capture_output=True, check=False, env=environment)
    (output / "discovery.json").write_text(discovery.stdout)
    (output / "discovery.log").write_text(discovery.stderr)
    if discovery.returncode:
        raise ValueError("mutation discovery failed\n" + discovery.stderr)
    require_single_mutant(json.loads(discovery.stdout))
    result = subprocess.run(command + test_args, cwd=ROOT, check=False, env=environment,
                            stderr=subprocess.PIPE, text=True)
    report = mutation_outcomes(output, result)
    require_caught(report)
    log_hashes = verify_execution_logs(report, output / "mutants.out", manifest["regression_test"]["name"])
    if result.returncode:
        raise ValueError(f"mutation runner exited {result.returncode}")
    evidence = {"defect": manifest["id"], "regression": regression,
                "source_sha256": hashes, "execution_log_sha256": log_hashes, "mutation_command": command + test_args,
                "outcomes": report}
    artifact = output / "evidence.json"
    artifact.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"caught registered mutant; evidence: {artifact}")
    return artifact


@contextmanager
def source_replacement_workspace():
    """Lease one private source tree and Cargo build to a serial run."""
    parent = ROOT / "target/qa/escaped-defects"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source-run-", dir=parent) as directory:
        workspace = Path(directory) / "autoeq"
        workspace.mkdir()
        for member in ("Cargo.toml", "Cargo.lock"):
            shutil.copy2(ROOT / member, workspace / member)
        for member in ("crates", ".cargo"):
            shutil.copytree(ROOT / member, workspace / member)
        for member in ("tests", "data_tests", "scripts", "docs"):
            (workspace / member).symlink_to(ROOT / member, target_is_directory=True)
        yield workspace


def run_source_replacement(manifest, *, camilladsp=False, workspace=None):
    """Prove the same exact test passes before and fails after the registered edit."""
    mutation = manifest["mutation"]
    test = manifest["regression_test"]
    name = test["name"]
    expected = mutation["expected_failure"]
    test_path = manifest["test_source"]
    if camilladsp:
        contract = manifest["camilladsp_contract"]
        name, expected = contract["test"], contract["expected_failure"]
        test_path = contract.get("test_source", test_path)
        backend = shutil.which(os.environ.get("ROOMEQ_CAMILLADSP_BIN", "camilladsp"))
        if not backend:
            raise ValueError("CamillaDSP is required for the registered PCM mutation")
        version = subprocess.check_output([backend, "--version"], text=True, timeout=10).strip()
    parent = ROOT / "target/qa/escaped-defects"
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=manifest["id"] + "-", dir=parent))
    source = (ROOT / mutation["file"]).resolve()
    test_source = (ROOT / test_path).resolve()
    if not source.is_relative_to(ROOT.resolve()) or not test_source.is_relative_to(ROOT.resolve()):
        raise ValueError("mutation source paths must stay in the repository")
    lease = source_replacement_workspace() if workspace is None else nullcontext(workspace)
    with lease as workspace:
        mutant = (workspace / mutation["file"]).resolve()
        if not mutant.is_relative_to(workspace.resolve()):
            raise ValueError("source replacement must edit a private copy of the file")
        original = mutant.read_bytes()
        changed = replacement_source(original.decode(), mutation).encode()
        test_hash = hashlib.sha256((workspace / test_path).read_bytes()).hexdigest()
        env = dict(os.environ, CARGO_TARGET_DIR=str(workspace.parent / "cargo-target"),
                   CARGO_BUILD_BUILD_DIR=str(workspace.parent / "cargo-build"), CARGO_NET_OFFLINE="true")
        metadata = subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=workspace, env=env, text=True)
        if not any(package["name"] == test["package"] and any(
                target["name"] == test["target"] and "lib" in target["kind"] for target in package["targets"])
                for package in json.loads(metadata)["packages"]):
            raise ValueError(f"unresolved library target for registered test: {test!r}")
        command = ["cargo", "test", "-p", test["package"], "--lib",
                   name, "--", "--exact", "--nocapture"]
        if camilladsp:
            command.append("--ignored")
            env["ROOMEQ_CAMILLADSP_BIN"] = backend
        baseline = subprocess.run(command, cwd=workspace, env=env, text=True,
                                  capture_output=True, check=False, timeout=1800)
        baseline_log = baseline.stdout + baseline.stderr
        (output / "baseline.log").write_text(baseline_log)
        if baseline.returncode:
            raise ValueError(f"unmodified test failed; see {output / 'baseline.log'}")
        require_regression_log(baseline_log, name, "ok")
        regression = {"test": name if camilladsp else test, "command": command, "executed": 1, "passed": 1,
                      "log_sha256": hashlib.sha256(baseline_log.encode()).hexdigest()}
        if camilladsp:
            regression.update(binary=backend, version=version)
        try:
            mutant.write_bytes(changed)
            mutant_hash = hashlib.sha256(mutant.read_bytes()).hexdigest()
            result = subprocess.run(command, cwd=workspace, env=env, text=True,
                                    capture_output=True, check=False, timeout=1800)
        finally:
            mutant.write_bytes(original)
        log = result.stdout + result.stderr
        (output / "mutant.log").write_text(log)
        require_regression_log(log, name, "FAILED")
        if result.returncode != 101 or expected not in log:
            raise ValueError("source mutant did not fail for its registered observable reason")
        evidence = {"defect": manifest["id"], "regression": regression,
                    "source_sha256": hashlib.sha256(original).hexdigest(),
                    "test_source_sha256": test_hash, "mutant_sha256": mutant_hash,
                    "mutation": mutation, "command": command, "returncode": result.returncode,
                    "expected_failure": expected,
                    "log_sha256": hashlib.sha256(log.encode()).hexdigest()}
        artifact = output / "evidence.json"
        artifact.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"caught registered source mutant; evidence: {artifact}")
    return artifact
