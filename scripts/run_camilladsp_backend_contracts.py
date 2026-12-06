#!/usr/bin/env python3
"""Required (never silently skipped) CamillaDSP PCM export contracts."""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess


REQUIRED_PCM_TESTS = {
    "tool_contract_camilladsp_hybrid_package",
    "tests::conformance::mixed_playback::measured_subs::tool_contract_camilladsp_measured_sub_placement",
    "room_optimization::gd::tests::helpers::tool_contract_camilladsp_fractional_gd_matches_exported_response",
    "tests::conformance::helpers::tool_contract_camilladsp_pcm_preserves_polarity_and_delay",
    "tests::conformance::helpers::tool_contract_camilladsp_pcm_processes_convolution_sidecar",
    "tests::conformance::mixed_playback::tool_contract_camilladsp_mixed_fir_iir_gain",
    "tests::conformance::mixed_playback::tool_contract_camilladsp_fixed_shelves_match_native_pcm",
    "tests::conformance::routed_variations::tool_contract_camilladsp_fixed_seed_routed_variations",
    "tests::conformance::routed_variations::tool_contract_camilladsp_filtered_delayed_shared_sub_branches",
    "tests::conformance::routed_variations::protected_sub::tool_contract_camilladsp_physical_sub_trim_and_output_protection",
    "tests::conformance::helpers::tool_contract_camilladsp_pcm_matches_linkwitz_riley_crossover_gain",
    "tests::conformance::helpers::tool_contract_camilladsp_pcm_matches_peaking_filter_gain",
    "tests::conformance::helpers::tool_contract_camilladsp_pcm_preserves_routed_channel_matrix",
    "tests::conformance::helpers::tool_contract_camilladsp_pcm_realizes_hierarchical_sub_controls",
    "tests::tool_contract_camilladsp_multisub_coherent_peak_at_all_rates",
    "sidecar_contract::tool_contract_camilladsp_relocated_colliding_sidecars",
}
CONFIG_TEST = "tests::make::tool_contract_camilladsp_routed_export_can_be_validated_locally"
REQUIRED_TESTS = REQUIRED_PCM_TESTS | {CONFIG_TEST}
CONFIG_READBACK = "CamillaDSP accepted the exported routed configuration via --check"


def run_contracts(command, *, cwd, env, timeout=180):
    """Bound execution and stop the launched process group on timeout/cancel."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               start_new_session=(os.name == "posix"))
    try:
        output, _ = process.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           capture_output=True, timeout=10, check=False)
        else:
            process.kill()
        output, _ = process.communicate(timeout=10)
        if isinstance(error, subprocess.TimeoutExpired):
            raise subprocess.TimeoutExpired(command, timeout, output=output) from error
        raise
    return subprocess.CompletedProcess(command, process.returncode, output)


def main():
    root = Path(__file__).resolve().parents[1]
    artifact = root / "target/qa/camilladsp-backend-contracts.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    record = {"status": "running", "scope": "routed configuration, PCM playback and sampled steady-state physical-sub peaks"}
    artifact.write_text(json.dumps(record, indent=2))
    try:
        requested = os.environ.get("ROOMEQ_CAMILLADSP_BIN", "camilladsp")
        binary = shutil.which(requested)
        if not binary:
            raise RuntimeError("CamillaDSP is required; install it or set ROOMEQ_CAMILLADSP_BIN")
        version = subprocess.run([binary, "--version"], capture_output=True, text=True,
                                 check=True, timeout=10)
        record.update(binary=binary, version=version.stdout.strip())
        environment = dict(os.environ, ROOMEQ_CAMILLADSP_BIN=binary)
        command = ["cargo", "test", "--profile", "qa", "-p", "roomeq-export", "-p", "roomeq-workflow", "--lib", "--test", "harness_fixtures", "--test", "realized_transfer_conformance", "tool_contract_camilladsp",
                   "--no-default-features", "--", "--include-ignored", "--show-output"]
        log = artifact.with_suffix(".log")
        record.update(command=command, log=str(log))
        # A cold Rust build is not backend execution. Keep the three-minute
        # runtime bound, with a separate bounded build matching the same profile.
        build_command = command[:command.index("--")] + ["--no-run"]
        build_log = artifact.with_suffix(".build.log")
        record.update(stage="build", build_command=build_command, build_log=str(build_log))
        built = run_contracts(build_command, cwd=root, env=environment, timeout=1800)
        build_log.write_text(built.stdout)
        if built.returncode:
            raise RuntimeError("backend contract build failed")
        record["stage"] = "execution"
        completed = run_contracts(command, cwd=root, env=environment)
        log.write_text(completed.stdout)
        record.update(command=command, returncode=completed.returncode, log=str(log))
        print(completed.stdout, end="")
        summaries = re.findall(
            r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored",
            completed.stdout,
        )
        passed = sum(int(summary[1]) for summary in summaries)
        if (completed.returncode or len(summaries) != 4
                or any(status != "ok" or int(failed) or int(ignored)
                       for status, _, failed, ignored in summaries)
                or passed < len(REQUIRED_TESTS)):
            raise RuntimeError("backend contracts failed or all four contract suites did not execute")
        if "skipping optional PCM backend" in completed.stdout or "skipping optional export validator" in completed.stdout:
            raise RuntimeError("required backend contract was skipped")
        executed = set(re.findall(r"test (\S+) \.\.\. ok", completed.stdout))
        missing = sorted(REQUIRED_TESTS - executed)
        record.update(required_tests=sorted(REQUIRED_TESTS), missing_tests=missing)
        if missing:
            raise RuntimeError(f"required backend tests did not pass: {missing}")
        if CONFIG_READBACK not in completed.stdout.splitlines():
            raise RuntimeError("missing CamillaDSP routed configuration readback")
        record.update(status="passed", tests_passed=passed,
                      required_pcm_contracts_passed=len(REQUIRED_PCM_TESTS),
                      routed_configuration_checked=True)
    except (Exception, KeyboardInterrupt) as error:
        if isinstance(error, subprocess.TimeoutExpired):
            output = error.output or ""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            failed_log = (Path(record["build_log"]) if record.get("stage") == "build"
                          else artifact.with_suffix(".log"))
            failed_log.write_text(output)
        record.update(status="failed", error=str(error) or type(error).__name__)
        raise
    finally:
        artifact.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
