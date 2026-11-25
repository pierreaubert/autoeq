#!/usr/bin/env python3
"""Exercise required-backend launcher failures without executing DSP or Cargo."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "backend_contracts", Path(__file__).with_name("run_camilladsp_backend_contracts.py")
)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class RequiredBackendTests(unittest.TestCase):
    @unittest.skipUnless(launcher.os.name == "posix", "POSIX process-group contract")
    def test_timeout_reaps_descendants_and_preserves_partial_output(self):
        command = [sys.executable, "-c",
                   "import subprocess,sys,time; "
                   "subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
                   "print('backend-started',flush=True); time.sleep(30)"]
        with self.assertRaises(subprocess.TimeoutExpired) as caught:
            launcher.run_contracts(command, cwd=Path.cwd(), env=dict(launcher.os.environ), timeout=0.5)
        self.assertIn("backend-started", caught.exception.output)

    def run_launcher(self, output="", returncode=0, missing=False, error=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = [subprocess.CompletedProcess([], 0, "CamillaDSP test\n")]
            with patch.object(launcher, "__file__", str(root / "scripts/launcher.py")), \
                 patch.object(launcher.shutil, "which", return_value=None if missing else "/backend"), \
                 patch.object(launcher.subprocess, "run", side_effect=results), \
                 patch.object(launcher, "run_contracts", side_effect=[
                     subprocess.CompletedProcess([], 0, "build completed\n"),
                     error if error else subprocess.CompletedProcess([], returncode, output),
                 ]) as contracts, \
                 contextlib.redirect_stdout(io.StringIO()):
                if missing or error or returncode or output != self.success:
                    with self.assertRaises(Exception):
                        launcher.main()
                else:
                    launcher.main()
                    self.assertEqual(contracts.call_count, 2)
                    build, execution = contracts.call_args_list
                    self.assertIn("--no-run", build.args[0])
                    self.assertEqual(build.kwargs["timeout"], 1800)
                    self.assertNotIn("--no-run", execution.args[0])
                    self.assertNotIn("timeout", execution.kwargs)
            record = json.loads((root / "target/qa/camilladsp-backend-contracts.json").read_text())
            if isinstance(error, subprocess.TimeoutExpired):
                self.assertEqual((root / "target/qa/camilladsp-backend-contracts.log").read_text(),
                                 error.output or "")
            self.assertEqual(record["status"], "passed" if output == self.success and not (missing or error or returncode) else "failed")
            return record

    success = "".join(f"test {name} ... ok\n" for name in sorted(launcher.REQUIRED_TESTS))
    success += "".join(
        f"test result: ok. {count} passed; 0 failed; 0 ignored; 1 filtered out\n"
        for count in (len(launcher.REQUIRED_TESTS) - 3, 1, 1, 1)
    )
    success += "CamillaDSP accepted the exported routed configuration via --check\n"

    def test_success(self):
        record = self.run_launcher(self.success)
        self.assertEqual(record["tests_passed"], len(launcher.REQUIRED_TESTS))
        self.assertEqual(record["required_pcm_contracts_passed"], len(launcher.REQUIRED_TESTS) - 1)
        self.assertTrue(record["routed_configuration_checked"])
        self.assertIn("roomeq-workflow", record["command"])
        self.assertIn("--include-ignored", record["command"])
        self.assertNotIn("--nocapture", record["command"])
        self.assertIn("--show-output", record["command"])

    def test_passing_rust_test_cannot_hide_a_skipped_configuration_check(self):
        self.run_launcher(self.success.replace(
            "CamillaDSP accepted the exported routed configuration via --check",
            "skipping optional export validator; set ROOMEQ_CAMILLADSP_VALIDATE_CMD to enable it",
        ))

    def test_passing_rust_test_needs_a_configuration_readback(self):
        self.run_launcher(self.success.replace("CamillaDSP accepted the exported routed configuration via --check\n", ""))

    def test_missing_workflow_owner(self):
        owner = "room_optimization::gd::tests::tool_contract_camilladsp_fractional_gd_matches_exported_response"
        self.run_launcher(self.success.replace(f"test {owner} ... ok\n", "test unrelated ... ok\n"))

    def test_missing_second_summary(self):
        self.run_launcher(self.success.rsplit("test result:", 1)[0])

    def test_second_suite_failed(self):
        self.run_launcher(self.success.replace("ok. 1 passed; 0 failed", "FAILED. 0 passed; 1 failed"))

    def test_second_suite_ignored(self):
        self.run_launcher(self.success.replace("1 passed; 0 failed; 0 ignored", "0 passed; 0 failed; 1 ignored"))

    def test_missing_backend(self):
        self.run_launcher(missing=True)

    def test_zero_tests(self):
        self.run_launcher("test result: ok. 0 passed; 0 failed; 0 ignored\n")

    def test_too_few_tests(self):
        self.run_launcher("test result: ok. 5 passed; 0 failed; 0 ignored\n")

    def test_ignored_tests(self):
        self.run_launcher("test result: ok. 7 passed; 0 failed; 1 ignored\n")

    def test_silent_skip(self):
        self.run_launcher(self.success + "skipping optional PCM backend\n")

    def test_nonzero_exit(self):
        self.run_launcher(self.success, returncode=1)

    def test_missing_summary(self):
        self.run_launcher("compilation succeeded\n")

    def test_count_without_required_owners(self):
        self.run_launcher("test result: ok. 7 passed; 0 failed; 0 ignored\n")

    def test_missing_physical_sub_contract(self):
        physical = "tool_contract_camilladsp_multisub_coherent_peak_at_all_rates"
        self.run_launcher(self.success.replace(f"test {physical} ... ok\n", "test unrelated ... ok\n"))

    def test_missing_mixed_filter_contract(self):
        mixed = "tests::conformance::mixed_playback::tool_contract_camilladsp_mixed_fir_iir_gain"
        self.run_launcher(self.success.replace(f"test {mixed} ... ok\n", "test unrelated ... ok\n"))

    def test_missing_fixed_shelf_contract(self):
        shelf = "tests::conformance::mixed_playback::tool_contract_camilladsp_fixed_shelves_match_native_pcm"
        self.run_launcher(self.success.replace(f"test {shelf} ... ok\n", "test unrelated ... ok\n"))

    def test_missing_relocated_sidecar_contract(self):
        sidecar = "sidecar_contract::tool_contract_camilladsp_relocated_colliding_sidecars"
        self.run_launcher(self.success.replace(f"test {sidecar} ... ok\n", "test unrelated ... ok\n"))

    def test_missing_routed_variations_contract(self):
        variations = "tests::conformance::routed_variations::tool_contract_camilladsp_fixed_seed_routed_variations"
        self.run_launcher(self.success.replace(f"test {variations} ... ok\n", "test unrelated ... ok\n"))

    def test_missing_shared_sub_branches_contract(self):
        branches = "tests::conformance::routed_variations::tool_contract_camilladsp_filtered_delayed_shared_sub_branches"
        self.run_launcher(self.success.replace(f"test {branches} ... ok\n", "test unrelated ... ok\n"))

    def test_timeout(self):
        self.run_launcher(error=subprocess.TimeoutExpired("cargo", 180, output="partial backend output\n"))

    def test_build_failure_does_not_execute_or_leave_success(self):
        for failure in [subprocess.CompletedProcess([], 101, "compile failed\n"),
                        subprocess.TimeoutExpired("cargo", 1800, output="partial build\n")]:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                artifact = root / "target/qa/camilladsp-backend-contracts.json"
                artifact.parent.mkdir(parents=True)
                artifact.write_text('{"status":"passed"}')
                with patch.object(launcher, "__file__", str(root / "scripts/launcher.py")), \
                     patch.object(launcher.shutil, "which", return_value="/backend"), \
                     patch.object(launcher.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "version")), \
                     patch.object(launcher, "run_contracts", side_effect=[failure]) as run:
                    with self.assertRaises(Exception):
                        launcher.main()
                self.assertEqual(run.call_count, 1)
                record = json.loads(artifact.read_text())
                self.assertEqual((record["status"], record["stage"]), ("failed", "build"))
                expected = (failure.output if isinstance(failure, subprocess.TimeoutExpired)
                            else failure.stdout)
                self.assertEqual(Path(record["build_log"]).read_text(), expected)


if __name__ == "__main__":
    unittest.main()
