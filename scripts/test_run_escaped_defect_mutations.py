from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch

# The shared mutation runner is also usable from its historical script entrypoint.
import sys
from scripts import escaped_defect_ownership
from scripts import escaped_defect_mutation as mutation
with patch.dict(sys.modules, {"escaped_defect_ownership": escaped_defect_ownership}):
    from scripts import run_escaped_defect_mutations as suite


class MutationSuiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry = self.root / "registry.json"
        self.registry.write_text(json.dumps({"defects": [
            {"id": "first", "mutant_fixture": "first"},
            {"id": "second", "mutant_fixture": "second"},
        ]}))
        self.evidence = self.root / "report.json"
        self.artifacts = [self.root / "first.json", self.root / "second.json"]
        for artifact in self.artifacts:
            artifact.write_text('{"test_fixture":true}')

    def test_all_registered_mutants_are_run_and_indexed(self):
        with patch.object(suite, "ROOT", self.root), patch.object(suite, "check", return_value=2), \
             patch.object(suite, "run_mutant", side_effect=self.artifacts) as run:
            report = suite.execute(self.registry, self.evidence)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(report["status"], "passed")
        self.assertEqual([x["defect_id"] for x in report["mutants"]], ["first", "second"])
        self.assertTrue(all(len(x["evidence_sha256"]) == 64 for x in report["mutants"]))

    def test_failure_retains_partial_run_and_replaces_cached_success(self):
        self.evidence.write_text('{"status":"passed"}')
        with patch.object(suite, "ROOT", self.root), patch.object(suite, "check", return_value=2), \
             patch.object(suite, "run_mutant", side_effect=[self.artifacts[0], ValueError("survivor")]):
            with self.assertRaisesRegex(ValueError, "survivor"):
                suite.execute(self.registry, self.evidence)
        report = json.loads(self.evidence.read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["active_defect"], "second")
        self.assertEqual(len(report["mutants"]), 1)

    def test_invalid_ownership_runs_no_mutants(self):
        with patch.object(suite, "check", side_effect=ValueError("ownership")), \
             patch.object(suite, "run_mutant") as run:
            with self.assertRaisesRegex(ValueError, "ownership"):
                suite.execute(self.registry, self.evidence)
        run.assert_not_called()
        self.assertEqual(json.loads(self.evidence.read_text())["status"], "failed")

    def test_incomplete_execution_count_cannot_pass(self):
        with patch.object(suite, "ROOT", self.root), patch.object(suite, "check", return_value=3), \
             patch.object(suite, "run_mutant", side_effect=self.artifacts):
            with self.assertRaisesRegex(ValueError, "execution count"):
                suite.execute(self.registry, self.evidence)
        self.assertEqual(json.loads(self.evidence.read_text())["status"], "failed")

    def test_missing_per_mutant_evidence_cannot_pass(self):
        with patch.object(suite, "ROOT", self.root), patch.object(suite, "check", return_value=2), \
             patch.object(suite, "run_mutant", return_value=self.root / "missing.json"):
            with self.assertRaises(OSError):
                suite.execute(self.registry, self.evidence)
        report = json.loads(self.evidence.read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["mutants"], [])


class SourceReplacementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(patch.object(mutation, "ROOT", self.root))
        for name in (".cargo", "tests", "data_tests", "scripts", "docs", "crates/fixture/src"):
            (self.root / name).mkdir(parents=True)
        (self.root / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/fixture"]\nresolver = "2"\n')
        (self.root / "crates/fixture/Cargo.toml").write_text(
            '[package]\nname = "fixture"\nversion = "0.1.0"\nedition = "2021"\n')
        (self.root / "Cargo.lock").write_text('version = 3\n\n[[package]]\nname = "fixture"\nversion = "0.1.0"\n')
        self.source = Path("crates/fixture/src/lib.rs")
        self.original = b"""const FIRST: bool = true;
const SECOND: bool = true;
#[test] fn first() { assert!(FIRST, "first failed"); assert!(SECOND, "inherited second"); }
#[test] fn second() { assert!(FIRST, "inherited first"); assert!(SECOND, "second failed"); }
"""
        (self.root / self.source).write_bytes(self.original)

    def manifest(self, name):
        return {"id": name, "test_source": str(self.source),
                "regression_test": {"name": name, "package": "fixture", "target": "fixture"},
                "mutation": {"file": str(self.source), "kind": "source_replacement",
                             "find": f"{name.upper()}: bool = true", "replace": f"{name.upper()}: bool = false",
                             "expected_failure": f"{name} failed"}}

    def test_simultaneous_jobs_use_their_own_binaries_even_for_the_same_defect(self):
        original_run = subprocess.run
        for names in (("first", "second"), ("first", "first")):
            with self.subTest(names=names):
                together = Barrier(2, timeout=30)
                builds = {}
                def synchronize_tests(command, **kwargs):
                    if command[:2] == ["cargo", "test"]:
                        env = kwargs["env"]
                        builds[kwargs["cwd"]] = (env["CARGO_TARGET_DIR"], env["CARGO_BUILD_BUILD_DIR"])
                        together.wait()
                    return original_run(command, **kwargs)

                inherited = str(self.root / "shared")
                with patch.dict(os.environ, CARGO_TARGET_DIR=inherited, CARGO_BUILD_BUILD_DIR=inherited), \
                     patch.object(mutation.subprocess, "run", side_effect=synchronize_tests), \
                     ThreadPoolExecutor(max_workers=2) as pool:
                    artifacts = list(pool.map(mutation.run_source_replacement, map(self.manifest, names)))
                self.assertEqual(len(set(artifacts)), 2)
                self.assertEqual(len(builds), 2)
                self.assertEqual(len({target for target, _ in builds.values()}), 2)
                self.assertEqual(len({build for _, build in builds.values()}), 2)
                self.assertFalse(Path(inherited).exists())
                for artifact in artifacts:
                    receipt = json.loads(artifact.read_bytes())
                    for filename, digest in (("baseline.log", receipt["regression"]["log_sha256"]),
                                             ("mutant.log", receipt["log_sha256"])):
                        self.assertEqual(hashlib.sha256((artifact.parent / filename).read_bytes()).hexdigest(), digest)
                self.assertTrue(all(not checkout.exists() for checkout in builds))

    def test_reused_checkout_restores_source_after_success_and_timeout(self):
        original_run = subprocess.run
        with mutation.source_replacement_workspace() as workspace:
            source = workspace / self.source
            def stop_mutant(command, **kwargs):
                if command[:2] == ["cargo", "test"] and source.read_bytes() != self.original:
                    raise subprocess.TimeoutExpired(command, 1)
                return original_run(command, **kwargs)

            with patch.object(mutation.subprocess, "run", side_effect=stop_mutant), \
                 self.assertRaises(subprocess.TimeoutExpired):
                mutation.run_source_replacement(self.manifest("first"), workspace=workspace)
            self.assertEqual(source.read_bytes(), self.original)
            for name in ("first", "second"):
                mutation.run_source_replacement(self.manifest(name), workspace=workspace)
                self.assertEqual(source.read_bytes(), self.original)
        self.assertEqual((self.root / self.source).read_bytes(), self.original)

    def test_linked_inputs_cannot_be_used_as_mutation_destinations(self):
        linked = self.root / "tests/source.rs"
        linked.write_bytes(self.original)
        manifest = self.manifest("first")
        manifest["mutation"]["file"] = "tests/source.rs"
        with self.assertRaisesRegex(ValueError, "private copy"):
            mutation.run_source_replacement(manifest)
        self.assertEqual(linked.read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
