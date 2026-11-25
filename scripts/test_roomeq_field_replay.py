import copy
import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from roomeq_pilot_inventory import measured_outcome
from src.field_replay import ARMS, erb_rms, replay_decision
from src.field_wav_replay import review_receipt, waveform_levels
from src.payload_binding import payload_digest
from test_roomeq_pilot_inventory import PilotFixtures


def mono_pcm(frames, width):
    result = io.BytesIO()
    with wave.open(result, "wb") as stream:
        stream.setparams((1, width, 48_000, 0, "NONE", "not compressed"))
        stream.writeframes(b"".join(int(x).to_bytes(width, "little", signed=width > 1) for x in frames))
    return result.getvalue()


class FieldReplayTests(PilotFixtures, unittest.TestCase):
    def archive(self, folder, source="L", decision="accept"):
        shift = 1 if source == "L" else 5
        waves = {arm: mono_pcm([0] * (i + shift) + [16_384, 0], 2) for i, arm in enumerate(ARMS)}
        report = self.root / self.report(folder, source, decision, recordings=waves)
        data = json.loads(report.read_text())["payload"]
        artifacts = {a["path"]: a for a in data["dependencies"]}
        seat = data["seat_inputs"][0]
        band = [100, 500]
        offsets = {arm: {"method": "full_ir_dtft_v1", "calibration_id": "cal",
                         "magnitude_offset_db": seat[arm]["spl_db"][0] - 20 * math.log10(0.5)} for arm in ARMS}
        base = {"path": "baseline", "file_sha256": artifacts["baseline"]["sha256"], "source": source,
                "seat": "held", "graph_id": "baseline", "stimulus_hash": "stimulus", "synthetic": False,
                "settings": offsets["baseline"], "valid_band_hz": band}
        entry = {"path": "candidate", "source": source, "seat": "held", "graph_id": "candidate",
                 "stimulus_hash": "stimulus", "synthetic": False, "ir_analysis": {
                     "file_sha256": artifacts["candidate"]["sha256"], "baseline": base,
                     "settings": offsets["candidate"], "valid_band_hz": band}}
        deployment = dict(data["provenance"], graph_id="candidate", readback=artifacts["observation"], evidence_kind="operator_observed")
        revision = {"graph": artifacts["graph"], "candidate_graph": "candidate", "field_protocols": [artifacts["protocol"]],
                    "deployments": [deployment], "field_reports": [{"artifact": {"path": report.name,
                        "sha256": hashlib.sha256(report.read_bytes()).hexdigest()}, "protocol_index": 0, "deployment_index": 0}],
                    "takes": [{"entry": entry, "dependencies": [artifacts["candidate"], artifacts["baseline"]]}]}
        setup = {"rig_id": "rig", "baseline_graph": "baseline", "stimulus_hash": "stimulus", "calibration_id": "cal",
                 "level_reference_id": "ref", "sample_rate_hz": 48000, "operator_id": "operator",
                 "calibration": artifacts["calibration"]}
        repeat = {"source": source, "seat": "held", "repeat_id": "repeat", "synthetic": False,
                  "artifact": artifacts["baseline_repeat"], "settings": offsets["baseline_repeat"], "valid_band_hz": band}
        # A later revision and deployment must not replace the report's archived selection.
        revision["deployments"].append(dict(deployment, endpoint="replacement"))
        session = {"version": "roomeq.commissioning-session/v1", "baseline_graph": "baseline",
                   "baseline": {"setup": setup, "takes": [repeat]}, "active_revision": 1,
                   "revisions": [revision, {"candidate_graph": "new", "field_reports": []}]}
        (report.parent / "session.json").write_text(json.dumps(session))
        return report

    def replay(self, report, source="L"):
        return measured_outcome(report, "rig", "endpoint", source, ["held"], report.parent / "session.json")[0]

    def run_reviewer(self, report, *args):
        return subprocess.run([sys.executable, str(Path(__file__).with_name("replay_roomeq_field.py")), str(report),
                               "--session", str(report.parent / "session.json"), *args], capture_output=True, text=True)

    def test_second_operator_replays_moved_session_without_modifying_originals(self):
        report = self.archive("original", decision="retain_baseline")
        with tempfile.TemporaryDirectory() as dest:
            root = Path(shutil.copytree(report.parent, Path(dest) / "return visit"))
            def contents():
                return {p.name: p.read_bytes() for p in root.iterdir()}
            before = contents()
            for path in root.iterdir():
                path.chmod(0o444)
            root.chmod(0o555)
            try:
                run = self.run_reviewer(root / report.name, "--reviewer-id", "returning-reviewer")
                self.assertEqual(run.returncode, 0, run.stderr)
                receipt = json.loads(run.stdout)
                self.assertEqual(receipt["reviewer_id"], "returning-reviewer")
                self.assertEqual(receipt["result"]["decision"], "retain_baseline")
                self.assertAlmostEqual(receipt["result"]["worst_protected_improvement_db"], -1)
                self.assertEqual(receipt["result"]["recordings_replayed"], 3)
                self.assertLess(receipt["result"]["max_abs_level_difference_db"], 1e-10)
                self.assertEqual(contents(), before)
            finally:
                root.chmod(0o755)
        personal = self.run_reviewer(report, "--reviewer-id", "operator")
        self.assertNotEqual(personal.returncode, 0)
        self.assertIn("different operator", personal.stderr)

    def test_wrong_gain_pair_repeat_report_and_route_cannot_replay(self):
        report = self.archive("bad")
        session_path = report.parent / "session.json"
        original = json.loads(session_path.read_text())
        for key, clue in (("offset", "differs from WAV"), ("repeat", "baseline repeat"), ("pair", "baseline path"),
                          ("report", "not uniquely registered"), ("route", "deployment"), ("conflict", "ambiguous"),
                          ("calibration", "calibration artifact"), ("operator", "baseline setup")):
            with self.subTest(change=key):
                session = copy.deepcopy(original)
                rev = session["revisions"][0]
                analysis = rev["takes"][0]["entry"]["ir_analysis"]
                if key == "offset":
                    analysis["settings"]["magnitude_offset_db"] += 1.5
                elif key == "repeat":
                    session["baseline"]["takes"][0]["repeat_id"] = "wrong"
                elif key == "pair":
                    analysis["baseline"]["path"] = "baseline_repeat"
                elif key == "report":
                    rev["field_reports"][0]["artifact"]["sha256"] = "0" * 64
                elif key == "route":
                    rev["field_reports"][0]["deployment_index"] = 1
                elif key == "calibration":
                    session["baseline"]["setup"].pop("calibration")
                elif key == "operator":
                    session["baseline"]["setup"]["operator_id"] = "other"
                else:
                    rev["takes"].append(copy.deepcopy(rev["takes"][0]))
                    analysis["settings"]["magnitude_offset_db"] += 1.5
                session_path.write_text(json.dumps(session))
                row = self.replay(report)
                self.assertEqual(row["outcome"], "insufficient_or_stale", row)
                self.assertIn(clue, row["reason"])
        session_path.write_text(json.dumps(original))
        with (report.parent / "candidate").open("ab") as changed:
            changed.write(b"changed")
        self.assertIn("dependency changed", self.replay(report)["reason"])

    def test_whole_rig_review_counts_reproduced_adverse_result_and_rejects_stale_receipts(self):
        left, right = self.archive("left"), self.archive("right", "R", "retain_baseline")
        task = self.task([("L", "left/report.json"), ("R", "right/report.json")], state="baseline_retained")
        task["room_id"] = "room-a"
        reports = task["history"][0]["reports"]
        for item, path in zip(reports, (left, right)):
            row = self.replay(path, item["source_id"])
            self.assertIn("evidence", row, row["reason"])
            receipt = review_receipt(row, "reviewer")
            (path.parent / "review.json").write_text(json.dumps(receipt))
            item.update(session=f"{path.parent.name}/session.json", review=f"{path.parent.name}/review.json")
        counts = self.inventory(task)["field"]
        self.assertEqual((counts["independently_reproduced_rigs_in_known_rooms"], counts["independently_reproduced_rig_wide_rooms"],
                          counts["independently_reproduced_tasks"], counts["verified_rig_wide"]), (1, 1, 1, 0))
        self.assertEqual(self.inventory(dict(task, origin="generated"))["field"]["independently_reproduced_tasks"], 0)
        self.assertEqual(self.inventory(dict(task, room_id=None))["field"]["independently_reproduced_rig_wide_rooms"], 0)
        valid = right.parent / "review.json"
        original = json.loads(valid.read_text())
        for fault in ("old source", "acquirer", "altered score", "partial review", "different reviewer"):
            with self.subTest(fault=fault):
                receipt = copy.deepcopy(original)
                if fault == "old source":
                    receipt = json.loads((left.parent / "review.json").read_text())
                elif fault == "acquirer":
                    receipt["reviewer_id"] = "operator"
                elif fault == "altered score":
                    receipt["result"]["seats"][0]["improvement_db"] = 20.0
                elif fault == "partial review":
                    reports[1].pop("review")
                else:
                    receipt["reviewer_id"] = "separate-reviewer"
                valid.write_text(json.dumps(receipt))
                result = self.inventory(task)
                self.assertEqual(result["field"]["independently_reproduced_tasks"], 0)
                self.assertEqual(result["attempts"][0]["outcome"], "baseline_retained")
                reports[1]["review"] = "right/review.json"
        reports[1].pop("session")
        result = self.inventory(task)
        self.assertFalse(result["attempts"][0]["source_results"][1]["review"]["verified"])
        self.assertEqual(result["field"]["independently_reproduced_tasks"], 0)

    def test_consistent_saved_curves_and_scores_still_need_the_recordings(self):
        report = self.archive("edited-curves", decision="retain_baseline")
        doc = json.loads(report.read_text())
        data = doc["payload"]
        data["seat_inputs"][0]["candidate"]["spl_db"] = list(data["protocol"]["target_db"])
        decision = data["measured_decision"]
        decision.update(decision="accept", worst_protected_improvement_db=2)
        decision["seats"][0].update(candidate_residual_db=0, improvement_db=2, candidate_worst_abs_residual_db=0)
        doc["payload_binding"]["sha256"] = payload_digest(data, "candidate")
        report.write_text(json.dumps(doc))
        session_path = report.parent / "session.json"
        session = json.loads(session_path.read_text())
        session["revisions"][0]["field_reports"][0]["artifact"]["sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
        session_path.write_text(json.dumps(session))
        archived, _ = measured_outcome(report, "rig", "endpoint", "L", ["held"])
        self.assertEqual(archived["replay"]["basis"], "saved_calibrated_levels")
        self.assertEqual(archived["replay"]["decision"], "accept")
        row = self.replay(report)
        self.assertEqual(row["outcome"], "insufficient_or_stale")
        self.assertIn("held candidate at 100 Hz", row["reason"])

    def test_nonuniform_grid_and_full_waveform_across_pcm_and_float(self):
        from scipy.io import wavfile
        import numpy as np
        grid = [101.5, 1531.75, 8910.25]
        # Two taps with known magnitude squared a² + b² + 2ab cos(omega).
        expected = [12 + 10 * math.log10(0.25**2 + 0.125**2 + 2 * 0.25 * 0.125 * math.cos(2 * math.pi * f / 48000)) for f in grid]
        for width in (1, 2, 3, 4, "float"):
            with self.subTest(width=width):
                path = self.root / "two-tap.wav"
                if width == "float":
                    wavfile.write(path, 48000, np.array([0.25, 0.125], dtype=np.float32))
                else:
                    scale = 2 ** (8 * width - 1)
                    bias = 128 if width == 1 else 0
                    path.write_bytes(mono_pcm([bias + scale // 4, bias + scale // 8], width))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                for actual, level in zip(waveform_levels(path, digest, 48000, grid, 12), expected):
                    self.assertAlmostEqual(actual, level, places=10)
        f1, f2, f3 = grid
        width_a = math.log((1 + 0.00437 * f2) / (1 + 0.00437 * f1))
        width_b = math.log((1 + 0.00437 * f3) / (1 + 0.00437 * f2))
        rms = math.sqrt((width_a * (1+9)/2 + width_b * (9+25)/2) / (width_a + width_b))
        self.assertAlmostEqual(erb_rms(grid, [1, 3, 5], [0, 1, 2]), rms, places=12)

    def test_strict_benefit_threshold_and_independent_ceiling_and_out_of_band_limits(self):
        report = self.root / self.report("threshold", "L")
        data = json.loads(report.read_text())["payload"]
        policy = data["protocol"]
        saved = data["measured_decision"]
        policy.update(frequencies_hz=[50, 75, 100, 200, 500, 900, 1200], target_db=[80] * 7)
        changes = [{"band_hz": [50, 75], "change_rms_db": 2}, {"band_hz": [900, 1200], "change_rms_db": 2}]
        saved["seats"][0]["out_of_band"] = changes
        for arm in ARMS:
            take = data["seat_inputs"][0][arm]
            take.update(frequencies_hz=policy["frequencies_hz"], spl_db=take["spl_db"][:1] * 7)
        frozen_path = report.parent / "protocol"
        envelope = json.loads(frozen_path.read_text())
        for minimum, peak, limit, expected, reason in (
            (0.25, -3, 2, "accept", None), (1.75, -3, 2, "retain_baseline", "held-out improvement"),
            (0.25, -2.9, 2, "retain_baseline", "output demand"), (0.25, -3, 1.9, "retain_baseline", "out-of-band")):
            with self.subTest(minimum=minimum, peak=peak, limit=limit):
                policy.update(minimum_improvement_db=minimum, max_out_of_band_change_db=limit)
                envelope["protocol"] = policy
                frozen_path.write_text(json.dumps(envelope))
                digest = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
                data["protocol_sha256"] = digest
                data["provenance"]["observed_output_dbfs"] = peak
                saved["seats"][0]["required_improvement_db"] = minimum + 0.25
                saved["decision"] = expected
                result = replay_decision(data, {digest: frozen_path})
                self.assertEqual(result["decision"], expected)
                if reason:
                    self.assertIn(reason, " ".join(result["reasons"]))


if __name__ == "__main__":
    unittest.main()
