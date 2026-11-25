import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from roomeq_pilot_inventory import summarize
from src.payload_binding import ALGORITHM, payload_digest


class PilotFixtures:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def report(self, name, source, decision="accept", evidence="independent_measured", endpoint="endpoint", graph="graph", seat="held", stimulus="stimulus", level="ref", rig="rig", recordings=None):
        folder = self.root / name
        folder.mkdir()
        deps = []
        arms = ("baseline", "candidate", "baseline_repeat")
        grid = [100, 200, 500]
        p = {
            "version": "field-decision-v1", "rig_id": rig, "source_id": source,
            "candidate_graph_id": "candidate", "baseline_graph_id": "baseline",
            "calibration_id": "cal", "level_reference_id": level,
            "candidate_frozen_before_held_out": True, "frequencies_hz": grid, "target_db": [80] * 3,
            "training_seat_ids": ["fit"], "band_hz": [100, 500], "minimum_improvement_db": 0.25,
            "repeat_multiplier": 1, "calibration_uncertainty_db": 0, "max_output_dbfs": -3,
            "seats": [{"seat_id": seat, "held_out": True, "protected": True, "max_regression_db": 0.5}],
        }
        frozen = {"version": "roomeq.field-session-protocol/v1", "protocol": p, "sample_rate_hz": 48000,
                  "baseline_repeat_id": "repeat", "stimulus_hash": stimulus}
        native = {"example_preset": graph}
        files = {"graph": json.dumps(native), "protocol": json.dumps(frozen)}
        files.update({arm: (recordings or {}).get(arm, f"{name}-{arm}") for arm in arms})
        files["calibration"] = "calibrated test fixture"
        for filename, content in files.items():
            if isinstance(content, str):
                content = content.encode()
            (folder / filename).write_bytes(content)
            deps.append({"path": filename, "sha256": hashlib.sha256(content).hexdigest()})
        after = 3 if decision == "retain_baseline" else 0
        takes = {"seat_id": seat}
        for arm, dep, error in zip(arms, deps[2:], (2, after, 2.25)):
            takes[arm] = {
                "take_id": f"{arm}:{seat}:{dep['sha256']}", "content_digest": dep["sha256"],
                "evidence_class": evidence, "rig_id": rig, "source_id": source, "seat_id": seat,
                "graph_id": "candidate" if arm == "candidate" else "baseline",
                "level_reference_id": level, "calibration_id": "cal", "frequencies_hz": grid,
                "spl_db": [80 + error] * 3,
            }
        measured = {"version": "field-decision-v1", "auditory_frequency_measure": "glasberg-moore-erb-rate-1990-v1",
                    "decision": decision, "worst_protected_seat": seat, "worst_protected_improvement_db": 2 - after,
                    "seats": [{"seat_id": seat, "baseline_residual_db": 2, "candidate_residual_db": after,
                               "improvement_db": 2 - after, "baseline_repeat_difference_db": 0.25,
                               "required_improvement_db": 0.5, "candidate_worst_abs_residual_db": after,
                               "candidate_worst_frequency_hz": 500, "out_of_band": []}]}
        observation = {"version": "roomeq.operator-playback-check/v1", "operator_id": "operator",
                       "graph_id": "candidate", "endpoint": endpoint, "sample_rate_hz": 48000,
                       "playback_and_routing_observed": True, "observed_output_dbfs": -10, "output_assignments": {"L": 0, "R": 1}}
        handoff = {"version": "roomeq.field-capture-handoff/v1", "operator_id": "operator", "rig_id": rig,
                   "stimulus_hash": stimulus, "calibration_id": "cal", "level_reference_id": level,
                   "sample_rate_hz": 48000, "takes": [
                       {"source": source, "seat": seat, "graph_id": takes[arm]["graph_id"],
                        "file_sha256": takes[arm]["content_digest"], "evidence_class": evidence} for arm in arms]}
        for filename, record in (("observation", observation), ("handoff", handoff)):
            content = json.dumps(record).encode()
            (folder / filename).write_bytes(content)
            deps.append({"path": filename, "sha256": hashlib.sha256(content).hexdigest()})
        data = {
            "rig_id": rig, "source_id": source, "candidate_graph": "candidate", "baseline_graph": "baseline",
            "protocol": p, "stimulus_hash": stimulus, "dependencies": deps,
            "graph_sha256": deps[0]["sha256"], "native_graph": native, "protocol_sha256": deps[1]["sha256"],
            "provenance": {"operator_observed": True, "operator_id": "operator", "endpoint": endpoint, "sample_rate_hz": 48000,
                           "output_assignments": {"L": 0, "R": 1}, "observed_output_dbfs": -10},
            "seat_inputs": [takes], "measured_decision": measured,
            "unverified_numerical_diagnostic": {"decision": "accept"},
        }
        binding = {"algorithm": ALGORITHM, "graph_identity": "candidate", "sha256": payload_digest(data, "candidate")}
        (folder / "report.json").write_text(json.dumps({"version": "roomeq.field-session-report/v1", "payload": data, "payload_binding": binding}))
        return f"{name}/report.json"

    def task(self, reports, kind="rig", sources=("L", "R"), endpoint="endpoint", origin="field", state="completed", eligibility="eligible"):
        return {"rig_id": "rig", "target": "target", "task_id": "task", "origin": origin, "endpoint": endpoint,
                "scope": {"kind": kind, "sources": [{"source_id": s, "reserved_seats": ["held"]} for s in sources]},
                "history": [{"sequence": 1, "target_eligibility": eligibility, "state": state,
                             "reports": [{"source_id": s, "path": p} for s, p in reports]}]}

    def inventory(self, *tasks):
        return summarize({"version": "roomeq.pilot-intake/v1", "attempts": list(tasks)}, self.root)


class PilotInventoryTests(PilotFixtures, unittest.TestCase):
    def test_usability_counts_completion_and_interpretation_for_the_same_person(self):
        sessions = [
            {"participant_id": "one", "completed_without_help": True, "interpretation": "correct"},
            {"participant_id": "two", "completed_without_help": True, "interpretation": "incorrect"},
            {"participant_id": "three", "completed_without_help": False, "interpretation": "correct",
             "first_blocked_step": "loading the preset", "elapsed_seconds": 65.5},
            {"participant_id": "four", "interpretation": "not_assessed"},
        ]
        intake = {"version": "roomeq.pilot-intake/v1", "attempts": [], "usability_sessions": sessions}
        result = summarize(intake, self.root)["usability"]
        self.assertEqual(result["participants"], 4)
        self.assertEqual(result["completed_without_help"], 2)
        self.assertEqual(result["completed_without_help_and_interpreted_correctly"], 1)
        self.assertEqual(result["interpretation"], {"correct": 2, "incorrect": 1, "not_assessed": 1})
        self.assertEqual(result["sessions"], sessions)

    def test_usability_rejects_mistyped_observations_and_duplicate_participants(self):
        session = {"participant_id": "operator", "interpretation": "correct"}
        intake = {"version": "roomeq.pilot-intake/v1", "attempts": []}
        for key, value in (("completed_without_help", 1), ("completed_without_help", 0.0),
                           ("completed_without_help", "true"), ("first_blocked_step", [])):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                summarize(dict(intake, usability_sessions=[dict(session, **{key: value})]), self.root)
        with self.assertRaisesRegex(ValueError, "duplicate usability"):
            summarize(dict(intake, usability_sessions=[session, session]), self.root)

    def test_stereo_requires_both_sources_same_setup(self):
        left = self.report("left", "L")
        right = self.report("right", "R")
        task = self.task([("L", left), ("R", right)])
        result = self.inventory(task, task)
        self.assertEqual(result["field"]["verified_rig_wide"], 1)
        self.assertEqual(result["field"]["tasks"], 1)
        only_left = self.inventory(self.task([("L", left)]))
        self.assertEqual(only_left["field"]["verified_rig_wide"], 0)
        self.assertEqual(only_left["attempts"][0]["source_results"][1]["reason"], "report is missing")
        single = self.inventory(self.task([("L", left)], kind="source", sources=("L",)))
        self.assertEqual(single["field"]["verified_source_scoped_tasks"], 1)
        self.assertEqual(single["field"]["verified_rig_wide"], 0)
        wrong_graph = self.report("different", "R", graph="another graph")
        self.assertEqual(self.inventory(self.task([("L", left), ("R", wrong_graph)]))["field"]["verified_rig_wide"], 0)
        wrong_level = self.report("different-level", "R", level="different")
        self.assertEqual(self.inventory(self.task([("L", left), ("R", wrong_level)]))["field"]["verified_rig_wide"], 0)
        wrong_stimulus = self.report("different-stimulus", "R", stimulus="different")
        self.assertEqual(self.inventory(self.task([("L", left), ("R", wrong_stimulus)]))["field"]["verified_rig_wide"], 0)

    def test_cross_target_duplicate_source_and_reserved_seat(self):
        left = self.report("left", "L")
        one = self.task([("L", left)], kind="source", sources=("L",), endpoint="other endpoint")
        self.assertEqual(self.inventory(one)["attempts"][0]["outcome"], "insufficient_or_stale")
        one["endpoint"] = "endpoint"
        one["scope"]["sources"][0]["reserved_seats"] = ["other"]
        self.assertEqual(self.inventory(one)["attempts"][0]["outcome"], "insufficient_or_stale")
        dup = self.task([("L", left), ("L", left)], kind="source", sources=("L",))
        with self.assertRaisesRegex(ValueError, "duplicate source report"):
            self.inventory(dup)
        dup = self.task([], sources=("L", "L"))
        with self.assertRaisesRegex(ValueError, "duplicate source in task"):
            self.inventory(dup)

    def test_rebound_adverse_result_and_changed_frozen_policy_cannot_qualify(self):
        path = self.report("adverse", "L", decision="retain_baseline")
        report = self.root / path
        original = report.read_text()
        task = self.task([("L", path)], kind="source", sources=("L",))
        for mutation, detail in (("decision", "disagrees with replay"), ("policy", "frozen protocol file"),
                                 ("metric", "candidate_residual_db"), ("frequency", "capture grid")):
            with self.subTest(mutation=mutation):
                document = json.loads(original)
                data = document["payload"]
                if mutation == "decision":
                    data["measured_decision"]["decision"] = "accept"
                elif mutation == "policy":
                    data["protocol"]["minimum_improvement_db"] = 5
                elif mutation == "metric":
                    data["measured_decision"]["seats"][0]["candidate_residual_db"] = 0
                else:
                    data["seat_inputs"][0]["candidate"]["frequencies_hz"][1] += 10
                document["payload_binding"]["sha256"] = payload_digest(data, "candidate")
                report.write_text(json.dumps(document))
                result = self.inventory(task)
                self.assertEqual(result["field"]["verified_source_scoped_tasks"], 0)
                self.assertIn(detail, result["attempts"][0]["source_results"][0]["reason"])

    def test_two_replayed_sources_need_the_same_observed_output_assignment(self):
        left, right = self.report("left", "L"), self.report("right", "R")
        report = self.root / right
        doc = json.loads(report.read_text())
        doc["payload"]["provenance"]["output_assignments"] = {"L": 1, "R": 0}
        observation = report.parent / "observation"
        record = json.loads(observation.read_text())
        record["output_assignments"] = doc["payload"]["provenance"]["output_assignments"]
        observation.write_text(json.dumps(record))
        dep = next(x for x in doc["payload"]["dependencies"] if x["path"] == observation.name)
        dep["sha256"] = hashlib.sha256(observation.read_bytes()).hexdigest()
        doc["payload_binding"]["sha256"] = payload_digest(doc["payload"], "candidate")
        report.write_text(json.dumps(doc))
        result = self.inventory(self.task([("L", left), ("R", right)]))
        self.assertEqual(result["field"]["verified_rig_wide"], 0)
        self.assertIn("output_assignments", result["attempts"][0]["reason"])
        self.assertTrue(all(s["outcome"] == "verified_improvement" for s in result["attempts"][0]["source_results"]))

    def test_field_claim_needs_the_original_playback_and_capture_declarations(self):
        path = self.report("source", "L")
        report = self.root / path
        original = report.read_text()
        task = self.task([("L", path)], kind="source", sources=("L",))
        for change, reason in (("graph", "original preset"), ("output", "playback observation"), ("operator", "playback observation"),
                               ("attestation", "independent capture attestation")):
            with self.subTest(change=change):
                doc = json.loads(original)
                data = doc["payload"]
                if change == "graph":
                    data["native_graph"] = {"example_preset": "different"}
                elif change == "output":
                    data["provenance"]["observed_output_dbfs"] = -15
                elif change == "operator":
                    data["provenance"]["operator_id"] = "different"
                else:
                    handoff = report.parent / "handoff"
                    record = json.loads(handoff.read_text())
                    record["takes"][0]["evidence_class"] = "unknown"
                    handoff.write_text(json.dumps(record))
                    dep = next(d for d in data["dependencies"] if d["path"] == handoff.name)
                    dep["sha256"] = hashlib.sha256(handoff.read_bytes()).hexdigest()
                doc["payload_binding"]["sha256"] = payload_digest(data, "candidate")
                report.write_text(json.dumps(doc))
                row = self.inventory(task)["attempts"][0]["source_results"][0]
                self.assertEqual(row["outcome"], "insufficient_or_stale")
                self.assertIn(reason, row["reason"])

    def test_adverse_missing_unknown_and_synthetic(self):
        left = self.report("left", "L", decision="retain_baseline")
        result = self.inventory(self.task([("L", left)]))
        self.assertEqual(result["attempts"][0]["outcome"], "baseline_retained")
        self.assertEqual(result["attempts"][0]["source_results"][1]["outcome"], "insufficient_or_stale")
        self.assertEqual(result["field"]["tasks_with_insufficient_or_stale"], 1)
        unknown = self.report("unknown", "L", evidence="unknown")
        row = self.inventory(self.task([("L", unknown)], kind="source", sources=("L",), state="failed"))["attempts"][0]
        self.assertEqual(row["outcome"], "insufficient_or_stale")
        synthetic = self.report("synthetic", "L", evidence="synthetic_or_derived")
        with self.assertRaisesRegex(ValueError, "generated evidence"):
            self.inventory(self.task([("L", synthetic)], kind="source", sources=("L",)))
        self.assertEqual(self.inventory(self.task([("L", synthetic)], kind="source", sources=("L",), origin="generated"))["generated_test_attempts"], 1)
        incomplete = self.task([], state="failed", eligibility="unresolved")
        incomplete["scope"] = None
        incomplete["endpoint"] = None
        incomplete["history"][0]["reports"] = [{"source_id": "L", "path": unknown}]
        self.assertEqual(self.inventory(incomplete)["field"]["tasks"], 1)
        self.assertEqual(self.inventory(incomplete)["attempts"][0]["source_results"][0]["reason"], "source is not registered in task")

    def test_distinct_rooms_unknown_and_rig_counts(self):
        left1 = self.report("left1", "L")
        right1 = self.report("right1", "R")
        left2 = self.report("left2", "L", rig="rig-2")
        right2 = self.report("right2", "R", rig="rig-2")
        first = self.task([("L", left1), ("R", right1)])
        first["room_id"] = "room-a"
        second = self.task([("L", left2), ("R", right2)])
        second["rig_id"] = "rig-2"
        second["room_id"] = "room-a"
        unknown = self.task([], state="failed", eligibility="unresolved")
        unknown["rig_id"] = "rig-3"
        result = self.inventory(first, second, unknown)["field"]
        self.assertEqual(result["attempted_rigs"], 3)
        self.assertEqual(result["known_attempted_rooms"], 1)
        self.assertEqual(result["verified_rooms"], 1)
        self.assertEqual(result["verified_rig_wide_rooms"], 1)
        self.assertEqual(result["unknown_room_tasks"], 1)
        second["room_id"] = None
        result = self.inventory(first, second, unknown)["field"]
        self.assertEqual(result["verified_rooms"], 1)
        self.assertEqual(result["verified_tasks_unknown_room"], 1)
        self.assertEqual(result["unknown_room_tasks"], 2)
        second["room_id"] = "room-b"
        self.assertEqual(self.inventory(first, second, unknown)["field"]["verified_rooms"], 2)

    def test_stale_and_conflicting_retry(self):
        left = self.report("left", "L")
        (self.root / "left" / "candidate").write_text("changed")
        task = self.task([("L", left)], kind="source", sources=("L",))
        self.assertEqual(self.inventory(task)["attempts"][0]["outcome"], "insufficient_or_stale")
        other = self.task([], kind="source", sources=("L",), state="failed")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.inventory(task, other)

    def test_reused_recording_cannot_supply_a_repeat_or_a_second_source(self):
        copied = self.report("copied", "L", recordings={"baseline": "same audio", "baseline_repeat": "same audio"})
        single = self.task([("L", copied)], kind="source", sources=("L",))
        result = self.inventory(single)
        self.assertEqual(result["field"]["verified_source_scoped_tasks"], 0)
        self.assertIn("reused", result["attempts"][0]["source_results"][0]["reason"])

        left = self.report("left", "L", recordings={"candidate": "shared recording"})
        right = self.report("right", "R", recordings={"candidate": "shared recording"})
        result = self.inventory(self.task([("L", left), ("R", right)]))
        self.assertEqual(result["field"]["verified_rig_wide"], 0)
        for row in result["attempts"][0]["source_results"]:
            self.assertEqual(row["outcome"], "insufficient_or_stale")
            self.assertIn("reused", row["reason"])

    def test_reopening_one_measurement_cannot_qualify_two_rooms(self):
        left = self.report("left", "L")
        first = self.task([("L", left)], kind="source", sources=("L",))
        first["room_id"] = "room-a"
        second = dict(first, task_id="return-visit")
        valid = self.inventory(first, second)["field"]
        self.assertEqual((valid["verified_rooms"], valid["verified_source_scoped_tasks"]), (1, 2))
        second["room_id"] = "room-b"
        result = self.inventory(first, second)["field"]
        self.assertEqual(result["known_attempted_rooms"], 2)
        self.assertEqual(result["verified_rooms"], 0)
        self.assertEqual(result["tasks_with_insufficient_or_stale"], 2)

    def test_registered_task_rejects_a_take_from_a_different_measurement(self):
        path = self.report("left", "L")
        report = self.root / path
        original = report.read_bytes()
        task = self.task([("L", path)], kind="source", sources=("L",))
        for key in ("source_id", "seat_id", "rig_id", "graph_id", "level_reference_id", "calibration_id"):
            with self.subTest(key=key):
                document = json.loads(original)
                data = document["payload"]
                data["seat_inputs"][0]["candidate"][key] = "other"
                document["payload_binding"]["sha256"] = payload_digest(data, "candidate")
                report.write_text(json.dumps(document))
                source = self.inventory(task)["attempts"][0]["source_results"][0]
                self.assertEqual(source["outcome"], "insufficient_or_stale")
                self.assertIn("held", source["reason"])


if __name__ == "__main__":
    unittest.main()
