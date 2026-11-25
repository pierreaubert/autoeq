import math
import unittest
import hashlib
import json
import tempfile
from pathlib import Path

from roomeq_rescore_frozen import attribute_graph, peak_response_db, score_rows
from src.frozen_output_loss import check_output_loss, check_fixture_coverage, read_targets, score_pair, target_observation


def row(before, after, freq=(25.0, 50.0, 100.0)):
    return {"logical_input": "L", "seat_index": 0,
            "baseline": {"freq": {"data": list(freq)}, "spl": {"data": before}},
            "delivered": {"freq": {"data": list(freq)}, "spl": {"data": after}}}


class FrozenRescoreTests(unittest.TestCase):
    def test_routed_sum_uses_the_logical_target_and_requires_all_its_destinations(self):
        def flat(level):
            return {"freq": [25., 100.], "spl": [level, level]}
        routes = [
            {"source_channel": "L", "destination": "L", "route_kind": "main_highpass_to_self"},
            {"source_channel": "L", "destination": "Sub", "route_kind": "redirected_bass_lowpass_to_sub"},
            {"source_channel": "LFE", "destination": "Sub", "route_kind": "lfe_to_sub"},
        ]
        graph = {"channels": {"L": {"target_curve": flat(70.), "physical_correction_target": {"curve": flat(80.)}},
                              "Sub": {"target_curve": flat(90.)}},
                 "metadata": {"bass_management": {"routing_graph": {"routes": routes}}}}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            raw = json.dumps(graph).encode()
            (directory / "graph.json").write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            binding = {"bundle_path": "graph.json", "bundle_json_sha256": digest,
                       "target_files": {name: {"member": None, "sha256": digest} for name in graph["channels"]}}
            native, targets = read_targets(binding, directory)
        playback = row([80.]*3, [74.]*3)
        playback["physical_outputs"] = ["Sub", "L"]
        self.assertEqual(target_observation(native, playback), "routed_main_sum")
        score = score_pair(playback["baseline"], playback["delivered"], targets["L"], [25., 100.])
        self.assertEqual(score["target_relative"]["bass_db"], 0.)
        for outputs in (["Sub"], ["Sub", "Sub"], ["L", "other"]):
            self.assertIsNone(target_observation(native, {**playback, "physical_outputs": outputs}))
        self.assertIsNone(target_observation(native, {"logical_input": "LFE", "physical_outputs": ["Sub"]}))
        del native["channels"]["L"]["physical_correction_target"]
        self.assertIsNone(target_observation(native, playback))

    def test_agreeing_on_missing_stereo_evidence_cannot_pass_the_fixture(self):
        scenario = {"id": "measured_stereo_t7v", "playback_evidence": [], "fixed_level_output_loss": {"seats": []}}
        empty = {"status": "verified", "targets": []}
        with self.assertRaisesRegex(ValueError, "missing control preset"):
            check_fixture_coverage(scenario, {"current": empty})
        with self.assertRaisesRegex(ValueError, "missing published control targets"):
            check_fixture_coverage(scenario, {"current": empty, "candidate": empty})
        empty["targets"] = ["L", "R"]
        with self.assertRaisesRegex(ValueError, "missing direct_channel control positions"):
            check_fixture_coverage(scenario, {"current": empty, "candidate": empty})

    def test_published_target_and_playback_use_their_common_grid(self):
        bypass = row([0., 0.], [0., 0.], (25., 400.))["baseline"]
        delivered = row([], [-30., -4., 4., -30.], (25., 50., 200., 400.))["delivered"]
        scores = score_pair(bypass, delivered, ([50., 100., 200.], [-8., 2., 4.]), [25., 400.])
        self.assertEqual(scores["sample_count"], 3)
        self.assertEqual(scores["bass_evaluated_band_hz"], [50., 200.])
        self.assertAlmostEqual(scores["gross"]["full_band_db"], 2.)
        self.assertAlmostEqual(scores["target_relative"]["bass_db"], 0.)
        self.assertAlmostEqual(scores["delivered_target_shortfall_rms_db"], math.sqrt(2.))

    def test_wrong_seat_and_stale_target_are_rejected_even_with_same_dsp(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            graph = directory / "preset.json"
            graph.write_bytes(b'{"channels":{"L":{}}}')
            assets = directory / "preset_files"
            assets.mkdir()
            member = "L__target.csv.json"
            raw = b'{"freq":[25,50,100],"spl":[70,70,70]}'
            (assets / member).write_bytes(raw)
            (assets / "measurements_index.json").write_text(json.dumps({
                "channels": {"L": {"target_curve": "L.csv", "target_curve_metadata": member}}}))
            binding = {"bundle_path": graph.name, "bundle_json_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
                       "target_files": {"L": {"member": member, "sha256": hashlib.sha256(raw).hexdigest()}}}
            playback = row([80.]*3, [74.]*3)
            playback.update(physical_outputs=["L"], partition="training", seat_label="sofa")
            pos = {"logical_input": "L", "seat_index": 0, "seat_label": "sofa"}
            scored = {**pos, "partition": "training", "sample_count": 3, "target_observation": "direct_channel",
                      "evaluated_band_hz": [25., 100.], "bass_evaluated_band_hz": [25., 100.],
                      "gross": {"full_band_db": 6., "bass_db": 6.},
                      "target_relative": {"full_band_db": 0., "bass_db": 0.}, "delivered_target_shortfall_rms_db": 0.}
            worst = {"seats": 1, "seats_with_bass": 1, "seats_with_target": 1, "seats_with_target_bass": 1}
            for measure, loss in [("gross", 6.), ("gross_bass", 6.), ("target_relative", 0.), ("target_relative_bass", 0.)]:
                worst[measure] = {**pos, "rms_db": loss, "band_hz": [25., 100.]}
            variant = {"scorecard": {"evaluated_band_hz": [25., 100.]}, "frozen_graph": binding,
                       "playback_evidence": [playback], "fixed_level_output_loss": {
                           "target_reference": "published_channel_target_at_saved_relative_level", "permitted_gain_db": 0.,
                           "seats": [scored], "worst_by_partition": {"training": worst}}}
            self.assertEqual(check_output_loss(variant, directory)["status"], "verified")
            worst["gross_bass"]["seat_label"] = "desk"
            with self.assertRaisesRegex(ValueError, "seat_label"):
                check_output_loss(variant, directory)
            worst["gross_bass"]["seat_label"] = "sofa"
            scored["target_relative"]["bass_db"] = 6.
            with self.assertRaisesRegex(ValueError, "target_relative.bass_db"):
                check_output_loss(variant, directory)
            scored["target_relative"]["bass_db"] = False
            with self.assertRaisesRegex(ValueError, "target_relative.bass_db"):
                check_output_loss(variant, directory)
            (assets / member).write_bytes(raw.replace(b"70", b"60"))
            with self.assertRaisesRegex(ValueError, "target hash mismatch"):
                read_targets(binding, directory)

    def test_broadband_cut_is_hidden_by_independent_references(self):
        rows = [row([80, 82, 84], [77, 79, 81])]
        for kind in ("august_unweighted_independent", "weighted_independent"):
            score = score_rows(rows, [20, 200], kind)
            self.assertAlmostEqual(score["improvement_median_db"], 0.0)
        fixed = score_rows(rows, [20, 200], "fixed_pre")
        self.assertAlmostEqual(fixed["post_rms_median_db"] ** 2 - fixed["pre_rms_median_db"] ** 2, 9.0)
        self.assertAlmostEqual(fixed["seats"][0]["unexplained_loss_rms_db"], 3.0)
        identity = score_rows(rows, [20, 200], "fixed_pre", identity=True)
        self.assertAlmostEqual(identity["improvement_median_db"], 0.0)

    def test_uneven_frequency_grid_exposes_historical_centering(self):
        rows = [row([0, 0, 6], [0, 0, 6], (20, 40, 320))]
        august = score_rows(rows, [20, 400], "august_unweighted_independent")
        weighted = score_rows(rows, [20, 400], "weighted_independent")
        self.assertAlmostEqual(august["pre_rms_median_db"], math.sqrt(8.5))
        self.assertAlmostEqual(weighted["pre_rms_median_db"], math.sqrt(8.4375))
        self.assertNotEqual(august["post_p95_db"], weighted["post_p95_db"])

    def test_one_fixed_target_separates_peak_reduction_from_lost_output(self):
        rows = [row([70, 90, 80], [68, 82, 75]), row([75, 90, 78], [75, 74, 78])]
        score = score_rows(rows, [20, 200], "fixed_pre", flat_target_db=80.0)
        first, second = score["seats"]
        self.assertAlmostEqual(first["unexplained_loss_rms_db"], math.sqrt(39.25))
        target = first["flat_target_output"]
        self.assertAlmostEqual(target["unexplained_loss_rms_db"], math.sqrt(7.25))
        self.assertAlmostEqual(target["bass_unexplained_loss_rms_db"], math.sqrt(7.25))
        self.assertAlmostEqual(target["post_shortfall_rms_db"], 6.5)
        self.assertEqual(second["flat_target_output"]["unexplained_loss_rms_db"], 0.0)
        self.assertGreater(second["flat_target_output"]["post_shortfall_rms_db"], 0.0)
        with self.assertRaisesRegex(ValueError, "target level must be finite"):
            score_rows(rows, [20, 200], "fixed_pre", flat_target_db=math.inf)

    def test_graph_attribution_counts_safety_gain_on_both_sides(self):
        filt = {"filter_type": "peak", "freq": 100.0, "q": 2.0, "db_gain": -6.0}
        self.assertAlmostEqual(peak_response_db(100.0, 48000, filt), -6.0, places=9)
        freqs = [50.0, 100.0, 200.0]
        baseline = [80.0, 82.0, 78.0]
        delta = [peak_response_db(f, 48000, filt) for f in freqs]
        playback = row(baseline, [x + d for x, d in zip(baseline, delta)], freqs)
        playback["partition"] = "training"
        graph = {"channels": {"L": {"plugins": [
            {"plugin_type": "gain", "parameters": {"gain_db": -2.0, "room_eq_safety_gain": True, "label": "final_electrical_headroom"}},
            {"plugin_type": "eq", "parameters": {"filters": [filt]}}]}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "graph.json"
            raw = json.dumps(graph).encode()
            path.write_bytes(raw)
            report = {"scenarios": [{"id": "test", "scorecard": {"evaluated_band_hz": [40, 220]},
                     "playback_evidence": [playback], "frozen_graph": {"bundle_path": str(path),
                     "bundle_json_sha256": hashlib.sha256(raw).hexdigest(), "dsp_sha256": "example"}}]}
            actual = attribute_graph(report, "test", 48000)["channels"][0]
            self.assertTrue(actual["gains"][0]["in_baseline"])
            self.assertLess(actual["max_grid_mismatch_db"], 1e-9)
            self.assertEqual(attribute_graph(report, "test", 48000, path)["provenance"],
                             "external_comparison_not_report_bound")
            playback["delivered"]["spl"]["data"][1] += 1
            with self.assertRaisesRegex(ValueError, "does not match"):
                attribute_graph(report, "test", 48000)
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                attribute_graph(report, "test", 48000)

    def test_different_grids_are_refused(self):
        item = row([1, 2, 3], [1, 2, 3])
        item["delivered"]["freq"]["data"][1] = 55
        with self.assertRaisesRegex(ValueError, "grids differ"):
            score_rows([item], [20, 200], "fixed_pre")

    def test_report_and_graph_reopen_after_moving_together(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = Path(temporary) / "original"
            bundle = original / "graphs" / "case" / "graph.json"
            bundle.parent.mkdir(parents=True)
            bundle.write_bytes(b'{"channels":{}}')
            receipt = {"bundle_path": "graphs/case/graph.json",
                       "bundle_json_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest()}
            case = {"id": "moved", "sample_rate_hz": 48000, "frozen_graph": receipt, "playback_evidence": [],
                    "scorecard": {"evaluated_band_hz": [20, 200]}}
            (original / "report.json").write_text(json.dumps({"scenarios": [case]}))
            moved = original.rename(Path(temporary) / "moved")
            report = json.loads((moved / "report.json").read_text())
            self.assertEqual(attribute_graph(report, "moved", 48000, report_directory=moved)["provenance"],
                             "report_bound")
            report["scenarios"][0]["frozen_graph"]["bundle_path"] = r"graphs\case\graph.json"
            self.assertEqual(attribute_graph(report, "moved", 48000, report_directory=moved)["provenance"],
                             "report_bound")
            with self.assertRaisesRegex(ValueError, "recorded 48000 Hz"):
                attribute_graph(report, "moved", 96000, report_directory=moved)
            (moved / receipt["bundle_path"]).write_text("{}")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                attribute_graph(report, "moved", 48000, report_directory=moved)


if __name__ == "__main__":
    unittest.main()
