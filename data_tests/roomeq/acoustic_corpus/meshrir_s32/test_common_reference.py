import unittest

from common_reference import score


def row(partition, name, pre, post):
    return {"partition": partition, "seat_label": name, "seat_index": 0,
            "baseline": {"freq": {"data": [250.0, 500.0, 1000.0]}, "spl": {"data": pre}},
            "delivered": {"freq": {"data": [250.0, 500.0, 1000.0]}, "spl": {"data": post}}}


class CommonReferenceTests(unittest.TestCase):
    def test_level_is_shared_and_held_out_cannot_change_reference(self):
        rows = [row("training", "a", [0, 0, 0], [0, 0, 0]),
                row("training", "b", [3, 3, 3], [3, 3, 3]),
                row("training", "c", [6, 6, 6], [6, 6, 6]),
                row("held_out", "d", [9, 9, 9], [8, 8, 8])]
        report = {"scenarios": [{"id": "meshrir_s32_source2_reserved_positions", "playback_evidence": rows,
                                 "scorecard": {"evaluated_band_hz": [250, 1000]}}]}
        result = score(report)
        self.assertAlmostEqual(result["reference_db"], 3.0)
        held = result["positions"][-1]
        self.assertAlmostEqual(held["baseline_rms_db"], 6.0)
        self.assertAlmostEqual(held["candidate_rms_db"], 5.0)
        self.assertAlmostEqual(held["improvement_db"], 1.0)
        rows[-1]["baseline"]["spl"]["data"] = [99, 99, 99]
        self.assertAlmostEqual(score(report)["reference_db"], 3.0)

    def test_different_replay_grid_is_refused(self):
        rows = [row("training", "a", [0]*3, [0]*3) for _ in range(3)]
        rows.append(row("held_out", "d", [0]*3, [0]*3))
        rows[-1]["delivered"]["freq"]["data"][1] = 600.0
        report = {"scenarios": [{"id": "meshrir_s32_source2_reserved_positions", "playback_evidence": rows,
                                 "scorecard": {"evaluated_band_hz": [250, 1000]}}]}
        with self.assertRaisesRegex(ValueError, "grids differ"):
            score(report)


if __name__ == "__main__":
    unittest.main()
