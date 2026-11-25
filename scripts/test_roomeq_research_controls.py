import cmath
import math
import unittest
from unittest.mock import patch

import roomeq_research_controls as controls


class ResearchControlTests(unittest.TestCase):
    def test_a_source_delay_creates_no_new_spatial_control(self):
        def same_field_with_delay(source, seat, frequency):
            return complex(1 + seat[0], seat[1]) * cmath.exp(-2j * math.pi * frequency * source)

        with patch.object(controls, "transfer", same_field_with_delay):
            score = controls.source_nonproportionality((0, 0.005), controls.SUB_TRAINING)
        self.assertAlmostEqual(score, 0.0, places=12)

    def test_spatial_independence_retains_phase_and_marks_missing_evidence(self):
        for scale in (1e-250, 1.0, 1e250):
            result = controls.spatial_independence((scale, scale), (1j, -1j))
            self.assertAlmostEqual(result["complex"], 1.0)
            self.assertAlmostEqual(result["magnitude_lower_bound"], 0.0)
        result = controls.spatial_independence((1, 0), (0, 1))
        self.assertAlmostEqual(result["magnitude_lower_bound"], 1.0)
        self.assertIsNone(controls.spatial_independence((1,), (2,)))
        self.assertIsNone(controls.spatial_independence((1, 1), (0, 0)))
        with self.assertRaises(ValueError):
            controls.spatial_independence((1, 2), (1,))
        with self.assertRaises(ValueError):
            controls.spatial_independence((1, float("nan")), (2, 1))

    def test_microphone_locations_exclude_reserved_patches(self):
        fixed, adaptive = controls.positions()
        self.assertEqual(len(fixed), len(adaptive))
        self.assertNotEqual(set(fixed), set(adaptive))
        self.assertFalse(set(fixed) & controls.RESERVED)
        self.assertFalse(set(adaptive) & controls.RESERVED)
        self.assertFalse(set(controls.PATCHES[0]) & set(controls.PATCHES[1]))
        self.assertFalse(set(controls.SUB_TRAINING) & controls.RESERVED)
        self.assertEqual(controls.mic_comparison(), controls.mic_comparison())
        results = controls.mic_comparison()
        self.assertNotEqual(results[0]["worst_error_db"], results[2]["worst_error_db"])

    def test_independent_search_contains_common_control(self):
        results = controls.sub_comparison()
        self.assertEqual(results, controls.sub_comparison())
        self.assertLess(results[0]["training_source_nonproportionality"],
                        results[2]["training_source_nonproportionality"])
        for common, independent in zip(results[::2], results[1::2]):
            self.assertLessEqual(independent["training_worst_db"], common["training_worst_db"] + 1e-12)
            self.assertLessEqual(independent["max_output_gain"], 1.0)


if __name__ == "__main__":
    unittest.main()
