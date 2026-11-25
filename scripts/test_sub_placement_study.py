import unittest
from unittest.mock import patch

import numpy as np
from scipy.signal import freqz

import sub_placement_study as study


class SubPlacementTests(unittest.TestCase):
    def test_measured_axes_and_phase_match_a_delayed_signed_impulse(self):
        impulses = np.zeros((3, 29, 2))
        for mic in range(3):
            for source in range(2):
                impulses[mic, 2 + source + 5 * mic, source] = (-1) ** source * (mic + 1.5)
        result = study.transfers(impulses)
        for mic in range(3):
            for source in range(2):
                expected = freqz(impulses[mic, :, source], worN=study.FREQ, fs=1200)[1]
                np.testing.assert_allclose(result[mic, source], expected, atol=1e-12)

    def test_drive_budget_and_the_direction_of_programmed_delay(self):
        for mode, count in zip(study.MODES, (1, 7, 15, 735), strict=True):
            settings, weights = study.candidates(mode)
            self.assertEqual(len(set(settings)), count)
            self.assertLessEqual(np.max(np.abs(weights).sum(axis=1)), 1 + 1e-10)
        delay = np.exp(-2j * np.pi * study.FREQ * 0.004)
        plus = study.output_weights(study.Setting(0.25, 4, 0, 0))
        minus = study.output_weights(study.Setting(0.25, -4, 0, 0))
        np.testing.assert_allclose(plus[0], 0.25)
        np.testing.assert_allclose(plus[1], 0.75 * delay)
        np.testing.assert_allclose(minus[0], 0.25 * delay)
        np.testing.assert_allclose(minus[1], 0.75)
        # The 90 Hz, -6 dB section hits exactly its specified center gain.
        with patch.object(study, "FREQ", np.array([90.0])):
            index = study.FILTERS.index((90, -6))
            value = study.filter_response.__wrapped__(index)[0]
            self.assertAlmostEqual(abs(value), 10 ** (-6 / 20), places=9)
            self.assertAlmostEqual(value.imag, 0.0, places=9)

    def test_fitting_only_opens_the_four_declared_training_arrays(self):
        traces = np.ones((15, 8, len(study.FREQ)), dtype=complex)
        seen = []

        def only_design(archive, name):
            self.assertIn("_Des_15s-1s_", name)
            self.assertTrue(name.endswith("_P5_100.mat"))
            seen.append(name)
            return traces, {"file": name}

        with patch.object(study, "read_block", only_design):
            frozen = study.fit(None)
        self.assertEqual(len(set(seen)), 4)
        for room in frozen["rooms"].values():
            self.assertEqual(set(room["selected_partner"].values()), {2})
            self.assertEqual(room["target_db"], 0.0)
            # Identical sources with a fixed flat level require no delay or filters.
            result = room["pairs"]["2"]["controllers"]["independent_eq"]
            self.assertEqual(result["setting"], vars(study.Setting(0.5, 0, 0, 0)))
            self.assertEqual(result["training_worst_rms_db"], 0.0)

    def test_one_worse_zone_vetoes_a_move_even_if_overall_error_falls(self):
        fixed = np.ones((150, len(study.FREQ)))
        fixed[0] *= 0.1
        moved = np.ones_like(fixed)
        moved[76] *= 0.5
        replays = {str(i): {"equal": study.evaluate_response(h, 0)}
                   for i, h in ((2, fixed), (3, moved))}
        result = study.compare_position(replays, "equal", 3)
        self.assertGreater(result["overall_improvement_db"], 13)
        self.assertLess(result["zone_improvement_db"]["2"], -6)
        self.assertFalse(result["advance_to_physical_comparison"])
        block = replays["3"]["equal"]["blocks"]["A2_P1"]
        self.assertEqual(block["worst_rms_trace"], 2)
        self.assertAlmostEqual(block["max_target_shortfall_db"], 20 * np.log10(2))


if __name__ == "__main__":
    unittest.main()
