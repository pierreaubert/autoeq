import unittest

import numpy as np

from scripts.measured_bandwidth_control import FREQ, fit, peak_eq


class BandwidthControlTest(unittest.TestCase):
    def test_biquad_unity_and_peak(self):
        np.testing.assert_allclose(peak_eq(100.0, 0.0), 0.0, atol=1e-10)
        response = peak_eq(100.0, -6.0)
        self.assertAlmostEqual(response[np.argmin(np.abs(FREQ - 100))], -6.0, delta=0.01)

    def test_four_slots_do_not_worsen_training_objective(self):
        room = -peak_eq(100.0, -6.0)
        response, filters = fit(room, 200.0)
        self.assertEqual(len(filters), 4)
        self.assertLess(np.mean((room + response) ** 2), np.mean(room**2))
        self.assertTrue(all(item["frequency_hz"] <= 200.0 for item in filters))


if __name__ == "__main__":
    unittest.main()
