"""Symmetry controls for the independent-send screen arithmetic and ranking."""

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "qa" / "pilot"))
sys.path.insert(0, str(ROOT / "scripts"))

import large_room_configured_sub as sends  # noqa: E402  # pyright: ignore[reportMissingImports]


def trial(index, tick, worst=1.0, mean=1.0):
    return {"index": index, "eligible": True, "send_tick": tick, "gain_db": 0,
            "worst_flat_improvement_db": worst, "mean_flat_improvement_db": mean,
            "worst_cancellation_db": 5.0, "worst_loss_db": 1.0,
            "delay_samples": 168, "inverted": True}


class SendGainTests(unittest.TestCase):
    def test_zero_redistribution_is_the_configured_equal_send(self):
        self.assertEqual(sends.send_gains(0, True), {"L": 1.0, "R": 1.0})

    def test_redistribution_preserves_total_and_swaps_with_sign(self):
        for tick in range(-6, 7):
            gains = sends.send_gains(tick, True)
            self.assertAlmostEqual(0.5 * gains["L"] + 0.5 * gains["R"], 1.0)
            self.assertGreaterEqual(min(gains.values()), 0.25)
            swapped = sends.send_gains(-tick, True)
            self.assertEqual((swapped["L"], swapped["R"]), (gains["R"], gains["L"]))

    def test_symmetric_case_retains_equal_sends(self):
        # Identical metrics at every tick: no asymmetric proposal earns an
        # improvement, so ranking must keep tick 0 first.
        trials = [trial(i, tick) for i, tick in enumerate(range(-6, 7))]
        ranked = sends.rank_trials(trials)
        self.assertEqual(ranked[0]["send_tick"], 0)

    def test_asymmetric_benefit_moves_the_tick(self):
        trials = [trial(0, 0), trial(1, 3, worst=2.0), trial(2, -3)]
        ranked = sends.rank_trials(trials)
        self.assertEqual(ranked[0]["send_tick"], 3)


if __name__ == "__main__":
    unittest.main()
