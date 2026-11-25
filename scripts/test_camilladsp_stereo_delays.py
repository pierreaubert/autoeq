"""Fast controls for the frozen stereo replay's inventory and independent phase reference."""

import hashlib
import json
import math
import unittest

from check_camilladsp_stereo_delays import native_response, validate_inventory


class FrozenStereoDelayTests(unittest.TestCase):
    def test_dropped_candidate_duplicate_scenario_and_substituted_manifest_fail(self):
        case = {"id": "room", "provenance": "real_measurement", "topology": "stereo_2_0"}
        manifest = json.dumps({"scenarios": [{**case, "candidate_override_config": "candidate.json"}]}).encode()
        full = {**case, "candidate": {"frozen_graph": {}}}
        report = {"tier": "nightly", "manifest_input": {"sha256": hashlib.sha256(manifest).hexdigest()},
                  "scenarios": [full]}
        validate_inventory(report, manifest)
        for scenarios in ([case], [full, full], []):
            with self.subTest(scenarios=scenarios), self.assertRaisesRegex(ValueError, "incomplete or repeated"):
                validate_inventory({**report, "scenarios": scenarios}, manifest)
        with self.assertRaisesRegex(ValueError, "matching acoustic manifest"):
            validate_inventory(report, manifest + b" ")

    def test_relative_and_common_fractional_timing_change_phase_at_unity_gain(self):
        identity = {"preamp_gain_db": 0, "delay_ms": 0, "sections": []}
        half_sample = {**identity, "delay_ms": 0.5 / 48}
        # At a quarter of the sample rate, half a sample is 45 degrees and one sample is 90.
        for channel, expected in [(identity, -1j), (half_sample, complex(-1, -1) / math.sqrt(2))]:
            response = native_response(channel, 12_000, 1)
            self.assertAlmostEqual(abs(response - expected), 0)
            self.assertAlmostEqual(abs(response), 1)


if __name__ == "__main__":
    unittest.main()
