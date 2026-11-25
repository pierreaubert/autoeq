import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from coupled_rooms_study import BLIND, FIXED, adaptive_selection, evaluate


class CoupledRoomsTests(unittest.TestCase):
    def test_design_is_blind_and_equal_distance(self):
        for selected in (FIXED, adaptive_selection()):
            self.assertEqual(len(set(selected)), 9)
            self.assertFalse(set(selected) & set(BLIND))
            self.assertEqual((min(selected), max(selected)), (0, 39))
            self.assertAlmostEqual(sum(np.diff(sorted(selected))) * .05, 1.95)

    def test_constant_transfer_reconstructs_and_bad_checksum_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local = sorted(set(FIXED + adaptive_selection() + BLIND))
            indices = np.array(local + [x + 61 for x in local])
            positions = np.column_stack((indices * .05, np.zeros(len(indices)), np.full(len(indices), 1.55)))
            response = np.zeros((len(indices), 32768))
            response[:, 0] = 1.0
            path = root / "sample.npz"
            np.savez_compressed(path, indices=indices, positions=positions, response=response, sample_rate_hz=48000.)
            meta = root / "metadata.json"
            meta.write_text(json.dumps({"selection": {"output_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}))
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                result = evaluate(path, meta)
            self.assertEqual(len(result["results"]), 24)
            self.assertTrue(all(x["worst_error_db"] == 0.0 for x in result["results"]))
            meta.write_text('{}')
            with self.assertRaisesRegex(ValueError, "checksum"):
                evaluate(path, meta)


if __name__ == "__main__":
    unittest.main()
