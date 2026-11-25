import unittest

import numpy as np

from scripts.meshrir_measured_study import PATCHES, POOL_XY, helmholtz, idw, selection


class MeasuredStudyControls(unittest.TestCase):
    def test_matching_budgets_and_reserved_patches(self):
        fixed, adaptive = selection()
        self.assertEqual((len(fixed), len(adaptive)), (9, 9))
        self.assertNotEqual(set(fixed), set(adaptive))
        self.assertTrue(set(fixed).issubset(POOL_XY))
        self.assertTrue(set(adaptive).issubset(POOL_XY))
        self.assertTrue(set(sum(PATCHES, [])).isdisjoint(POOL_XY))

    def test_constant_idw_and_zero_complex_field(self):
        points = np.array([[0., 0.], [1., 0.], [0., 1.]])
        query = np.array([[.2, .2], [.7, .1]])
        np.testing.assert_allclose(idw(points, np.full((3, 2), 4.0), query), 4.0)
        np.testing.assert_allclose(helmholtz(points, np.zeros((3, 2), dtype=complex),
                                             query, np.array([50., 100.])), 0.0)


if __name__ == "__main__":
    unittest.main()
