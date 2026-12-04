import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import src.alignment as alignment
from scripts import check_aligner_reach as reach


class AlignerReachTest(unittest.TestCase):
    def test_reach_of_shipped_and_wide_settings(self):
        self.assertEqual(reach.reach_px(4), 22)
        self.assertEqual(reach.reach_px(8), 38)

    def test_run_restores_the_shipped_radius(self):
        rng = np.random.default_rng(0)
        gt = rng.random((32, 32, 3), dtype=np.float32) * 0.8
        rows = reach.run(gt, [2], [4, 8], frames=512)
        self.assertEqual([r["radius"] for r in rows], [4, 8])
        self.assertEqual(alignment.COARSE_SEARCH_RADIUS, 4)


if __name__ == "__main__":
    unittest.main()
