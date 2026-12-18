import unittest
import numpy as np
from run import choose_threshold


class PolicyTests(unittest.TestCase):
    def test_excludes_low_confidence_error(self):
        p = np.array([[.55, .45], [.9, .1], [.1, .9]])
        self.assertEqual(choose_threshold(p, np.array([1, 0, 1])), .56)

    def test_rejects_infeasible_target(self):
        with self.assertRaises(ValueError):
            choose_threshold(np.array([[.8, .2]]), np.array([1]))
