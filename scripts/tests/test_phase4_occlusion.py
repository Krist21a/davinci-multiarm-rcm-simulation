"""The two sides may only interpolate a blocked but visibly continuous entry."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/vision'))
import phase4_optical_tip_v2 as optics
from phase4_plain_read import Datum, Unreadable


class OcclusionTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((200, 180, 3), 'u1')
        self.z = np.full((200, 180), .13, 'f4')
        self.valid = np.ones_like(self.z, bool)
        self.rgb[80:] = [219, 107, 122]
        self.rgb[66:80] = [158, 61, 74]
        self.rgb[:80, 83:102] = [104, 114, 140]

    def expose(self):
        with patch.object(optics, 'datum', return_value=Datum(90, 180, 0, 21, .14)):
            return optics.exposed_sides(self.rgb, self.z, self.valid)

    def test_two_sides_and_metal(self):
        obs = self.expose()
        self.assertTrue(all(n >= 24 for n in obs['sides']))
        self.assertAlmostEqual(obs['front_m'][2], .13)
        self.rgb[:80, 83:102] = 0
        with self.assertRaises(Unreadable):
            self.expose()

    def test_cannot_invent_a_bridge_across_a_slit(self):
        self.rgb[80:88, 89:94] = 0
        with self.assertRaises(Unreadable):
            self.expose()

    def test_requires_depth_on_both_sides(self):
        self.valid[:, :90] = False
        with self.assertRaises(Unreadable):
            self.expose()
        self.valid[:] = True
        self.z[:, :90] += .001
        with self.assertRaises(Unreadable):
            self.expose()


if __name__ == '__main__':
    unittest.main()
