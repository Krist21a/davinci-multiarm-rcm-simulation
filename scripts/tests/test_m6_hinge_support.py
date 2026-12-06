from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/s) for s in ('vision','learn')]
from m6_hinge_support import contact_chords


class OutboardSupport(unittest.TestCase):
    def test_marker_alone_cannot_be_used_as_a_material_contact(self):
        path = ROOT/'validation/task/m5_v4_hinge_closed_loop_v3/nominal/001_work.npz'
        with np.load(path) as a:
            f = SimpleNamespace(**{k:a[k] for k in ('rgb','depth','far','focal')})
        rows = [7,8,9,10,11]
        self.assertGreaterEqual(len(contact_chords(f, rows)), 3)
        green = (f.rgb[:,:,0]==0)&(f.rgb[:,:,2]==0)&(f.rgb[:,:,1]>=40)
        # The exact same green pixels and terminal print remain, but green is
        # now a foreground occluder, not depth-adjacent to the pink material.
        f.depth[green] *= .5
        self.assertEqual(contact_chords(f, rows), {})
