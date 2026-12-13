"""The fixture moves as one rigid body, never independently of its grasp sites."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_tilt_screen_v2 as rig


class MountTest(unittest.TestCase):
    def test_mount_preserves_shape_and_moves_grips_in_material_frame(self):
        g = rig.base.load(rig.pilot.base.GEOMETRY)
        before = deepcopy(g)

        def basis(geometry):
            u,v = (np.array(geometry[k]) for k in ('u','v'))
            return np.stack((u,v,np.cross(u,v)))

        def material(geometry):
            points = np.stack(list(geometry['grasp_points'].values()))
            return (points-np.array(geometry['sheet_origin']))@basis(geometry).T

        for angle, delta in rig.base.load(rig.SPEC)['mounts']:
            p = rig.first.tilt(rig.shift(g,delta),angle)
            axis = basis(p)
            np.testing.assert_allclose(axis@axis.T,np.eye(3),rtol=0,atol=1e-12)
            np.testing.assert_allclose(material(p),material(g),rtol=0,atol=1e-12)
            np.testing.assert_allclose(axis[0],g['u'],rtol=0,atol=1e-12)
            center = np.array(g['sheet_origin'])+.0065*basis(g)[1]
            target = np.array(p['sheet_origin'])+.0065*axis[1]
            np.testing.assert_allclose(target-center,delta*.001*basis(g)[2],rtol=0,atol=1e-12)
            self.assertAlmostEqual(np.rad2deg(np.arcsin(axis[1]@basis(g)[2])),angle,places=9)
        self.assertEqual(g,before)

    def test_forecasts_clear_original_limits(self):
        for a,d in rig.base.load(rig.SPEC)['mounts']:
            poses = rig.forecast(rig.base.load(rig.pilot.base.GEOMETRY),a,d)
            self.assertEqual(np.shape(poses),(2,6))
            self.assertLessEqual(np.max(np.abs(np.array(poses)[:,:2])),2.8)
        with self.assertRaises(ValueError):
            rig.forecast(rig.base.load(rig.pilot.base.GEOMETRY),-9,0)


if __name__=='__main__':
    unittest.main()
