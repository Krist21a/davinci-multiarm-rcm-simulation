"""Native rays use one camera basis for both frozen readers and retain every refusal."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import phase4_hold_rays as study
from phase4_hold_rays import camera,read,sha
import phase4_wide_roll as old


class RayScreen(unittest.TestCase):
    def test_original_mapping_is_reproduced(self):
        for angle in old.ANGLES:
            rays = camera.Rays.build([angle,0,0])
            basis,v,u = old.mapping(angle)
            np.testing.assert_array_equal(rays.basis,basis)
            np.testing.assert_array_equal(rays.index,v*1280+u)
            self.assertTrue((rays.factor==1).all())
        for setting in ([2,1,0],[0,-3,0],[1,0,0]):
            with self.assertRaises(ValueError):
                camera.Rays.build(setting)

    def test_range_is_rotated_and_invalid_pixels_are_not_filled(self):
        rgb = np.random.default_rng(10).integers(0,256,(960,1280,3),dtype=np.uint8)
        z = np.full((960,1280),.18,dtype=np.float32)
        z[::7] = 0.
        for setting in ([0,0,0],[0,-2,2],[0,2,1]):
            rays = camera.Rays.build(setting)
            self.assertAlmostEqual(np.linalg.det(rays.basis),1.)
            np.testing.assert_allclose(rays.basis.T@rays.basis,np.eye(3),atol=1.e-12)
            color,depth = rays.crop((rgb,z))
            v,u = np.divmod(rays.index,1280)
            np.testing.assert_array_equal(color,rgb[v,u])
            np.testing.assert_array_equal(depth==0,z[v,u]==0)
            for y,x in ((0,0),(1,130),(250,251),(511,511)):
                axial = np.array([(639.5-u[y,x])/camera.F,(479.5-v[y,x])/camera.F,1.])
                expected = z[v[y,x],u[y,x]]*(axial@rays.basis)[2]
                self.assertAlmostEqual(depth[y,x],expected,places=7)
            if setting==[0,0,0]:
                np.testing.assert_array_equal(color,rgb[camera.CROP])
                np.testing.assert_array_equal(depth,z[camera.CROP])
        z[480,640] = np.nan
        with self.assertRaises(ValueError):
            camera.Rays.build([0,0,0]).crop((rgb,z))

    def test_two_readers_must_pass_the_same_setting(self):
        folder = ROOT/'validation/task'/study.ID
        start,lock,scores,summary = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(sha(folder/'lock.json'),summary['lock'])
        self.assertEqual(sha(folder/'scores.json'),summary['scores'])
        self.assertEqual(len(lock['files']),12)
        for name,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(start['settings'],camera.ANGLES)
        self.assertEqual(len(set(map(tuple,camera.ANGLES))),55)
        self.assertEqual(dict(study.summarize(scores),scores=summary['scores'],lock=summary['lock']),summary)
        self.assertEqual((summary['hold_calls'],summary['read_calls'],summary['best_near']),(1540,486,0))
        self.assertEqual(summary['best_read']['refs'],6)
        self.assertFalse(summary['both'] or summary['hold_eligible'] or summary['read_eligible'])
        scores[0]['hold']['passed'] = scores[1]['read']['passed'] = True
        self.assertEqual(study.summarize(scores)['both'],[])
        scores[0]['read']['passed'] = True
        self.assertEqual(study.summarize(scores)['both'],[[0,0,0]])
        with self.assertRaises(ValueError):
            study.summarize(scores[1:])


if __name__=='__main__':
    unittest.main()
