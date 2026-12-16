"""The angular diagnostic must never manufacture another view or rescue a refusal."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('analysis','task','learn','vision')]
import phase4_ray_range_replay as ranges
from phase4_ray_range_replay import base,rays,read,sha,rig


def packet(shape,colour,z):
    return np.full((*shape,3),colour,np.uint8),np.full(shape,z,np.float32)


class AngularSampling(unittest.TestCase):
    def test_rotation_and_pixel_centres(self):
        self.assertEqual(len(base.ANGLES),28)
        self.assertIsNone(base.ANGLES[0])
        self.assertEqual(len(set(map(tuple,base.ANGLES[1:]))),27)
        for settings in base.ANGLES[1:]:
            b = rays.rotation(*settings)
            np.testing.assert_allclose(b.T@b,np.eye(3),atol=1.e-10)
            self.assertAlmostEqual(np.linalg.det(b),1.)
            np.testing.assert_allclose(-b[:2,2]*3*rays.F/b[2,2],settings[1:],atol=1.e-10)
        with self.assertRaises(ValueError):
            rays.rotation(11,0,0)
        b = rays.rotation(10,1,-1)
        u,v = rays.project(b)
        for y,x in [(0,8),(256,255),(511,511)]:
            ray = b.T@np.array([-u[y,x],-v[y,x],rays.F])
            np.testing.assert_allclose(-rays.F*ray[:2]/ray[2],[x-255.5,y-255.5],atol=1.e-9)

    def test_nearest_measurement_and_unfilled_missing_depth(self):
        lens = rays.Map.build(0,0,0)
        wide,narrow = packet(rays.optical.WIDE,35,.22),packet(rays.optical.NARROW,202,.12)
        self.assertEqual(lens.fine.sum(),320*240)
        i = lens.index[256,256]
        narrow[1].flat[i] = 0.
        narrow[0].reshape(-1,3)[i] = [1,2,3]
        rgb,z = lens.sample(wide,narrow)
        self.assertFalse(z[:224].any())
        self.assertFalse(rgb[:,896:].any())
        np.testing.assert_array_equal(rgb[480,640],[1,2,3])
        self.assertEqual(z[480,640],0.)
        self.assertEqual(z[360,479],wide[1][360,479])
        self.assertEqual(z[360,480],np.float32(.12))
        self.assertEqual(z[600,480],np.float32(.22))
        self.assertTrue(np.all(lens.factor==1.))
        narrow[1].flat[i] = np.nan
        with self.assertRaises(ValueError):
            lens.sample(wide,narrow)

    def test_depth_uses_selected_ray_in_rotated_basis(self):
        m = rays.Map.build(4,-1,1)
        for j,i in ((100,40),(277,296)):
            h,w = rays.optical.NARROW if m.fine[j,i] else rays.optical.WIDE
            focal = rays.optical.F1 if m.fine[j,i] else rays.F
            y,x = divmod(int(m.index[j,i]),w)
            direction = [(w*.5-x-.5)/focal,(h*.5-y-.5)/focal,1.]
            self.assertAlmostEqual(m.factor[j,i],(m.basis.T@direction)[2],places=6)

    def test_range_is_uniform_and_never_edits_inputs(self):
        rgb,z = packet((1,5),12,.15)
        z[0] = [0.,.14999,.15,.18,.21]
        old = z.copy()
        for k,far in enumerate(ranges.RANGES):
            view,out = ranges.Limited(None,far).sample((rgb,z),None)
            self.assertIs(view,rgb)
            self.assertEqual(np.count_nonzero(out),k+1)
            np.testing.assert_array_equal(out[:,:k+2],old[:,:k+2])
            np.testing.assert_array_equal(z,old)
        with self.assertRaises(ValueError):
            ranges.Limited(None,.20).sample((rgb,z),None)

    def test_no_continuation_after_first_refusal_or_timeout(self):
        labels = dict(zip(rig.NAMES,['FULL','PARTIAL']*4,strict=True))
        def shot(i,accepted,ms):
            row = dict(epoch=i,tick=5*i+1,reference=i==0,attempt_at_pause=1,retry_cause=None,
                       reason=None,action='UNCUT' if not i else 'BELOW_CERT',s_hat_mm=3.)
            return dict(row=row,accepted=accepted,committed=accepted and i==0,ms=ms,prepare_ms=.2)
        for ok,duration in ((False,10.),(True,200.001)):
            seq = {n:[shot(0,ok,duration)] for n in labels}
            self.assertFalse(base.evaluate(seq,labels)['passed'])
            seq[rig.NAMES[0]].append(shot(1,True,10.))
            with self.assertRaises(ValueError):
                base.evaluate(seq,labels)

    def test_sealed_range_diagnostics_never_reached_endpoint(self):
        for mod in (base,ranges):
            home = ROOT/'validation/task'/mod.ID
            result = read(home/'summary.json')
            self.assertEqual(sha(home/'lock.json'),result['lock'])
            self.assertEqual(sha(home/'scores.json'),result['scores'])
            self.assertEqual(sha(home/'start.json'),read(home/'lock.json')['start'])
            self.assertFalse(result['qualification'])
            rows = read(home/'scores.json')
            if mod==base:
                self.assertEqual(sum(r['refs'] for r in rows),61)
                self.assertEqual(sum(r['below'] for r in rows),0)
                self.assertEqual(result['calls'],285)
                self.assertEqual(result['baseline'],0)
                self.assertFalse(result['eligible'] or result['motion_authority'])
                continue
            self.assertEqual(list(rows),list(map(str,ranges.RANGES)))
            self.assertFalse(result['authority'])
            for far,items in rows.items():
                info = result['ranges'][far]
                self.assertEqual([r['setting'] for r in items],base.ANGLES)
                self.assertEqual(info['counts'],[sum(r['stages'][i]['n'] for r in items) for i in range(5)])
                self.assertEqual(info['calls'],sum(info['counts']))
                self.assertFalse(info['eligible'] or info['late'] or info['counts'][-1])


if __name__=='__main__':
    unittest.main()
