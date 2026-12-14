"""Independent analytic checks for the continuous chart and unique ray ownership."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_native_pixels as pixels
import phase4_native_pixel_check as check
from phase4_plain_read import Datum,Unreadable


def raster(axis,shape):
    y,x = np.indices(shape)
    # Oracle uses an inverse matrix on the full sensor, no bounding box.
    c,s = np.cos(axis.angle),np.sin(axis.angle)
    transform = np.linalg.inv(np.array([[c,s],[s,-c]]))
    u,d = (transform@np.stack([x-axis.x,y-axis.y]).reshape(2,-1)).reshape(2,*shape)
    return u,d


def scene(angle=.504,seed=312,slope=-.2):
    axis = Datum(480.2,540.4,angle,54.,.133)
    shape = (750,960)
    u,d = raster(axis,shape)
    end = 70+slope*(u+6.5)
    image = np.zeros((*shape,3),np.uint8)
    image[(d>=0)&(d<end)] = [220,108,122]
    image[(d>=end)&(d<end+30)] = [158,62,75]
    clean = 133-.05*d+.003*(u+6.5)
    z = ((clean+np.random.default_rng(seed).normal(0,.5,shape))/1000).astype('<f4')
    return axis,image,z,np.ones_like(z,bool)


class NativePixels(unittest.TestCase):
    def test_training_receipt_and_refusals(self):
        path = ROOT/'validation/task/phase4_native_pixels_v1/report.json'
        self.assertEqual(check.sha(path),'b78ece429dfa9de3d676332b2503dc42d303b459912469c2ed9d0c02d11ed8d2')
        doc = check.read(path)
        self.assertEqual(doc['spec'],check.sha(check.SPEC))
        self.assertEqual(doc['source'],check.sha(Path(check.__file__)))
        self.assertEqual(doc['sensor'],check.sha(Path(pixels.__file__)))
        self.assertEqual(doc['previous'],check.sha(check.PREVIOUS))
        self.assertEqual(doc['training'],check.sha(check.HOME/'train-summary.json'))
        self.assertTrue(doc['posthoc'] and not doc['qualification'] and not doc['online'])
        self.assertEqual((doc['episodes'],doc['reviews']),(384,1920))
        self.assertEqual(doc['native_pixels'],dict(regions=1920,samples=7762516,within_duplicate=0,shared=0))
        self.assertEqual(tuple(doc['methods']),check.METHODS)
        for variant,results in doc['methods'].items():
            expected = [384]*4+[384 if variant=='projected' else 383]
            self.assertEqual([results['shots'][k]['available'] for k in check.SHOTS],expected)
            self.assertEqual([b['guide_m'] for b in results['bands']],check.BANDS)
            for b in results['bands']:
                for label in ('FULL','PARTIAL'):
                    self.assertEqual(b[label]['raw_abs_mm']['n'],48)
            for k in check.SHOTS[1:-1]:
                self.assertEqual(results['matched'][k]['per_exposure_mm']['n'],192)
        refusal, = doc['refusals']
        self.assertEqual((refusal['key'],refusal['shot']),('family_013/probe_3_0','009_review'))
        self.assertFalse(refusal['methods']['normalized']['bound'])
        self.assertLess(refusal['methods']['normalized']['difference_mm'],-.45)
        self.assertAlmostEqual(refusal['methods']['projected']['difference_mm'],-.30762554)

    def test_complete_and_unique_even_after_rotation(self):
        shape = 860,910
        for angle in (0.,.104,.504,np.pi/4,1.59,2.18,-.47):
            for x,y in [(430.15,435.37),(429.32,436.25)]:
                axis = Datum(x,y,angle,54.,.133)
                u,d = raster(axis,shape)
                both = []
                for side,left in zip(pixels.strips(axis,shape),[-22.5,-6.5],strict=True):
                    expected = np.flatnonzero((u>=left)&(u<left+16)&(d>=-.5)&(d<360.5))
                    ids = side.indices(shape[1])
                    np.testing.assert_array_equal(ids,expected)
                    np.testing.assert_allclose(side.u,u.ravel()[ids],atol=1e-12)
                    np.testing.assert_allclose(side.d,d.ravel()[ids],atol=1e-12)
                    self.assertEqual(np.unique(side.column).size,16)
                    both.extend(ids)
                self.assertEqual(len(set(both)),len(both))

    def test_half_open_and_clipping(self):
        a,b = pixels.strips(Datum(431.5,435.5,0.,54.,.133),(900,900))
        self.assertEqual(a.u.min(),-22.5)
        self.assertLess(a.u.max(),-6.5)
        self.assertEqual(b.u.min(),-6.5)
        self.assertEqual(len(a.u),16*361)
        for bad in (Datum(1,401,0.,54.,.133),Datum(405,2,0.,54.,.133),
                    Datum(401,401,np.nan,54.,.133)):
            with self.assertRaises(Unreadable):
                pixels.strips(bad,(900,900))

    def test_opposite_depth_is_not_consumed(self):
        axis,image,z,mask = scene()
        left,right = pixels.strips(axis,z.shape)
        expected = pixels.extract(left,image,z,mask)
        z[right.y,right.x] = np.nan
        mask[right.y,right.x] = False
        image[right.y,right.x] = 0
        observed = pixels.extract(left,image,z,mask)
        for key in expected:
            np.testing.assert_array_equal(expected[key],observed[key])
        with self.assertRaises(Unreadable):
            pixels.extract(right,image,z,mask)

    def test_reject_missing_or_degenerate_support(self):
        axis,image,z,mask = scene()
        left,right = pixels.strips(axis,z.shape)
        region = pixels.extract(left,image,z,mask)
        with self.assertRaises(Unreadable):
            pixels.bank(axis,dict(region,lateral=np.zeros_like(region['lateral'])),'projected')
        for missing in (left.d>62,(left.d>19)&(left.d<40),left.d>-1):
            valid = mask.copy()
            valid[left.y[missing],left.x[missing]] = False
            with self.assertRaises(Unreadable):
                pixels.extract(left,image,z,valid)
        with self.assertRaises(Unreadable):
            pixels.extract(left,image,np.full_like(z,np.nan),mask)

    def test_slanted_lip_and_known_linear_depth(self):
        for angle,slope in [(.37,-.22),(.504,0.),(.59,.18)]:
            axis,image,z,mask = scene(angle,111,slope)
            parts = [pixels.extract(s,image,z,mask) for s in pixels.strips(axis,z.shape)]
            for variant in pixels.VARIANTS:
                for item in pixels.measure(axis,parts,variant)['banks']:
                    self.assertAlmostEqual(item['lip_px'],70,delta=1.5)
                    self.assertAlmostEqual(item['tip_depth_mm'],129.5,delta=.25)

    def test_no_disagreement_waiver(self):
        def measure(x,y):
            return dict(z=.133,x=1104.,y=1160.,angle=.504,banks=[dict(length_mm=n) for n in [x,y]])
        ref = measure(11.1,11.1)
        self.assertIsNone(pixels.progress(ref))
        self.assertEqual(len(pixels.progress(measure(4.,4.1),ref)),2)
        for x,y in [(4.,3.6),(4.5,3.99),(11.5,11.5)]:
            with self.assertRaises(Unreadable):
                pixels.progress(measure(x,y),ref)
        with self.assertRaises(Unreadable):
            pixels.progress(measure(4.,4.),dict(ref,x=1150.))

    def test_repeated_depth_of_same_plane(self):
        estimates = {v:[] for v in pixels.VARIANTS}
        support = None
        for seed in range(100,112):
            axis,image,z,mask = scene(seed=seed)
            parts = [pixels.extract(s,image,z,mask) for s in pixels.strips(axis,z.shape)]
            if support is None:
                support = [r['ids'] for r in parts]
            for observed,expected in zip(parts,support,strict=True):
                np.testing.assert_array_equal(observed['ids'],expected)
            for variant in pixels.VARIANTS:
                observed = pixels.measure(axis,parts,variant)['banks']
                estimates[variant].append([r['tip_depth_mm'] for r in observed])
        for samples in estimates.values():
            # Fixed surface at u = -6.5, d = 70 has known z = 129.5 mm.
            np.testing.assert_allclose(np.mean(samples,axis=0),129.5,atol=.12)
            self.assertTrue(np.all((np.std(samples,axis=0)>.01)&(np.std(samples,axis=0)<.10)))

    def test_report_keeps_invalid_frames_and_raw_disagreement(self):
        def pair(a,b):
            return dict(x=0.,y=0.,angle=.5,z=.133,banks=[dict(length_mm=n) for n in (a,b)])
        base = pair(11.,11.)
        bad = check.diagnostic(pair(4.,3.6),base,False)
        self.assertEqual(bad['reason'],'progress disagreement')
        self.assertLess(bad['difference_mm'],-.45)
        good = check.diagnostic(pair(4.,4.1),base,False)
        missing = check.diagnostic(pair(4.,4.),None,False)
        result = check.terminal([good,bad,missing,dict(bound=False,reason='surface support')])
        self.assertEqual((result['n'],result['available']),(4,1))
        self.assertEqual(result['raw_mean_length_mm']['n'],3)
        self.assertEqual(result['raw_signed_mm']['n'],2)
        self.assertGreater(result['raw_abs_mm']['max_abs'],.45)
        self.assertEqual(check.terminal([missing])['raw_signed_mm'],dict(n=0))


if __name__=='__main__':
    unittest.main()
