"""Check the sealed replays, current surface response and refusal on missing metal."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_closed_sections_replay as study
from phase4_closed_sections_replay import camera, prior, read, sha

measure = camera.original.sensor
HOME = ROOT/'validation/task'/study.ID


class ClosedEvidence(unittest.TestCase):
    def test_start_and_calibration_chain(self):
        start = read(HOME/'start.json')
        self.assertEqual(start['sources'],study.sources())
        self.assertEqual(start['protocol'],read(study.SPEC))
        self.assertEqual(start['previous'],read(study.FAILED/'start.json'))
        self.assertEqual(start['previous']['previous'],read(study.surface.fit.FAILED/'start.json'))
        self.assertEqual(read(prior.HOME/'start.json'),prior.fit.registration())
        fit = read(prior.HOME/'fit.json')
        self.assertEqual(fit['inputs'],read(study.surface.HOME/'fit.json')['inputs'])
        self.assertEqual(list(fit['inputs']),['fit_0','fit_1'])
        errors = np.array(list(fit['held_out_mm'].values()))
        self.assertEqual(errors.shape,(2,8))
        self.assertLess(errors.max(),.05)
        self.assertEqual(camera.original.calibration()['profile'],prior.camera.calibration())
        with patch.object(camera.original,'PIN','0'*64), self.assertRaises(ValueError):
            camera.original.calibration()

    def test_all_attempts_keep_the_full_denominator(self):
        for home,pin,total in [
                (study.surface.fit.FAILED,'c152099d83837ba0dcfb7d0b58a6c6631a4fc1a3f73bea07b8f42979e6a1864a',(118,17,20)),
                (study.FAILED,'91578c1a12cda6e4a99c9622d36ae48fa29695ec4a899840d523173c8fe68309',(120,120,120)),
                (HOME,'ccb909c1d1099dc47f2a6b1f4129d408622815d65cd32c0e96a233f8a6736e7b',(128,128,128))]:
            self.assertEqual(sha(home/'summary.json'),pin)
            result = read(home/'summary.json')
            self.assertEqual(result['lock'],sha(home/'lock.json'))
            self.assertEqual(read(home/'lock.json')['start'],sha(home/'start.json'))
            self.assertEqual(result['scores'],sha(home/'scores.json'))
            self.assertTrue(result['posthoc'])
            self.assertFalse(result['online'] or result['closure_authority'] or result['qualification'])
            self.assertEqual(result['new_families'],0)
            rows = read(home/'scores.json')
            self.assertEqual(list(rows),[prior.off,*prior.PILOTS])
            for name,items in rows.items():
                expected = 64 if name==prior.off else 32
                self.assertEqual(prior.summary(items,expected),result['groups'][name])
            counts = tuple(sum(g['errors'][k]['within'] for g in result['groups'].values())
                           for k in ('tip','target','vector'))
            self.assertEqual(counts,total)
            self.assertEqual(result['passed'],home==HOME)
            self.assertEqual(result['digests'],total[0])

    def test_measured_support_and_limits(self):
        groups = read(HOME/'scores.json')
        rows = sum(groups.values(),[])
        keys = {(name,x['slot'],x['key']) for name,items in groups.items() for x in items}
        self.assertEqual(len(keys),128)
        self.assertEqual(sorted(x['hidden'] for x in rows if x['hidden']),[11,12])
        for x in rows:
            self.assertTrue(x['correct'] and x['bound'] and x['ms']<=200.)
            self.assertTrue(x['hidden']==0 or 6<=x['hidden']<=16)
            self.assertTrue(x['samples']>=720 and x['surface']>=500)
            self.assertTrue(x['depth_check_mm']<=.25 and max(x['rms'][:2])<.60 and x['rms'][2]<.22)
            self.assertTrue(all(0.<=x[k+'_mm']<.05 for k in ('tip','target','vector')))

    def test_borderline_late_and_refused_are_not_successes(self):
        row = dict(correct=True,ms=200.,rough_mm=.1,tip_mm=.01,target_mm=.05,vector_mm=.01)
        result = prior.summary([row,dict(row,ms=200.01),dict(correct=False,ms=1.)],3)
        self.assertEqual(result['correct'],1)
        self.assertEqual(result['errors']['target']['within'],0)
        self.assertEqual(result['errors']['vector']['within'],1)
        self.assertFalse(any(x['passed'] for x in result['errors'].values()))


class ClosedContour(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((100,130,3),np.uint8)
        self.z = np.full((100,130),.13,np.float32)
        self.valid = np.ones((100,130),bool)
        self.inputs = self.rgb,self.z,self.valid
        self.rows = np.zeros((72,5))
        self.rows[:,0] = 100.-.5*np.arange(72)
        self.rows[6:11,0] += 3.5
        self.rows[:,2] = 95.-np.arange(72)
        self.x = (self.rows[:,0]-.5).astype(int)
        self.y = self.rows[:,2].astype(int)

    def skin(self,lo,hi):
        self.rgb[self.y[lo:hi],self.x[lo:hi]] = [220,105,126]

    def test_notch_requires_visible_skin_and_valid_depth(self):
        self.assertFalse(camera.clipped(self.inputs,self.rows).any())
        self.skin(4,15)
        np.testing.assert_array_equal(np.flatnonzero(camera.clipped(self.inputs,self.rows)),np.arange(4,15))
        self.valid[self.y[5],self.x[5]] = False
        with self.assertRaises(ValueError):
            camera.clipped(self.inputs,self.rows)
        self.valid.fill(True)
        self.z[self.y[7],self.x[7]] = np.nan
        with self.assertRaises(ValueError):
            camera.clipped(self.inputs,self.rows)

    def test_skin_must_be_contiguous_and_local(self):
        self.skin(6,11)
        with self.assertRaises(ValueError):
            camera.clipped(self.inputs,self.rows)
        self.skin(1,21)
        with self.assertRaises(ValueError):
            camera.clipped(self.inputs,self.rows)

    def test_metal_evidence_cannot_be_replaced_by_calibration(self):
        sections = np.zeros((88,5))
        sections[:,0] = 50.5
        sections[:,2] = 95.-np.arange(88)
        sections[:,3] = 135.
        profile = camera.original.calibration()['profile']
        for n,complete in [(10,39),(40,19)]:
            sections[:,4] = n
            sections[:,1] = sections[:,0]+n
            sections[2+complete:,1] += 1.
            with patch.object(camera.contour,'sections',return_value=sections), \
                    patch.object(camera.contour,'features',side_effect=AssertionError), \
                    self.assertRaises(ValueError):
                camera.tool(self.inputs,None,[0.,0.,.135],profile)


class MaterialSurface(unittest.TestCase):
    def setUp(self):
        self.ref = SimpleNamespace(x=1202.,y=531.,angle=.4537,depth=.1394)
        self.geom = camera.original.calibration()
        mount = self.geom['rim']['blade']['flanks']['mount']
        self.pivot = np.array(mount['pivot_m'])
        self.far = measure.intersect(measure.ray(self.ref,mount['centre_px']),self.pivot,mount['radius_m'])
        self.axes = measure.direction(self.ref,self.far,mount,self.geom['bearing'])

    def plane(self,shift):
        n = self.axes[2]
        y,x = np.ogrid[:700,:1450]
        denominator = (959.5-x)/measure.FOCAL*n[0]+(719.5-y)/measure.FOCAL*n[1]+n[2]
        depth = ((self.far@n+.001*(shift-.28))/denominator).astype(np.float32)
        return np.full((*depth.shape,3),[220,105,126],np.uint8),depth,np.ones_like(depth,bool)

    def read_height(self,inputs):
        return measure.surface(inputs,self.ref,self.far,self.axes,.045,-7.3,.28)

    def test_height_follows_current_surface(self):
        np.testing.assert_allclose(self.axes@self.axes.T,np.eye(3),atol=1.e-6)
        np.testing.assert_allclose(self.axes.T@self.geom['bearing'],measure.unit(self.far-self.pivot),atol=1.e-6)
        for shift in (.08,-.13):
            height,n = self.read_height(self.plane(shift))
            self.assertAlmostEqual(height,shift,delta=.0001)
            self.assertGreaterEqual(n,500)

    def test_no_visible_face_or_valid_range_abstains(self):
        for i in (0,2):
            inputs = self.plane(0.)
            inputs[i].fill(0)
            with self.assertRaises(ValueError):
                self.read_height(inputs)

    def test_no_target_after_last_cut_or_from_supplied_station(self):
        for prefix in (9,True,3.0,2):
            with self.assertRaises(ValueError):
                measure.design(prefix)
        closed = dict(jaw='closed',chart={},landmark={'prefix':3})
        for obs,geom in [(closed,dict(self.geom,station=3)),(dict(closed,jaw='open'),self.geom),
                         (dict(closed,landmark=None),self.geom)]:
            with self.assertRaises(ValueError):
                measure.observe(None,obs,geom)


if __name__=='__main__':
    unittest.main()
