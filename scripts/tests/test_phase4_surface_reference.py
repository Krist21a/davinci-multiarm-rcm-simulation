"""Exercise the reference-only optical estimate and its sealed rejection controls."""
from copy import deepcopy
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_surface_reference as experiment
from phase4_surface_reference import read,sha,HOME,SLOTS,GROUPS,MISSING
import phase4_wide_window as window


# Keep the CPU-only suite independent of the archived inference environment.
class Optical:
    def observe_read(self,obj,rgb,z,start):
        return self.optics.slit_reader.read_geometry(self.decoded,z,None,work=False,prior=None)


def module():
    spec = spec_from_file_location('estimate_under_test',experiment.WORKER)
    api = SimpleNamespace(Canonical=Optical,transport=SimpleNamespace(window=window))
    worker = module_from_spec(spec)
    with patch.dict(sys.modules,phase4_reference_canonical_worker=api):
        spec.loader.exec_module(worker)
    return worker


class SurfaceReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.impl = module()

    def setUp(self):
        self.rgb = np.full((7,7,3),137,dtype='u1')
        self.z = np.full((7,7),.124,dtype='<f4')
        self.mask = np.zeros((7,7),dtype='u1')
        self.z[3,3] = .1227

    def test_no_interpolation_across_gap(self):
        for value in (0.,.1225,.126,.2):
            z = self.z.copy()
            z[3,4] = value
            self.assertEqual(self.impl.estimate(self.rgb,z,self.mask)[3,3],z[3,3])
        for y,x,label in ((3,3,1),(3,3,2),(3,3,3),(2,2,1),(3,4,4),(4,3,5)):
            mask = self.mask.copy()
            mask[y,x] = label
            self.assertEqual(self.impl.estimate(self.rgb,self.z,mask)[3,3],self.z[3,3])
        rgb = self.rgb.copy()
        rgb[2,3,1] += 1
        np.testing.assert_array_equal(self.impl.estimate(rgb,self.z,self.mask),self.z)
        for value in (0.,.126,.2):
            self.z[3,3] = value
            self.assertEqual(self.impl.estimate(self.rgb,self.z,self.mask)[3,3],self.z[3,3])
        self.z[2,2] = np.nan
        with self.assertRaises(ValueError):
            self.impl.estimate(self.rgb,self.z,self.mask)

    def test_single_sided_bound(self):
        for nearby in (.1228,.124):
            self.z[4,3] = nearby
            self.z.flags.writeable = False
            out = self.impl.estimate(self.rgb,self.z,self.mask)
            self.assertTrue(np.all(out>=self.z))
            self.assertEqual(np.count_nonzero(out!=self.z),1)
            self.assertLessEqual(out[3,3],self.z[4,3])
            self.assertLessEqual(float(out[3,3])-float(self.z[3,3]),.0005)
            self.z.flags.writeable = True
        z = np.random.default_rng(9).uniform(.121,.123,(7,7)).astype('<f4')
        out = self.impl.estimate(self.rgb,z,self.mask)
        self.assertTrue(np.all((out>=z)&((out.astype(float)-z)<=.0005)))
        np.testing.assert_array_equal(out[[0,-1]],z[[0,-1]])
        np.testing.assert_array_equal(out[:,[0,-1]],z[:,[0,-1]])

    def test_one_geometry_call_only_on_initial_reference(self):
        rgb = np.full((512,512,3),129,dtype='u1')
        rays = window.Rays(np.frombuffer(rgb.tobytes(),np.uint8).reshape(rgb.shape))
        z = np.full((512,512),.124,dtype='<f4')
        z[120,102] = .1229
        z[44,30] = .1229
        original = z.copy()
        seen = []
        def geometry(decoded,depth,k,*,work,prior):
            seen.append(depth)
            return depth
        reader = SimpleNamespace(read_geometry=geometry)
        w = self.impl.Surface()
        w.optics = SimpleNamespace(slit_reader=reader)
        offset = np.array([64,80])
        w.decoded = (None,None,None,offset,offset,np.zeros((128,128),dtype='u1'),None,None)
        for ref,far in ((False,.20),(False,.30),(True,.20),(True,.30)):
            obj = dict(reference=ref,K=[1280,960,window.FOCAL,far])
            out = w.observe_read(obj,rays,z,None)
            self.assertIs(reader.read_geometry,geometry)
            if ref and far==.30:
                self.assertGreater(out[120,102],z[120,102])
                self.assertEqual(out[44,30],z[44,30])
            else:
                self.assertIs(out,z)
        self.assertEqual(len(seen),4)
        np.testing.assert_array_equal(z,original)
        offset[1] = 385
        with self.assertRaises(ValueError):
            w.observe_read(obj,rays,z,None)
        self.assertIs(reader.read_geometry,geometry)

    def test_full_denominators(self):
        rows = {}
        for k,n in experiment.NAMES:
            first = dict(accepted=True,raw='UNCUT',timely=True,ms=20.)
            post = dict(accepted=True,raw='BELOW_CERT',timely=True,ms=18.,mm=3.,accurate=True,interval=[2.7,3.3])
            control = dict(accepted=None,raw='UNKNOWN',timely=True,ms=14.)
            cut = None if (k,n) in MISSING else dict(digest='checked',raw='UNKNOWN',timely=True,ms=10.,valid=True)
            rows[k+'/'+n] = dict(observed=[first] if cut is None else [first,post],
                                 uncut=[first,control],old_cut=cut,cut=deepcopy(cut))
        self.assertTrue(experiment.summary(rows)['passed'])
        key = next(iter(rows))
        for role,idx,change in [('cut',None,dict(raw='UNCUT')),('cut',None,dict(valid=False)),
                                ('uncut',1,dict(raw='BELOW_CERT')),('observed',1,dict(ms=200.01)),
                                ('observed',1,dict(interval=[3.01,3.31])),('observed',1,dict(mm=3.81))]:
            bad = deepcopy(rows)
            seq = bad[key][role]
            (seq if idx is None else seq[idx]).update(change)
            self.assertFalse(experiment.summary(bad)['passed'])
        del rows[key]
        with self.assertRaises(ValueError):
            experiment.summary(rows)

    def test_real_inputs_never_substituted(self):
        folder = HOME/experiment.ID
        proof,lock,scores,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'90c5ce07441641b57c54ffebb73a612d3324b48643a1917c1a0662d89b0a4a28')
        self.assertEqual(sha(folder/'lock.json'),'9b2fb47ccde8553825db110af2d4943ed09107897f359cc25d71a9a9b1791686')
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        self.assertEqual(set(lock),{'start','predictions'})
        self.assertEqual(report,dict(experiment.summary(scores),scores=sha(folder/'scores.json'),
                                     lock=sha(folder/'lock.json')))
        self.assertEqual(proof['trace'],sha(experiment.SOURCE/'summary.json'))
        self.assertEqual(proof['previous'],sha(experiment.BASE/'summary.json'))
        for k,v in proof['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(proof['names'],[list(k) for k in experiment.NAMES])
        self.assertEqual(proof['controls'],[list(experiment.control(*k)) for k in experiment.NAMES])
        self.assertEqual(proof['missing'],[list(k) for k in MISSING])
        self.assertTrue(report['passed'])
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        self.assertEqual([report[k] for k in ('accepted','joint','controls','challenges','calls','late')],
                         [80,37,40,37,231,0])
        for k,n in experiment.NAMES:
            record = scores[k+'/'+n]
            old = read(HOME/k/'audit/scores.json')[n]
            self.assertTrue(record['observed'][0]['accepted'])
            if (k,n) in MISSING:
                self.assertIsNone(record['cut'])
                self.assertFalse(old['bite'] or old['second'])
                self.assertEqual(len(record['observed']),1)
            else:
                self.assertTrue(old['bite']['exact_three'])
                self.assertEqual(old['second']['prefix'],3)
                self.assertEqual(record['cut']['raw'],'UNKNOWN')
                self.assertEqual(record['old_cut']['raw'],'UNKNOWN')
        refusal = scores[GROUPS[-1]+'/'+SLOTS[-1]]
        self.assertFalse(refusal['observed'][0]['matched'])
        self.assertEqual(refusal['observed'][0]['reason'],'intact_bilateral')


if __name__=='__main__':
    unittest.main()
