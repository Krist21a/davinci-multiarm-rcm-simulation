"""Only coordinates may affect the initial pixel. No replacement for any subsequent ray."""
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
import phase4_entry_raster as study
from phase4_entry_raster import read,sha


def load_optical():
    spec = spec_from_file_location('inward_under_test',study.WORKER)
    module = module_from_spec(spec)
    api = SimpleNamespace(Vertical=object,transport=None)
    with patch.dict(sys.modules,phase4_vertical_tie_worker=api):
        spec.loader.exec_module(module)
    return module


def sample_grid(decoded,z,k,*,work=False,prior=None,uncut=True):
    a,b = np.array([0.,0.]),np.array([1.,3.])
    boundary = np.rint(np.linspace(a,b,4))
    samples = []
    for x,y in zip(decoded,decoded[1:]):
        f = np.linspace(0,1,5)[:,None]
        samples.append(np.rint(x*(1-f)+y*f))
    return dict(uncut=uncut,boundary=boundary,samples=samples)


class EndpointRaster(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.optical = load_optical()

    def test_forward_selection(self):
        for x in (0.,.01,.4,.5,.55,.85):
            for y in (0.,.3,.5,.6,.8):
                for direction in ([2,1],[0,-3],[-2,1],[2,-1],[-1,-2]):
                    p,d = np.array([x,y])+20,np.asarray(direction)
                    points = np.array([p,p+d,p+2*d])
                    saved = points.copy()
                    chosen = self.optical.forward_pixel(points)
                    self.assertTrue(np.array_equal(points,saved))
                    self.assertLessEqual(np.linalg.norm(chosen-p),np.sqrt(.5))
                    moved = study.validate(dict(line=points.tolist(),chosen=chosen.tolist()))
                    if moved:
                        self.assertGreaterEqual(float((chosen-p)@d),0.)
                        self.assertLess(float((np.rint(p)-p)@d),0.)
        with self.assertRaises(ValueError):
            self.optical.forward_pixel(np.zeros((3,2)))
        with self.assertRaises(ValueError):
            study.validate(dict(line=[[0.,0.],[1.,1.],[2.,2.]],chosen=[1,1]))

    def test_only_first_endpoint_changes(self):
        p = np.array([[10.568,12.087],[8.568,16.087],[6.568,20.087]])
        raw = sample_grid(p,None,None)
        out = self.optical.project_reference(sample_grid,p,None,None,work=False,prior=None)
        np.testing.assert_array_equal(out['boundary'],raw['boundary'])
        np.testing.assert_array_equal(out['samples'][0][0],[10.,12.])
        np.testing.assert_array_equal(raw['samples'][0][0],[11.,12.])
        np.testing.assert_array_equal(out['samples'][0][1:],raw['samples'][0][1:])
        np.testing.assert_array_equal(out['samples'][1],raw['samples'][1])
        for work,prior in ((True,None),(False,0.)):
            with self.assertRaises(ValueError):
                self.optical.project_reference(sample_grid,p,None,None,work=work,prior=prior)
        with self.assertRaises(ValueError):
            self.optical.project_reference(sample_grid,p[:2],None,None,work=False,prior=None)
        raster = self.optical.Raster()
        raster.linspace(0,1,4)
        with self.assertRaises(ValueError):
            raster.rint(np.zeros((3,2)))

    def test_all_recorded_inputs(self):
        folder = study.HOME/study.ID
        plan,lock,scores,r = (read(folder/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(folder/'summary.json'),'b8a96c7587988e4d5cff8ca2ee252077d7f44752483137f266ad8cc836873f4c')
        self.assertEqual(plan['source'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['names'],[list(p) for p in study.NAMES])
        self.assertEqual(plan['controls'],[list(study.control(*p)) for p in study.NAMES])
        self.assertEqual(plan['missing'],[list(p) for p in study.MISSING])
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        for name,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),digest,name)
        self.assertEqual(r,dict(study.summary(scores),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json')))
        self.assertFalse(r['qualification'] or r['authority'] or r['new_families'])
        self.assertTrue(r['passed'])
        for k,v in dict(accepted=96,joint=44,posts=44,missing=4,calls=276,late=0,errors=0,
                        challenges=44,controls=48,false_progress=0,false_intact=[0,0],invalid=0).items():
            self.assertEqual(r[k],v,k)
        slot = study.LATEST.ID+'/probe_3_0'
        self.assertEqual(r['different'],[slot])
        for name,row in scores.items():
            endpoint, = row['observed'][0]['endpoint']
            self.assertEqual(self.optical.forward_pixel(endpoint['line']).tolist(),endpoint['chosen'])
            self.assertEqual(study.validate(endpoint),name==slot)
        self.assertEqual(len(scores[slot]['observed']),1)
        self.assertEqual(scores[slot]['observed'][0]['endpoint'][0]['chosen'],[69.,57.])
        item = deepcopy(scores)
        next(iter(item.values()))['cut']['raw'] = 'UNCUT'
        self.assertFalse(study.summary(item)['passed'])
        item = deepcopy(scores)
        next(iter(item.values()))['uncut'][1]['raw'] = 'BELOW_CERT'
        self.assertFalse(study.summary(item)['passed'])
        item = deepcopy(scores)
        item[slot]['observed'][0]['ms'] = 201.
        self.assertFalse(study.summary(item)['passed'])
        scores[slot]['observed'][0]['endpoint'][0]['chosen'] = [70.,57.]
        with self.assertRaises(ValueError):
            study.summary(scores)


if __name__=='__main__':
    unittest.main()
