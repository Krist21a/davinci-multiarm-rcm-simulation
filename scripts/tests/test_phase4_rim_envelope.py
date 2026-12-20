"""Optical vetoes, occupancy, displacement and complete reuse accounting for the return screen."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_flank_stability_audit as ja
import phase4_flank_ribbon_audit as jb
import phase4_shared_rim_audit as jc
import phase4_rigid_rim_audit as jd
import phase4_native_rim_audit as je
import phase4_rim_envelope_audit as jf
from phase4_flank_stability_audit import HOME,ROOT,sha,read,SLOTS,CANDIDATE,NEXT

STUDIES = (
    (ja,'1da4937fee0fca01cdb5a3fcb67a80c1c95e69e9ead7c12de7a16ea2ccbd4884'),
    (jb,'9d89987014b951822950a10529736ffb5aae3de7fa12f9f46fa9af14930e6457'),
    (jc,'d230ab9423817de72a876f04576b9fe9a044d0ee691c6c92977b2ffb24c6d720'),
    (jd,'5bdd354f51927e11efeb1314f9632338e5a8b9e5682ae680555b556b3e471ae3'),
    (je,'d5c7763b89716236998bdab32a4f0c2dbd77baeb8f207ed80d6ba1f01ec4ae2b'),
    (jf,'4ab583588c2d877b13fe052cb809da680fea688f337ad8abf020146054714095'),
)


def target(module):
    return read(HOME/module.ID/'scores.json')[CANDIDATE][SLOTS[2]][NEXT]


class EnvelopeTests(unittest.TestCase):
    def test_registration_and_complete_replay(self):
        for module,pin in STUDIES:
            with self.subTest(module=module.ID):
                p = HOME/module.ID
                spec = read(p/'start.json')
                r = read(p/'summary.json')
                self.assertEqual(pin,sha(p/'summary.json'))
                self.assertEqual(spec['slots'],ja.schedule())
                self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
                self.assertEqual(r['lock'],sha(p/'lock.json'))
                self.assertEqual(r['scores'],sha(p/'scores.json'))
                for path,digest in spec['inputs'].items():
                    self.assertEqual(digest,sha(ROOT/path))
                calculated = module.summarize(read(p/'scores.json'))
                self.assertEqual(r,dict(calculated,lock=r['lock'],scores=r['scores']))
                self.assertEqual(r['screen'],module is jf)
                self.assertFalse(r['authority'] or r['qualification'] or r['independent_trials'])
                self.assertEqual([g['n'] for g in r['groups'].values()],[24,8,24,20,2])
                self.assertEqual(r['groups']['candidate']['histories'],1)

    def test_normal_requires_shared_rows_and_two_columns_per_side(self):
        a = target(ja)
        t = a['comparisons'][0]['tiles']
        self.assertTrue(ja.eye.evaluate(t)['tests']['normal'])
        t['right'] = [x for x in t['right'] if x['column']<5 or x['row']<6]
        self.assertFalse(ja.eye.evaluate(t)['tests']['normal'])

    def test_different_shutter_and_changed_depth_fail_closed(self):
        a,b = target(jf),target(ja)
        self.assertTrue(jf.eye.verify(a,b))
        for key in ('images','depth'):
            bad = deepcopy(b)
            if key=='images':
                bad['images'][0] = bad['images'][1]
            else:
                bad['comparisons'][0]['tiles']['left'][0]['mm'][0] = .5
            with self.assertRaises((ValueError,AssertionError,RuntimeError)):
                jf.eye.verify(a,bad)

    def test_one_excessive_displacement_vetoes_both_interfaces(self):
        r = target(jf)
        m = r['levels']['outer']['right'][1]['distances']
        self.assertAlmostEqual(r['votes']['projected_mm']['outer']['right'][1],
                               (1.+m['peak'])*r['pitch']/r['scale'])
        m['peak'] = 3.
        self.assertFalse(jf.eye.evaluate(r['levels'],r['scale'],r['pitch'])['stable'])

    def test_ambiguous_cell_and_obscured_endpoint_have_no_segment(self):
        c = np.ones((2,2),bool)
        for a in (np.array([[0,2],[2,0]]),np.array([[0,2],[0,1]])):
            self.assertEqual(len(jd.eye.segments(a,c,(0,2))),0)
        a = np.array([[0,2],[0,2]])
        self.assertEqual(len(jd.eye.segments(a,c,(0,2))),1)
        c[0,0] = False
        self.assertEqual(len(jd.eye.segments(a,c,(0,2))),0)

    def test_cross_fit_preserves_lengths_and_inverse(self):
        x = np.array([[0.,1.],[1.,7.],[2.,1.]])
        origin = np.array([57.,91.])
        pose = [.81,-1.5,.053]
        y = jd.eye.transform(x,origin,pose)
        np.testing.assert_allclose(jd.eye.transform(y,origin,pose,True),x,atol=1.e-12)
        np.testing.assert_allclose(np.linalg.norm(y-y[0],axis=1),np.linalg.norm(x-x[0],axis=1),atol=1.e-12)

    def test_occupancy_excludes_metal_and_diagonal_matches(self):
        x = np.zeros((6,6),int)
        y = x.copy()
        x[3,3] = y[4,4] = 2
        ok = np.ones_like(x,bool)
        def measure():
            return je.eye.occupancy(np.array([[3.,2.5]]),x,y,ok,ok,np.zeros(2),[0.,0.,0.],False)
        self.assertEqual(measure()['unmatched'],1)
        y[4,3] = 2
        self.assertEqual(measure()['unmatched'],0)
        ok[4,3] = False
        self.assertEqual(measure()['unmatched'],1)

    def test_stationary_is_necessary_and_surface_alone_is_insufficient(self):
        scores = read(HOME/jf.ID/'scores.json')
        r = jf.summarize(scores)['groups']['paired_challenge']
        self.assertEqual(r['adverse'],11)
        self.assertEqual(r['metrics']['surface']['false_loaded'],6)
        self.assertEqual(r['metrics']['joint'],dict(positive=4,false_loaded=0,false_relative=0))
        for k in ('local','wide','stationary'):
            changed = deepcopy(scores)
            changed[CANDIDATE][SLOTS[2]][NEXT]['witness'][k] = False
            self.assertFalse(jf.summarize(changed)['screen'])


if __name__=='__main__':
    unittest.main()
