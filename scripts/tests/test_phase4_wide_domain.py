"""A feature-domain experiment cannot change the original depth or create a continuation."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_domain as study
from phase4_wide_domain import edge,read,sha


class OpticalDomain(unittest.TestCase):
    def test_feature_mask_never_changes_geometry(self):
        z = np.full((512,512),.13,np.float32)
        z[105,113] = 0.
        z[72,54] = .134
        z[0,0] = .17
        z[70,72] = .1325
        original = z.copy()
        mask = edge.edges(z)
        self.assertEqual(int(mask.sum()),13)
        result = edge.input_depth(z)
        self.assertFalse(result.flags.writeable)
        self.assertFalse(np.shares_memory(result,z))
        np.testing.assert_array_equal(original,z)
        np.testing.assert_array_equal(result[~mask],z[~mask])
        self.assertFalse(result[mask].any())
        self.assertTrue(result[70,72]>0.)
        for bad in (z.astype(float),np.zeros_like(z),z[:-1],z-.24,z+np.nan):
            with self.assertRaises(ValueError):
                edge.input_depth(bad)

    def test_missing_second_and_duplicates(self):
        rgb = np.zeros((512,512,3),np.uint8)
        z = np.full((512,512),.14,np.float32)
        first = rgb,z
        def forbidden(*args):
            self.fail('worker received a missing or duplicate pair')
        self.assertIsNone(study.process(forbidden,[first])['observations'])
        with self.assertRaises(ValueError):
            study.process(forbidden,[first,first])
        with self.assertRaises(ValueError):
            study.process(forbidden,[])

    def test_no_cross_sequence_credit(self):
        ref = dict(ms=10.,status='UNCUT',reason='intact_bilateral')
        pixels = dict(aperture=10,near=1,far=5,missing=4,input_missing=7,
                      tile_missing=.1,input_tile_missing=.2)
        post = dict(ms=20.,status='BELOW_CERT',reason=None,interval=[2.5,3.5],
                    mm=3.,heat=[.1]*3,visible=[True]*3,valid=[True]*6,pixels=pixels)
        self.assertTrue(study.grade([ref,post],3)['joint'])
        for a,b in ((dict(ref,status='UNKNOWN'),post),(ref,dict(post,ms=200.01)),
                    (ref,dict(post,status='UNKNOWN')),(ref,dict(post,interval=[2.,2.9])),
                    (ref,dict(post,mm=3.9))):
            self.assertFalse(study.grade([a,b],3)['joint'])
        with self.assertRaises(ValueError):
            study.grade([ref,dict(post,pixels=dict(pixels,missing=3))],3)

    def test_sealed_cohorts(self):
        path = study.HOME/study.ID
        plan,lock,report,rows = (read(path/(k+'.json')) for k in ('start','lock','summary','scores'))
        self.assertEqual(lock['start'],sha(path/'start.json'))
        self.assertEqual(report['lock'],sha(path/'lock.json'))
        self.assertEqual(report['scores'],sha(path/'scores.json'))
        self.assertEqual(plan['train'],sha(study.D2))
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in study.summarize(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertEqual(report['matched'],22)
        self.assertEqual(report['missing'],1)
        self.assertFalse(report['qualification'] or report['authority'] or report['new_families'])
        broken = deepcopy(rows)
        broken['train'].pop()
        with self.assertRaises(ValueError):
            study.summarize(broken)
        broken = deepcopy(rows)
        broken['live']['phase4_first_review_v2']['probe_0_0']['matched'] = 1
        with self.assertRaises(ValueError):
            study.summarize(broken)
        self.assertEqual(sha(path/'summary.json'),
                         'fdac29c92af453f145e455f132cdda68b021e36c22bae72d2afe82da1c858124')
        self.assertEqual(report['train3']['native']['n'],76)
        self.assertEqual(report['train3']['labeled_total'],report['train3']['labeled_missing'])
        self.assertEqual(report['train3']['native']['accurate'],76)
        self.assertEqual(report['live3']['native']['depth']['missing'],0)
        self.assertEqual(report['live3']['native']['visible'],0)
        self.assertEqual(report['live3']['edge']['visible'],7)
        self.assertEqual(report['live3']['edge']['reasons']['flush_or_foreground_veto'],7)
        self.assertEqual(report['all_pairs'],[])


if __name__=='__main__':
    unittest.main()
