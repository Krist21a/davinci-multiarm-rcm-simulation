"""Compare exactly the same material rows and preserve the provenance of missing results."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_outer_identity as study
from phase4_outer_identity import HOME,ROOT,read,sha


class OuterIdentity(unittest.TestCase):
    def test_distinguish_row_choice(self):
        a = {4:.23,6:.30,7:.05}
        b = {5:.01,6:-.01,7:0.}
        item = study.separate(a,b)
        self.assertEqual(item['rows'],[6,7])
        self.assertAlmostEqual(item['gap_mm'],.23)
        self.assertAlmostEqual(item['shared_mm'],.18)
        self.assertAlmostEqual(item['selection_mm'],.05)
        swapped = study.separate(b,a)
        for k in ('gap_mm','shared_mm','selection_mm'):
            self.assertAlmostEqual(item[k],-swapped[k])
        x = study.separate({4:0.,5:.2,6:.3},{5:.2,6:.3,7:.5})
        self.assertAlmostEqual(x['shared_mm'],0.)
        self.assertNotEqual(x['selection_mm'],0.)
        with self.assertRaises(ValueError):
            study.separate({6:.1,7:.2},b)
        with self.assertRaises(ValueError):
            study.separate({3:.1,6:.1,7:.2},b)

    def test_displacement_and_width_can_disagree(self):
        points = np.zeros((2,4,2,3))
        points[:,:,1,0] = 10.
        points[1,:,0,0] = .1
        sample = dict(row=6,gap_mm=.5,near_mm=[.1,.6],change_mm=[.25,.1],
                      outer_mm=[[.1,0.,0.],[.1,.5,0.]])
        result = study.errors(dict(shared=[sample]),points)[0]
        np.testing.assert_allclose(result['outer_error_mm'],[0.,.5])
        np.testing.assert_allclose(result['width_error_mm'],[.15,0.],atol=1.e-12)
        self.assertAlmostEqual(result['actual_change_mm'],.1)

    def test_missing_not_a_decision(self):
        z = study.stats([dict(available=False,image='one',geometry='state')])
        self.assertEqual(z['available'],0)
        self.assertEqual(z['n'],1)
        self.assertIsNone(z['original_gap_mm'])
        self.assertFalse(z['methods']['surface']['correct'])

    def test_sealed_scores(self):
        p = HOME/study.ID
        params,rows,report = [read(p/(k+'.json')) for k in ('start','scores','summary')]
        self.assertEqual(sha(p/'summary.json'),'2a923119314007d5c892976b6cd04ab0cc3dafb3469d0960aa7826db36071f60')
        self.assertEqual(params['parents'],study.PINS)
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        self.assertTrue(all(sha(ROOT/key)==digest for key,digest in params['inputs'].items()))
        self.assertEqual(dict(study.summarize(rows,params),lock=sha(p/'lock.json'),
                              scores=sha(p/'scores.json')),report)
        self.assertEqual((report['views']['n'],report['unique']['available']),(46,30))
        self.assertEqual(report['unique']['methods']['tracked']['false_quiet'],2)
        self.assertFalse(report['authority'] or report['qualification'])
        for key in ('tick','image','shared_mm','rows'):
            bad = deepcopy(rows)
            q = bad[study.still.ID][study.SLOTS[0]]
            if key=='tick':
                q[1]['tick'] += 1
            elif key=='image':
                q[1]['image'] = q[0]['image']
            else:
                q[0]['split'][key] = 0.
            with self.assertRaises(ValueError):
                study.summarize(bad,params)

    def test_sources(self):
        for k,pin in study.PINS.items():
            folder = HOME/k
            self.assertEqual(sha(folder/'summary.json'),pin)
            self.assertEqual(read(folder/'summary.json')['scores'],sha(folder/'scores.json'))


if __name__=='__main__':
    unittest.main()
