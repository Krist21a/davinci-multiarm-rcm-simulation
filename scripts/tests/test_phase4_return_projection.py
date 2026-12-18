"""Keep failed support and all adverse synthetic displacements in the comparison."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_return_projection as exp


class ReturnProjection(unittest.TestCase):
    def test_translated_stations_cannot_fill_a_gap(self):
        a = np.zeros((4,4,3))
        a[:,:,2] = .125
        a[:,2,0] = .012
        a[:2,0] = 0.
        u = np.array([1.,0.,0.])
        b = exp.translated(a,u,.25)
        np.testing.assert_array_equal(b[:2,0],a[:2,0])
        self.assertEqual(a[2,0,0],0.)
        self.assertAlmostEqual(b[2,0,0],.00025)
        self.assertTrue(all(m['action']=='missing' for m in exp.alternatives(a,b,u,u).values()))

    def test_same_mechanical_rehearsal(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'c99ddb4d6ab6925aaf15872a2c1464a94a1b6cdf0385b684bfed5bbf8f374cf4')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        s = exp.read(p/'summary.json')
        rows = exp.read(p/'scores.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['episodes'],s['distinct_material_histories'],s['second_plans'],s['changed']),(8,5,4,0))
        self.assertFalse(s['authority'] or s['qualification'])
        self.assertEqual([s['original'][k]['correct'] for k in exp.MODES],[10,12,12])
        self.assertEqual([s['synthetic'][k]['missed_veto'] for k in exp.MODES],[3,8,8])
        self.assertEqual([s['synthetic'][k]['false_pull'] for k in exp.MODES],[0,5,5])
        for row in rows.values():
            for item in row['entries'].values():
                self.assertEqual([t['mm'] for t in item['tests']],list(exp.SHIFTS))
                for t in item['tests']:
                    measurements = list(t['results'].values())
                    self.assertTrue(all(v['rows']==measurements[0]['rows'] and v['actual']==measurements[0]['actual']
                                        for v in measurements))
