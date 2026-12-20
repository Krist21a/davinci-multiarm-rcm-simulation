"""Both ends, two returns, no row selection and no broad transfer from a repeated history."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_return_sites_audit as audit
from phase4_return_sites_audit import HOME,ROOT,sha,read,eye


def fit(k):
    pts = np.ones((4,4,3))
    return dict(images=[k,'now'],rows=[4,5,7],xyz=pts.tolist(),accepted=True,available=True)


class ReturnSiteTests(unittest.TestCase):
    def test_refit_all_rows_at_both_ends(self):
        ref = dict(measurement=dict(pair=[1,14],action='in_band',rows=[4,5,7]))
        keys = {k:ref for k in eye.guard.BASES}
        with (patch.object(eye.tracking,'validate'),patch.object(eye.tracking,'fingerprint',side_effect=str),
              patch.object(eye,'points',return_value=np.ones((4,2,3))),
              patch.object(eye.rays,'hit',side_effect=[dict(accepted=True,current=[1,1,1])]*5+[None]) as hit):
            v = eye.measure('old','now',ref,keys)
            self.assertEqual(hit.call_count,6)
            self.assertFalse(v['accepted'] or v['available'])
            self.assertEqual([s['row'] for s in v['stations']],[4,5,7])
            with self.assertRaises(Exception):
                eye.measure('now','now',ref,keys)
            ref['measurement']['rows'] = [4,4,5]
            with self.assertRaises(Exception):
                eye.measure('old','now',ref,keys)

    def test_pair_checks_every_endpoint(self):
        def pair(a,b):
            with (patch.object(eye,'measure',side_effect=[a,b]),
                  patch.object(eye.optics.agreement,'agreed',return_value=True)):
                return eye.observed_pair(dict.fromkeys(eye.RETURNS),None,dict.fromkeys(eye.guard.BASES))
        a,b = map(fit,eye.RETURNS)
        self.assertTrue(pair(a,b)['accepted'])
        self.assertFalse(pair(a,dict(b,accepted=False))['accepted'])
        self.assertFalse(pair(a,dict(b,rows=[4,6,7]))['accepted'])
        with self.assertRaises(Exception):
            pair(a,a)
        with self.assertRaises(Exception):
            pair(a,dict(b,images=['b','late']))
        b['xyz'][3][2][0] += .0002
        change = pair(a,b)
        self.assertTrue(change['stable']['stable'])
        self.assertFalse(change['stable']['every'] or change['accepted'])
        self.assertIsNone(eye.current(change,None,None))

    def test_missing_depth_or_inconsistent_inner_contours(self):
        k = eye.PARK
        pair = dict(accepted=True,pair={k:fit(k)})
        direct = dict(points=[[1,1]]*4)
        inner = np.ones((4,2,3))
        with (patch.object(eye,'points',return_value=inner),
              patch.object(eye.optics.agreement,'agreed',return_value=True) as agreement):
            inner[1,1,2] = 0.
            self.assertIsNone(eye.current(pair,direct,{}))
            agreement.assert_not_called()
            inner[1,1,2] = 1.
            self.assertIsNone(eye.current(pair,direct,{k:dict(points=[[1,3]]*4)}))
            agreement.return_value = False
            self.assertIsNone(eye.current(pair,direct,{k:direct}))

    def test_reproduce_locked_controls(self):
        p = HOME/audit.ID
        plan = read(p/'start.json')
        self.assertEqual(sha(p/'summary.json'),'24d73aeb087a4f1fd6a1f99091c9318eee6048b8c09a0e2b25d0683a4d9b30a4')
        summary = read(p/'summary.json')
        self.assertEqual(summary['scores'],sha(p/'scores.json'))
        self.assertEqual(summary['lock'],sha(p/'lock.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        for name,digest in plan['inputs'].items():
            self.assertEqual(sha(ROOT/name),digest)
        rows = read(p/'scores.json')
        s = audit.summarize(rows,plan['slots'])
        self.assertEqual(s,{k:summary[k] for k in s})
        self.assertTrue(s['screen'])
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        self.assertEqual([s['groups'][k]['local'] for k in
                         ('target','ordinary','post','excursion','returned','stationary','fixture')],[7,0,0,1,0,5,0])
        self.assertEqual(s['groups']['target']['histories'],4)
        self.assertEqual(s['groups']['excursion']['joint'],0)
        self.assertEqual(s['groups']['fixture']['wide'],20)
        for key in ('joint','tick','peak'):
            bad = deepcopy(rows)
            row = next(iter(bad[audit.run.ID]['probe_2_0'].values()))
            if key=='joint':
                row['joint'] = True
            elif key=='tick':
                row['tick'] += 1
            else:
                row['readings'][eye.PARK]['peak'] = .121
            with self.assertRaises(Exception):
                audit.summarize(bad,plan['slots'])


if __name__=='__main__':
    unittest.main()
