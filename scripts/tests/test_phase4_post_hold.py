"""Validate the pre/post denominator, optical evidence and exact HD material coordinates."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_post_hold as study
from phase4_post_hold import HOME,read,sha


def verified(test,module,pin):
    folder = HOME/module.ID
    start,lock,rows,report = [read(folder/(name+'.json')) for name in ('start','lock','scores','summary')]
    test.assertEqual(sha(folder/'summary.json'),pin)
    test.assertEqual(lock['start'],sha(folder/'start.json'))
    test.assertEqual(report,dict(module.summarize(rows),lock=sha(folder/'lock.json'),scores=sha(folder/'scores.json')))
    test.assertEqual(start['model'],study.frozen.CHECKPOINT_SHA256)
    for path,digest in start['sources'].items():
        test.assertEqual(sha(ROOT/path),digest,path)
    test.assertEqual(start['names'],study.NAMES)
    test.assertEqual(start['missing'],[k for k in study.NAMES if 'post' not in rows[k].get('optical',rows[k])])
    test.assertEqual((report['calls'],report['missing_post']),(72,4))
    test.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
    for role,n in [('absent',16),('lost',12)]:
        test.assertEqual(report[role]['actions'],{'missing':n})
    return rows,report


class PostHoldTest(unittest.TestCase):
    def test_width_on_selected_rows(self):
        nodes = np.zeros((14,24,3))
        nodes[:,22,0] = .021
        after = nodes.copy()
        after[[4,5,7],22,0] -= .00025
        after[[6,8,10],22,0] += .00025
        result = dict(rows=[4,5,7],pair=[1,22],ref_mm=[21.]*3,cur_mm=[20.75]*3,
                      action='would_pull',e_out_mm=.25,MAD_out_mm=0.)
        verdict = study.grade(result,nodes,after)
        self.assertTrue(verdict['agrees'])
        self.assertAlmostEqual(verdict['width_deficit_mm'],.25)
        self.assertFalse(study.grade(result,after,nodes)['agrees'])
        for kw in (dict(rows=[4,6,8]),dict(rows=[4,5,5]),dict(pair=[9,14]),dict(rows=[4,5]),
                   dict(action='in_band'),dict(e_out_mm=.251)):
            with self.assertRaises(ValueError):
                study.grade(dict(result,**kw),nodes,after)
        for value in (-.12,.12):
            self.assertEqual(study.action(value,.15),'in_band')
        self.assertEqual(study.action(.2,.150001),'dispersion')

    def test_review(self):
        rows,r = verified(self,study,'132bf6cf4b5418220dbfd8ee3ec60a8c73bf3eac43270cc0dad52a368f4761e9')
        self.assertFalse(r['passed'])
        for role,n in [('reference',16),('post',12),('uncut',16)]:
            self.assertEqual(r[role]['actions'],{'missing':n})
            for record in rows.values():
                if role in record:
                    self.assertEqual(record[role]['by_column'],[2,4,4,0])
                    self.assertIsNone(record[role]['physical'])
        bad = deepcopy(rows)
        del bad[study.NAMES[0]]['post']
        with self.assertRaises(ValueError):
            study.summarize(bad)
        bad = deepcopy(rows)
        pair = bad[study.NAMES[0]]['uncut']['ids']
        pair[1] = pair[0]
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
