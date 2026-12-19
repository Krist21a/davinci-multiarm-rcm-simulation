"""Test sensitivity to approach direction at one endpoint without granting motion."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_reversal_comparison as comparison
from phase4_reversal_comparison import exp,audit,HOME,sha,read

lab = exp.study


class Reversal(unittest.TestCase):
    def test_selected_from_mechanical_replay(self):
        q = HOME/lab.ID
        self.assertEqual(sha(q/'summary.json'),read(exp.SPEC)['selection'])
        s = read(q/'summary.json')
        cases = read(q/'scores.json')
        self.assertEqual(s,dict(lab.summarize(cases),scores=sha(q/'scores.json'),lock=sha(q/'lock.json')))
        self.assertEqual((s['selected'],s['reproduced'],s['origins']),(4,12,3))
        self.assertEqual([s['by_peak'][str(i)]['distinct'] for i in lab.PEAKS],[0,3,3])
        self.assertFalse(s['authority'] or s['qualification'])
        altered = deepcopy(cases)
        altered['probe_0_0']['profiles']['out4']['frames']['382']['park']['full']['mm'] = .09
        with self.assertRaises(ValueError):
            lab.summarize(altered)
        for path,digest in read(q/'start.json')['inputs'].items():
            self.assertEqual(sha(exp.ROOT/path),digest)

    def test_motion_bound_to_mechanical_trial(self):
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        for d,arm in [('in','high'),('out','low')]:
            exp.configure(arm)
            for order in exp.live.ORDERS:
                self.assertEqual(list(order),[4*x for x in lab.order(4,d)])
                trajectory = list(exp.live.trajectory(order))
                self.assertEqual(trajectory[5][1],[0.,-.0002 if arm=='high' else .0002])
                self.assertEqual(trajectory[-1][1],[0.,-.0001])
                self.assertTrue(all(i==1 for i,q in trajectory))
                self.assertEqual(max(abs(x) for x in order),4)
                self.assertLessEqual(sum(abs(x) for x in order),48)
        for bad in ((2,'in'),(4,'skip')):
            with self.assertRaises(ValueError):
                lab.order(*bad)


    def test_real_crossings_and_still_confirmation(self):
        root = HOME/comparison.ID
        rows = read(root/'scores.json')
        self.assertEqual(sha(root/'summary.json'),'002a23aceeab2be27c3b2f1091742967264dd373db0d0df5b8c0dbfc567c4a97')
        report = read(root/'summary.json')
        self.assertEqual(report,dict(comparison.summarize(rows),start=sha(root/'start.json'),
                                    scores=sha(root/'scores.json')))
        self.assertEqual((report['contrasts'],report['actual_inward'],report['actual_quiet']),(8,8,8))
        self.assertEqual((report['new_quiet'],report['false_new'],report['direct_false']),(8,0,8))
        self.assertEqual((report['origins'],report['unique_endpoint_states'],report['added_pairs']),(3,12,4))
        self.assertTrue(report['useful'])
        self.assertFalse(report['qualification'] or report['authority'] or report['full_cuts'])
        for row in rows.values():
            a,b = row['paths'].values()
            self.assertTrue(all(row['same'].values()))
            self.assertEqual(a['readings'][-1]['repeat']['label'],'quiet')
            for v in b['readings'][-2:]:
                self.assertEqual((v['truth'],v['label']),('inward','unresolved'))
        bad = deepcopy(rows)
        path = bad['probe_1_0']['paths']['high']['readings']
        path[-1]['images'] = path[-2]['images']
        with self.assertRaises(ValueError):
            comparison.summarize(bad)
        for arm,pin in read(root/'start.json')['inputs'].items():
            exp.configure(arm)
            q = HOME/exp.ID/'field'
            s = read(q/'summary.json')
            self.assertEqual(sha(q/'summary.json'),pin)
            self.assertEqual(sha(q/'scores.json'),s['scores'])
            self.assertEqual(sha(q.parent/'lock.json'),s['physical'])
            self.assertEqual(sha(Path(audit.__file__)),read(q/'start.json')['confirmation'])
            self.assertTrue(all(s[k]==v for k,v in audit.summarize(read(q/'scores.json')).items()))
            self.assertEqual((s['simulation_steps'],s['verified_cuts'],s['off_axis']),(1532,8,0))


if __name__=='__main__':
    unittest.main()
