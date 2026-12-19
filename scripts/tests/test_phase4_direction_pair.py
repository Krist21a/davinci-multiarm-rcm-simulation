"""Actuator limits, paired protocols and causal shadow checks for opposite return directions."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_direction_comparison as comparison
from phase4_direction_comparison import exp,audit,vision,read,sha,HOME

CFG = read(exp.SPEC)


class Directions(unittest.TestCase):
    def test_matching_prepared_states_and_closed_budget(self):
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(sha(HOME/exp.earlier.ID/'summary.json'),CFG['exploration'])
        self.assertEqual(sha(HOME/exp.parent_run.ID/'field/summary.json'),CFG['previous'])
        self.assertFalse(CFG['authority'] or CFG['qualification'])
        for a,b in zip(CFG['orders']['high'],CFG['orders']['low'],strict=True):
            self.assertEqual(a[:2],b[:2])
        for arm,peak in [('high',.25),('low',-.05)]:
            exp.configure(arm)
            for i,order in enumerate(exp.live.ORDERS):
                traj = list(exp.live.trajectory(order))
                self.assertEqual(len(traj),14)
                self.assertTrue(all(side==1 and step[0]==0. for side,step in traj))
                goals = [-1000.*step[1] for _,step in traj]
                self.assertLessEqual(np.max(abs(np.diff([0.,*goals]))),.05+1.e-12)
                self.assertAlmostEqual(goals[5],peak)
                np.testing.assert_allclose(goals[9:],[.15 if i%2 else .1]*5)
                rec = dict(complete=True,events=[dict(start=354+j*2,index=side,target_m=step,
                           readback=True) for j,(side,step) in enumerate(traj)])
                self.assertEqual(audit.commands(rec,order)['readbacks'],14)
                rec['events'][-1]['target_m'][1] += .000001
                with self.assertRaises(ValueError):
                    audit.commands(rec,order)
            with self.assertRaises(ValueError):
                list(exp.live.trajectory([4]*14))

    def test_pending_confirmation_cannot_be_reused(self):
        def estimate(a):
            return dict.fromkeys(vision.interval.SOURCES,a)
        def run(*samples):
            stream = [([str(i)+'hd',str(i)+'wide'],estimate(v)) for i,v in enumerate(samples)]
            return vision.causal(stream,CFG['radii'],CFG['limits_mm'])
        result = run(.25,.07,.07,.07)
        self.assertEqual(result[:2],run(.25,.07))
        self.assertEqual([x['label'] for x in result],['inward','quiet','quiet','unresolved'])
        self.assertTrue(result[2]['stationary'])
        self.assertFalse(result[2]['repeat']['authority'])
        self.assertIsNone(result[3]['repeat'])
        for sequence in ((-.05,.07,.07),(.25,.07,.09),(.25,.07,None)):
            self.assertEqual(run(*sequence)[-1]['label'],'unresolved')
        with self.assertRaises(ValueError):
            vision.causal([(['a','b'],estimate(.25)),(['a','c'],estimate(.07))],
                          CFG['radii'],CFG['limits_mm'])

    def test_reference_and_signed_envelope(self):
        for x in (-.14,-.1,0.,.07,.1,.16,None):
            for older in (.25,.0,None):
                prev = None if older is None else dict.fromkeys(vision.interval.SOURCES,older)
                now = dict.fromkeys(vision.interval.SOURCES,x)
                args = (prev,now,CFG['radii'],CFG['limits_mm'])
                expected = exp.earlier.classify(*args)
                seen = vision.signed(*args)
                self.assertEqual(seen['label'],expected['shadow'])
                self.assertEqual(seen['added'],expected['changed'])
                self.assertFalse(seen['authority'])

    def test_child_rebinds_both_directions(self):
        for arm in comparison.ARMS:
            exp.configure('high' if arm=='low' else 'low')
            label = 'phase4_direction_'+arm+'_v1'
            fake = dict(stage=label,binding=dict(approach=arm,field_protocol=CFG))
            def launch(out,lua,port,jobs):
                self.assertEqual(out.name,label)
                self.assertEqual(lua.parent,out)
                self.assertEqual(list(exp.live.ORDERS[0]),CFG['orders'][arm][0])
                return label
            actual = exp.read
            with patch.object(exp,'read',side_effect=lambda p:fake if p.name=='registration.json' else actual(p)), \
                    patch.object(exp.live,'worker',launch):
                self.assertEqual(exp.worker(arm,24780,[]),label)


    def test_first_approach_contrast_insufficient(self):
        p = HOME/comparison.ID
        summary = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'ed2ef4ff37b9c8e7443c528a2d5ed88b71378546f280426d44f4383526190064')
        rows = read(p/'scores.json')
        self.assertEqual(summary,dict(comparison.summarize(rows),start=sha(p/'start.json'),
                                      scores=sha(p/'scores.json')))
        self.assertEqual((summary['origins'],summary['states'],summary['matched']),(3,4,4))
        self.assertEqual((summary['contrasts'],summary['both_local'],summary['new_quiet']),(0,2,4))
        self.assertFalse(summary['useful'] or summary['false_new'])
        for arm,pin in read(p/'start.json')['inputs'].items():
            exp.configure(arm)
            q = HOME/exp.ID/'field'
            report = read(q/'summary.json')
            self.assertEqual(sha(q/'summary.json'),pin)
            pairs = read(q/'scores.json')
            self.assertEqual(sha(q/'scores.json'),report['scores'])
            self.assertEqual(sha(q.parent/'lock.json'),report['physical'])
            self.assertEqual(read(q/'start.json')['program'],sha(Path(audit.__file__)))
            self.assertTrue(all(report[k]==v for k,v in audit.summarize(pairs).items()))
        changed = deepcopy(rows)
        changed['probe_1_0']['paths']['high']['readings'][-1]['label'] = 'quiet'
        with self.assertRaises(ValueError):
            comparison.summarize(changed)


if __name__=='__main__':
    unittest.main()
