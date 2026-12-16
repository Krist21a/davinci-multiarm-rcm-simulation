"""Closed first-stage reserve, shutter isolation and immutable decision evidence."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('task','analysis','vision','learn')]
import run_phase4_first_stage as baseline
import run_phase4_first_stage_v2 as followup
from run_phase4_first_stage import HOME,SLOTS,read,sha
import phase4_first_reserve as control
import phase4_first_stage_audit as original
import phase4_first_stage_audit_v2 as audit
import phase4_first_once_replay as replay


class FirstReserve(unittest.TestCase):
    def test_reserve_keeps_ray_and_length(self):
        v = np.array([0.,1.,0.])
        origin = np.zeros(3)
        for forward in (.0018,.00204,.00218,.00236):
            target = np.array([.00009,forward,0.])
            start,end,loss = control.segment(origin,v,target,.003)
            a,b,shortened = control.reserve(origin,v,target,.003)
            np.testing.assert_allclose(b-a,end-start,rtol=0.,atol=1.e-15)
            margin = min(.1,1000.*np.linalg.norm(start+.001*v),.15-loss)
            self.assertAlmostEqual(1000.*np.linalg.norm(start-a),margin)
            self.assertAlmostEqual(loss+margin,shortened)
            self.assertGreaterEqual(a@v,-.001-1.e-12)
            self.assertLessEqual(shortened,.15)
        for distance,cap in ((.0021,.002),(-.002,.003),(.0026,.003)):
            with self.assertRaises(ValueError):
                control.reserve(origin,v,distance*v,cap)

    def test_no_extra_motion_after_refusal(self):
        q = np.zeros(6)
        move = dict(accepted=True,closed=True,q=q.tolist())
        self.assertFalse(original.motions([move]*4,[q]*4,q,False))
        self.assertTrue(original.motions([move]*5,[q]*4,q,True))
        for moves in ([move]*5,[dict(move,closed=False)],[dict(move,accepted=False),move],
                      [dict(move,q=(q+.001).tolist())]):
            with self.assertRaises(ValueError):
                original.motions(moves,[q]*4,q,False)

    def test_lens_is_bound_to_each_call_and_released(self):
        lens = audit.lens
        obs = {}
        log = dict(observations=obs,restored=True,returned=True)
        for i,k in enumerate(control.ORDER,1):
            session = dict(initial=lens.NORMAL if i==1 else lens.WORK,
                           final=lens.NORMAL if i==lens.SHOTS else lens.WORK,
                           seconds=dict.fromkeys(lens.CLOCKS,.01))
            obs[k] = dict(lens=session,shutter=dict(serial=i,before=lens.WORK,
                                                    during=lens.WORK,after=lens.WORK))
        audit.receipts(log)
        partial = dict(log,observations=dict(list(obs.items())[:6]))
        audit.receipts(dict(partial,returned=False))
        for invalid in (partial,dict(log,restored=False),dict(partial,returned=False,restored=False)):
            with self.assertRaises(ValueError):
                audit.receipts(invalid)
        for key,item,field,value in (('near','shutter','serial',4),('park','lens','final',lens.WORK),
                                     ('stage','shutter','during',lens.NORMAL),
                                     ('confirm','lens','initial',lens.NORMAL)):
            saved = obs[key][item][field]
            obs[key][item][field] = value
            with self.assertRaises(ValueError):
                audit.receipts(log)
            obs[key][item][field] = saved


class FirstEvidence(unittest.TestCase):
    def sources(self,items):
        for key,digest in items.items():
            self.assertEqual(sha(ROOT/key),digest,key)

    def archive(self,trial,scorer):
        folder = HOME/trial.ID
        batch = read(folder/'registration.json')
        summary = read(folder/'audit/summary.json')
        records = read(folder/'audit/scores.json')
        self.assertEqual(list(records),SLOTS)
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(batch['closed_stage'],read(trial.SPEC))
        self.assertEqual(sha(folder/'registration.json'),read(folder/'lock.json')['registration.json'])
        self.assertEqual(sha(folder/'registration.json'),summary['start'])
        self.assertEqual(sha(folder/'lock.json'),summary['lock'])
        self.assertEqual(sha(folder/'audit/scores.json'),summary['scores'])
        self.assertEqual(sha(Path(scorer.__file__)),summary['audit'])
        self.sources(batch['acquisition_sources'])
        for key,value in scorer.summarize(records).items():
            self.assertEqual(summary[key],value,key)
        for key in ('closures','open_checks','cut_authority','advance_authority','qualification'):
            self.assertFalse(summary[key],key)
        return summary,records

    def test_rejected_exposures_remain_terminal(self):
        summary,records = self.archive(baseline,original)
        self.assertEqual((summary['completed'],summary['accurate'],summary['timely']),(1,23,24))
        self.assertFalse(summary['passed'])
        for k,stage in zip(SLOTS[1:],('verify','confirm','adjusted'),strict=True):
            obs = records[k]['observations']
            self.assertEqual(list(obs)[-1],stage)
            self.assertFalse(obs[stage]['accepted'])
            reason = 'tip mismatch' if stage=='adjusted' else 'late or missing observation'
            self.assertEqual(obs[stage]['reason'],reason)

    def test_reader_comparison_includes_failures(self):
        folder = HOME/replay.ID
        plan,records,summary = (read(folder/(f+'.json')) for f in ('start','scores','summary'))
        self.sources(plan['sources'])
        self.assertEqual(sha(folder/'start.json'),summary['start'])
        self.assertEqual(sha(folder/'scores.json'),summary['scores'])
        self.assertEqual(plan['prior'],sha(HOME/baseline.ID/'audit/summary.json'))
        self.assertEqual(read(followup.SPEC)['equivalence'],sha(folder/'summary.json'))
        self.assertTrue(summary['duplicate_rejected'] and summary['reset_verified'])
        for key,value in replay.summarize(records,plan).items():
            self.assertEqual(summary[key],value,key)
        self.assertEqual((summary['matched'],summary['near'],summary['refused']),(26,9,3))
        self.assertTrue(summary['passed'])
        records[SLOTS[-1]]['adjusted']['same_decision'] = False
        self.assertFalse(replay.summarize(records,plan)['passed'])

    def test_post_adjustment_must_reach_six_and_only_six(self):
        summary,records = self.archive(followup,audit)
        self.assertEqual(summary['original_audit'],sha(Path(original.__file__)))
        self.assertEqual(summary['restored'],4)
        self.assertEqual(summary['lock'],'8f4e0ce807d2772d381063d44e4842c2e4af82ea0af54065aeabd97acc72eaa1')
        self.assertEqual((summary['completed'],summary['shots'],summary['projected']),(4,36,8))
        self.assertTrue(summary['passed'])
        for run in records.values():
            self.assertEqual(list(run['observations']),list(control.ORDER))
            for tag in control.ADJUSTED:
                projection = run['observations'][tag]['prediction']
                self.assertEqual(projection['closed_mm'],0.)
                self.assertLessEqual(projection['held_travel_mm'],3.)
                self.assertGreater(projection['room_mm'],0.)
                self.assertTrue(projection['exact_three'] and projection['intact'])
                self.assertFalse(projection['off_centre'])
        last = records[SLOTS[-1]]['observations']['settled']['prediction']
        for key,bad in (('exact_three',False),('off_centre',1),('held_travel_mm',3.00001),('room_mm',0.)):
            saved = last[key]
            last[key] = bad
            self.assertFalse(audit.summarize(records)['passed'],key)
            last[key] = saved


if __name__=='__main__':
    unittest.main()
