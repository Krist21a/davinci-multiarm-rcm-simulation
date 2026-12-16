"""Frozen shot binding and no false success from a missing channel."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('analysis','task','learn','vision')]
import phase4_triplet_score as score
from phase4_triplet_read import SCHEDULE, Diagnostic, host, fsm, witness, old, rig, read, sha


def shot(key, mm=0.):
    obs = dict(digest=key*64,bound=True,jaw='open' if mm is None else 'closed',span_mm=None)
    if mm is not None:
        span = 11.*(1.-mm/13.)
        obs.update(far_m=[0.,0.,.14],front_m=[0.,0.,.14-.001*span],angle=.45,span_mm=span)
    return dict(ms=12.,late=False,result=obs)


def initial():
    stream = witness.WorkHistory()
    stream.observe('entry',0,0.,'1'*64,shot('1'))
    pair = stream.consume(0,.1,'2'*64,'3'*64)
    return stream, pair


def after_bite():
    s,_ = initial()
    s.observe('check',0,.2,'4'*64,shot('4'))
    s.observe('open',0,.3,'5'*64,shot('5',None))
    s.observe('post',1,.4,'6'*64,shot('6',3.1))
    s.observe('park',1,.5,'7'*64,shot('7',2.9))
    return s


class Triplets(unittest.TestCase):
    def test_locked_triplets_cannot_promote_a_missing_reference(self):
        folder = ROOT/'validation/task'/rig.ID
        result = read(folder/'summary.json')
        for key in ('scores','lock','audit'):
            self.assertEqual(result[key],sha(folder/(key+'.json')))
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        stats = score.summarize(read(folder/'scores.json'))
        self.assertEqual(stats,{k:result[k] for k in stats})
        self.assertEqual(stats['wide_actions'],{'UNKNOWN':8})
        self.assertEqual(stats['wide_reasons'],{'no_aperture':8})
        self.assertEqual(stats['steps'],5376)
        self.assertTrue(stats['work_and_narrow'])
        self.assertFalse(stats['passed'] or stats['authority'])

    def test_history_and_symmetric_conflict(self):
        self.assertEqual([k for _,_,k in SCHEDULE],old.original.ORDER)
        self.assertEqual([n for role,n,_ in SCHEDULE if role=='review'],list(range(5)))
        self.assertEqual(len(rig.NAMES),8)
        s = after_bite()
        pair = s.consume(1,.6,'8'*64,'9'*64)
        self.assertAlmostEqual(pair.post.mm,3.1)
        self.assertAlmostEqual(pair.parked.mm,2.9)
        self.assertFalse(pair.conflict(3.))
        for v in (2.25,3.75,None,True,float('nan')):
            self.assertTrue(pair.conflict(v))
        with self.assertRaises(fsm.Stop):
            s.consume(1,.7,'a'*64,'b'*64)

    def test_mismatched_pair_blocks_future_reads(self):
        for n,t,w,r in [(0,.6,'8','9'),(True,.6,'8','9'),(1,.5,'8','9'),(1,.6,'3','9'),
                        (1,.6,'8','7'),(1,.6,'8','8'),(1,.6,'8','g')]:
            s = after_bite()
            with self.subTest(n=n,t=t,w=w,r=r),self.assertRaises(fsm.Stop):
                s.consume(n,t,w*64,r*64)
            with self.assertRaises(fsm.Stop):
                s.consume(1,.65,'a'*64,'b'*64)

    def test_missing_post_and_open_reject(self):
        for kind,n,mm in [('post',1,3.),('park',1,3.),('open',0,2.),('entry',0,0.)]:
            s,_ = initial()
            with self.subTest(kind=kind),self.assertRaises(fsm.Stop):
                s.observe(kind,n,.2,'4'*64,shot('4',mm))
            self.assertEqual(s.phase,'stopped')
        s,_ = initial()
        s.observe('open',0,.2,'4'*64,shot('4',None))
        with self.assertRaises(fsm.Stop):
            s.observe('park',1,.3,'5'*64,shot('5',3.))

    def test_refused_wide_cannot_be_reopened_by_narrow(self):
        class Pipe:
            def request(self,request):
                self.requested = request
                return dict(committed=False)
        pipe = Pipe()
        dry = Diagnostic(pipe,{},None)
        with patch.object(host,'wide_read',return_value=dict(action='UNKNOWN')) as call:
            row = dry.review(1,0,(),dict(cam_R=[],cam_t=[]),None,(),{})
            self.assertFalse(row['accepted'])
            self.assertEqual(pipe.requested,dict(commit=False,state='READ',tick=1))
            self.assertFalse(dry.review(6,1,(),{},None,(),{})['invoked'])
            call.assert_called_once()

    def test_residual_bridge_remains_a_refusal(self):
        partial = (8,8,9)
        obs = dict(bound=True,head='partial',decision='UNKNOWN',candidate=False)
        self.assertTrue(score.narrow_ok(obs,partial))
        for change in (dict(head='unknown'),dict(bound=False),dict(candidate=True),dict(decision='BELOW')):
            self.assertFalse(score.narrow_ok(dict(obs,**change),partial))
        self.assertFalse(score.wide_ok(dict(invoked=False),partial))
        row = dict(action='UNKNOWN',certificate='UNKNOWN',raw_action='TARGET_CERT')
        self.assertFalse(score.wide_ok(dict(invoked=True,accepted=False,row=row),partial))
        self.assertFalse(score.wide_ok(dict(invoked=True,accepted=False,row=row),(9,9,9)))
