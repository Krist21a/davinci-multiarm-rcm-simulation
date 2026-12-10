"""Exercise real reshoot and scalar permit boundaries without a simulator or network."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'/d) for d in ('learn','task','vision')]


class Reshoot(unittest.TestCase):
    def station(self,actions,closed):
        import run_stage2_s2c_closed_loop_v1 as run
        w=SimpleNamespace(ticks=10,primary='psm1',assist='psm3')
        w.steps=lambda n:setattr(w,'ticks',w.ticks+n)
        p=SimpleNamespace(guard=lambda recovering:True,closed=lambda:closed,obstacle=None)
        trace=[];pending=iter(actions)
        class Pipe:
            image=np.zeros((2,2,3),np.uint8);depth=np.zeros((2,2),np.float32)
            def request(self,d):
                trace.append(d)
                if 'commit' in d:return dict(committed=d['commit'])
                return dict(state=d['state'],epoch=d['epoch'],tick=d['tick'],action=next(pending),wall_ms=1.,cuda_ms=.5)
        r=dict(events=[],frames=[])
        s=run.Station(w,p,{},r,Pipe(),np.zeros(6));s.joints=lambda:np.zeros(6)
        def raw(w,e,i):
            K=[1280,960,914.,1.]
            meta=dict(K=K,R=np.eye(3).tolist(),t=[0.,0.,0.],ecm=[3.,0.,.08],tick=w.ticks,rgbd_seed=512+i)
            now=run.time.perf_counter_ns()
            return (s.pipe.image.copy(),s.pipe.depth.copy()),meta,{},None,now,now
        return run,s,raw,trace

    def test_closed_failed_reference_is_discarded_and_replaced_only_with_new_exposure(self):
        run,s,raw,trace=self.station(['timeout','work'],True)
        with patch.object(run,'raw',raw):result=s.capture('WORK',True,True,False,'ready_work_ref')
        self.assertEqual(result['action'],'work')
        self.assertEqual([(r['tick'],r['commit']) for r in trace if 'commit' in r],[(10,False),(11,True)])
        self.assertEqual([r['rgbd_seed'] for r in s.r['frames']],[512,513])
        self.assertEqual(s.epoch,0)

    def test_second_timeout_has_no_third_exposure_and_no_fresh_permit(self):
        run,s,raw,trace=self.station(['timeout','timeout'],True)
        with patch.object(run,'raw',raw):result=s.capture('WORK',False,True,False,'work_entrance')
        self.assertEqual(result['action'],'timeout');self.assertEqual(len(trace),2)
        with self.assertRaises(run.drv.MotionVeto):s.fresh('WORK')

    def test_open_timeout_never_reshoots(self):
        run,s,raw,trace=self.station(['timeout'],False)
        with patch.object(run,'raw',raw):s.capture('WORK',False,False,False,'open_closure_gate')
        self.assertEqual([r['tick'] for r in trace],[10]);self.assertFalse(s.r['events'])
        with self.assertRaises(run.drv.MotionVeto):s.fresh('WORK')

    def test_dynamic_budget_and_replayed_arm_request(self):
        run,s,_,_=self.station([],True);s.p.stationary=lambda:True
        s.last=dict(epoch=0,tick=10,state='HOLD',action='would_pull',e_out_mm=.4,MAD_out_mm=.05,wall_ms=12.)
        with self.assertRaises(run.drv.MotionVeto):s.arm(0,.00015)
        s.event('support',transition='RECOVER_TENSION',micro_m=[.00015]*4)
        with patch.object(run.old,'arm_step',return_value=True):
            for _ in range(4):
                for side in (0,1):
                    s.r.setdefault('support_steps',[]);self.assertTrue(s.arm(side,.00015))
            with self.assertRaises(run.drv.MotionVeto):s.arm(0,.00015)
        with self.assertRaises(run.drv.MotionVeto):s.fresh('HOLD')


if __name__=='__main__':unittest.main()
