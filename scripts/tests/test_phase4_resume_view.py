"""One-use visual registration, no blind return, and an independent WORK sequence after a pause."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_resume_view as live
import phase4_resume_timing_audit as timing
from phase4_resume_view import clock,feedback,HOME,OFFSET


def position(ecm,tick,epoch):
    return feedback.Exposure(tick*.05,tick,epoch,1,ecm,True,True,2)


def observed(x):
    return dict(blade=True,view=dict(shape=[1280,960],center=[x,450],depth=.1,objects=[],
                                    bank_bounds=[[300,310],[750,650]],bounds=[[295,310],[750,655]],tool_uv=None))


class Recovery(unittest.TestCase):
    def test_only_improving_optical_feedback_can_register(self):
        original = position(HOME,353,0)
        current = position((2.8,0.,.08),357,3)
        prior = dict(status='REQUEST',mode='tracking',error_px=31.)
        with patch.object(live.step,'decide',return_value=dict(status='STATIONARY')):
            def read(last):
                return live.decide(observed(500),observed(505),original,current,None,None,last)
            self.assertEqual(read(prior),dict(status='REQUEST',mode='register',error_px=5.,
                delta_deg=[3.-2.8,0.],target=list(HOME)))
            for last in (None,dict(prior,error_px=5.),dict(prior,mode='register')):
                with self.assertRaises(ValueError):
                    read(last)

    def test_only_valid_ecm_commands(self):
        initial = position(HOME,353,0)
        live.check_change('offset',initial,OFFSET)
        at = position(OFFSET,355,1)
        small = (1.,-.5,.08)
        live.check_change('optical',at,small)
        for kind,instant,target in (('restore',at,HOME),('optical',at,HOME),('optical',at,OFFSET),
                ('offset',at,OFFSET),('optical',at,(1.,-.5,.09)),('optical',position(OFFSET,358,1),small)):
            with self.assertRaises(ValueError):
                live.check_change(kind,instant,target)

    def test_elapsed_steps(self):
        self.assertEqual(timing.AT,(195,299,409,513))
        self.assertEqual([clock.base_step(n) for n in (2,3,4)],[359,463,567])
        self.assertEqual(timing.FINISH,582)
        with self.assertRaises(ValueError):
            clock.base_step(1)
        with clock.development():
            self.assertIs(clock.chain.approach,clock.approach)
            self.assertIs(clock.session.visit,clock.visit)
        self.assertIsNot(clock.chain.approach,clock.approach)

    def test_fresh_pair_required(self):
        work = dict(tick=20,digest='b',post_digest='a',q=[0.]*6,jaws=[0.,0.])
        last = dict(work=work,stamp=10.,sensor=1,accepted=True,
                    verdict=dict(closures=2,status='BELOW_CERT',prefix=5))
        rec = dict(complete=True,tick=359,serial=20,source='b',sensor=1,
                   digests=['c','d'],images=dict(resume_a=1,resume_b=2))
        d = dict(third=last,second_park=dict(stamp=10.,digest='b'),second_post=dict(digest='a'),resume=rec)
        for i,key in enumerate(clock.PARK):
            d[key] = dict(digest=rec['digests'][i],main_serial=20,q=work['q'],jaws=work['jaws'],
                          shutter=dict(serial=i+1,sensor=1,role='resume'))
        def plan(*args):
            self.assertEqual(args[0],[1,2])
            return dict(steps=359,serial=2,stamp=10.30,digests=['c','d'],sensor=1,prefix=5)
        with patch.object(clock.path,'approach',plan):
            result = clock.approach(d,2,None,None,None)
            self.assertEqual((result['serial'],result['auxiliary_serial']),(20,2))
            for key,field,value in (('resume_b','digest','b'),('resume_a','main_serial',19),
                                     ('resume','complete',False),('resume','source','a'),('resume','tick',358)):
                corrupt = deepcopy(d)
                corrupt[key][field] = value
                with self.assertRaises(ValueError):
                    clock.approach(corrupt,2,None,None,None)
