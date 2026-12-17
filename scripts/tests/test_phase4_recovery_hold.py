"""Development and frozen on-time optical decisions must agree on all bounded movements."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_recovery_hold as hold
from s2c_optical_fsm_v3_6 import SupportPolicy

REF = 'f'*64
START = hold.Instant(0,353,17.65,4,True,True,2)


def next_sample(s,move=False):
    return replace(s,tick=s.tick+1,stamp=s.stamp+.05,epoch=s.epoch+int(move))


def observation(n,error,ms=40.):
    now = 11.-error
    delta = 11.-now
    m = dict(action=hold.expected_action(delta,0.),usable=True,rows=[4,5,6,7],pair=[1,14],
             ref_mm=[11.]*4,cur_mm=[now]*4,e_out_mm=delta,MAD_out_mm=0.)
    current = dict(facts=dict(pairs={'1-14':4}),measurement=m)
    return dict(ids=[REF,f'{n:064x}'],reply=dict(current=current),timing=dict(ms=ms))


class RecoveryHold(unittest.TestCase):
    def setUp(self):
        self.fsm = hold.Recovery(REF,START)
        self.moves = []

    def move(self,step,state):
        self.assertGreater(step,0.)
        self.assertLessEqual(step,.00015)
        self.moves.append(step)
        return next_sample(state,True)

    def deliver(self,n,error,ms=40.):
        current = next_sample(self.fsm.last)
        return self.fsm.consume(observation(n,error,ms),current,current)

    def test_agreement_with_original(self):
        for series in ([0.,-.22],[.6,.5,.35,.03,-.01],[0.,.3,.01,.15,.08,.07],[.13]*4+[0.,0.]):
            self.setUp()
            strict = SupportPolicy(0)
            for n,error in enumerate(series):
                instant = next_sample(self.fsm.last)
                event = observation(n,error)
                row = dict(event['reply']['current']['measurement'],tick=instant.tick,state='HOLD',
                           epoch=instant.epoch,wall_ms=event['timing']['ms'])
                strict.epoch = instant.epoch
                expected,steps = strict.consume(row,instant.epoch,instant.tick)
                actual = self.fsm.consume(event,instant,instant)
                self.assertEqual((actual['transition'],actual['micro_m']),(expected,list(steps)))
                if steps:
                    self.fsm.execute(actual,instant,self.move)
                self.assertEqual((self.fsm.travel,self.fsm.updates),(strict.travel,strict.updates))
            self.assertTrue(self.fsm.done and self.fsm.timely)
            self.assertAlmostEqual(sum(self.moves),strict.travel)
            with self.assertRaises(ValueError):
                self.deliver(10,0.)

    def test_keep_measured_latency(self):
        one = self.deliver(1,.3,221.)
        self.assertEqual(one['clock'],dict(functional=True,ms=221.,strict=False,timely_200_ms=False))
        self.fsm.execute(one,self.fsm.last,self.move)
        self.assertEqual(self.deliver(2,0.)['transition'],'CONFIRM_SECOND_READ')
        end = self.deliver(3,0.)
        self.assertTrue(self.fsm.done)
        self.assertFalse(end['all_timely_200_ms'])

    def test_never_resume_after_stale_or_inconsistent_read(self):
        now = next_sample(START)
        for change in (dict(closed=False),dict(parked=False),dict(closures=3),dict(epoch=2),
                       dict(stamp=START.stamp),dict(tick=START.tick),dict(sensor=5)):
            for after in [now,replace(now,**change)]:
                self.setUp()
                with self.assertRaises(ValueError):
                    self.fsm.consume(observation(1,.3),replace(now,**change),after)
                with self.assertRaises(ValueError):
                    self.deliver(2,0.)
        for bad in (dict(rows=[4,4,6,7]),dict(cur_mm=[11.]*4),dict(action='in_band'),
                    dict(e_out_mm=float('nan')),dict(usable=False),dict(MAD_out_mm=.16)):
            self.setUp()
            row = observation(2,.3)
            row['reply']['current']['measurement'].update(bad)
            with self.assertRaises(ValueError):
                self.fsm.consume(row,now,now)
        self.setUp()
        self.deliver(3,.01)
        with self.assertRaises(ValueError):
            self.deliver(3,.02)

    def test_refused_or_repeated_actuation(self):
        for code in ('stale','tampered','missing','unchanged','repeated','interrupted'):
            self.setUp()
            command = self.deliver(1,.5)
            now = self.fsm.last
            if code=='stale':
                now = next_sample(now)
            if code=='tampered':
                command['micro_m'][0] *= 1.01
            if code=='repeated':
                self.fsm.execute(command,now,self.move)
            def actuator(step,prior):
                if code=='interrupted' and self.moves:
                    raise ValueError('refused second pair')
                return None if code=='missing' else prior if code=='unchanged' else self.move(step,prior)
            with self.assertRaises(ValueError):
                self.fsm.execute(command,now,actuator)
            self.assertEqual(len(self.moves),{'interrupted':1,'repeated':4}.get(code,0))
            with self.assertRaises(ValueError):
                self.deliver(2,.01)

    def test_stops_at_travel_count_and_overstretch(self):
        for series,refused in [([.6]*3,.5),([.14]*4,.14),([.25],-.13)]:
            self.setUp()
            for j,e in enumerate(series):
                self.fsm.execute(self.deliver(j,e),self.fsm.last,self.move)
            with self.assertRaises(ValueError):
                self.deliver(7,refused)
            self.assertFalse(self.fsm.done)
            self.assertLessEqual(self.fsm.travel,.0015)
            self.assertLessEqual(self.fsm.updates,4)


if __name__=='__main__':
    unittest.main()
