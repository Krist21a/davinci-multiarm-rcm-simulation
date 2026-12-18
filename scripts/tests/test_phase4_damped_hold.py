"""The visual response may reduce a pull only along an unchanged, acknowledged motor path."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_damped_hold as exp
from phase4_recovery_hold import Instant

control = exp.control


def optical(index,value,mode='transverse'):
    mm = 11.-(11.-value)
    m = dict(pair=[1,14],rows=[4,5,6],ref_mm=[11.]*3,cur_mm=[11.-value]*3,usable=True,
             action='would_pull' if mm>.12 else 'overstretch_veto' if mm<-.12 else 'in_band',
             e_out_mm=mm,MAD_out_mm=0.)
    return dict(ids=['a'*64,str(index)*64],timing=dict(ms=333.),
                reply=dict(current=dict(measurement=m,mode=mode,facts=dict(pairs={'1-14':3}))))


def step(at):
    return Instant(at.epoch,at.tick+1,at.stamp+.05,1,True,True,2)


def advance(amount,at):
    return Instant(at.epoch+1,at.tick+2,at.stamp+.1,1,True,True,2)


def started():
    obj = control.Recovery('a'*64,Instant(0,0,0.,1,True,True,2))
    for i,value in enumerate((1.55,.81),1):
        before = step(obj.last)
        d = obj.consume(optical(i,value),before,before)
        obj.execute(d,before,advance)
    return obj


class DampedHold(unittest.TestCase):
    def test_prefix_of_original_motor_grid(self):
        for v in (.00015,.00010,.00010000000000000005,.00008,.000041):
            for now in (.13,.2,.4,1.):
                steps = (v,)*3
                result = control.cutback(steps,now,(.8,.00045))
                motor = [x for step in steps for x in control.increments(step)]
                chosen = [x for step in result['micro_m'] for x in control.increments(step)]
                self.assertEqual(chosen,motor[:len(chosen)])
                self.assertGreater(sum(chosen),0.)
                self.assertLessEqual(sum(chosen),sum(motor))
        for args in (([],.3,None),([.00016],.3,None),([.0001],-.1,None),([.0001],.3,(.8,-1.))):
            with self.assertRaises(ValueError):
                control.cutback(*args)

    def test_optical_response_requires_same_sensor(self):
        obj = started()
        t = step(obj.last)
        d = obj.consume(optical(3,.207),t,t)
        self.assertAlmostEqual(d['requested_m']*1000.,8./30.)
        self.assertLess(d['requested_m'],d['feedback']['nominal_m'])
        with self.assertRaisesRegex(ValueError,'changed support command'):
            obj.execute(dict(d,requested_m=.0003),t,advance)
        obj = started()
        t = step(obj.last)
        d = obj.consume(optical(3,.207,'baseline'),t,t)
        self.assertIsNone(d['feedback']['secant_m'])
        self.assertAlmostEqual(d['requested_m'],.0003)

    def test_veto_and_confirmation_still_apply(self):
        obj = started()
        t = step(obj.last)
        with self.assertRaisesRegex(ValueError,'overstretch'):
            obj.consume(optical(3,-.13),t,t)
        self.assertTrue(obj.stopped)
        obj = started()
        for i in (3,4):
            t = step(obj.last)
            obj.consume(optical(i,.01,'baseline'),t,t)
            self.assertEqual(obj.done,i==4)
        self.assertFalse(obj.timely)

    def test_sealed_comparison(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'e3903497209a52815813338b02e0273aeb56ad31314b25ddf04f7055fe3af360')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        s = exp.read(p/'summary.json')
        rows = exp.read(p/'scores.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['attempts'],s['updates'],s['shorter'],s['neutral'],s['distinct_changed']),(8,12,2,2,1))
        self.assertTrue(s['eligible'])
        self.assertFalse(s['authority'] or s['qualification'])
        for group in exp.GROUPS:
            slot = rows[group+'/probe_1_0']
            self.assertEqual(slot['reads'],3)
            self.assertEqual(slot['pulls'][-1]['readback'],480)
