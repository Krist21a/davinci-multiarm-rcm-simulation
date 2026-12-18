"""A stopped, ambiguous or moving hold must not become a fresh pair."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_recovery_reentry as exp


def pair():
    arms = dict(psm1={},psm2=dict(q=[0.]*6,joints=[0.,0.]),psm3={})
    tags = ['recovery_0','recovery_1']
    d = dict(recovery=dict(complete=True,failed=False,observed=tags,epoch=0,steps=355,events=[],increments=[]),
             third=dict(guards=[dict(arms=arms)],sensor=7),second_post=dict(digest='a'*64),
             second_park=dict(digest='b'*64,stamp=3.))
    for i,tag in enumerate(tags):
        stamp = 3.05+.05*i
        a = dict(sensor=7,closed=True,parked=True,closures=2,epoch=0,tick=354+i,stamp=stamp)
        m = dict(mode='baseline',baseline=dict(measurement=dict(action='in_band')),
                 transverse=dict(result=dict(guarded=dict(action='in_band'))))
        d[tag] = dict(before=a,after=a,digest=str(i)*64,stamp=stamp,arms=deepcopy(arms),consumed=True,
                      shutter=dict(serial=21+i,sensor=7,stamp=stamp),event=dict(reply=dict(current=m)),
                      decision=dict(action='in_band',transition=('COMPLETE' if i else 'CONFIRM_SECOND_READ')))
    return d


class Reentry(unittest.TestCase):
    def test_confirmed_pair_only(self):
        self.assertEqual([v['steps'] for v in exp.confirmed(pair())],[354,355])
        d = pair()
        d['recovery']['complete'] = False
        self.assertEqual(exp.confirmed(d),[])
        d = pair()
        d['recovery'].update(epoch=3,increments=[{}]*6,events=[{}]*2)
        for tag in d['recovery']['observed']:
            d[tag]['before']['epoch'] = 1
        self.assertEqual(len(exp.confirmed(d)),2)
        d['recovery']['epoch'] = 1
        with self.assertRaises(ValueError):
            exp.confirmed(d)
        for change in (dict(consumed=False),dict(digest='b'*64),dict(stamp=3.04),
                       dict(shutter=dict(serial=21,sensor=7,stamp=3.10))):
            d = pair()
            d['recovery_1'].update(change)
            with self.assertRaises(ValueError):
                exp.confirmed(d)
        d = pair()
        d['recovery_1']['arms']['psm3']['jaw'] = .1
        with self.assertRaises(ValueError):
            exp.confirmed(d)
        d = pair()
        d['recovery_0']['event']['reply']['current']['baseline']['measurement']['action'] = 'missing'
        with self.assertRaises(ValueError):
            exp.confirmed(d)

    def test_projection_does_not_infer_hidden_surface(self):
        rgb = np.zeros((5,5,3),np.uint8)
        z = np.full((5,5),.07)
        def ray(x=0.):
            return exp.depth_test(rgb,z,np.array([x,0.,.08]),np.array([10.,10.,2.,2.]))['state']
        self.assertEqual(ray(),'foreground')
        self.assertEqual(ray(1.),'outside')
        z[1:4,1:4] = 0.
        z[1:3,1:3] = .08
        self.assertEqual(ray(),'missing')
        z[3,3] = .08
        self.assertEqual(ray(),'near')
        z[:] = .1
        self.assertEqual(ray(),'behind')
        with self.assertRaises(ValueError):
            ray(float('nan'))

    def test_all_histories_and_absences(self):
        p = exp.HOME/exp.ID
        self.assertEqual(exp.sha(p/'summary.json'),'413727714fbaae579e6d6261e94e4d29fba54e8104ae53700bdc2535c9da8e61')
        self.assertEqual(exp.read(p/'start.json'),exp.plan())
        self.assertEqual(exp.read(p/'lock.json')['start'],exp.sha(p/'start.json'))
        rows = exp.read(p/'scores.json')
        s = exp.read(p/'summary.json')
        self.assertEqual(s,dict(exp.summarize(rows),scores=exp.sha(p/'scores.json'),lock=exp.sha(p/'lock.json')))
        self.assertEqual((s['slots'],s['histories'],s['verified'],s['distinct_supported']),(12,6,7,3))
        self.assertEqual(s['pairs']['park']['corroborated'],11)
        self.assertEqual(s['pairs']['return']['corroborated'],7)
        self.assertTrue(all(('return' in r)==r['verified'] for r in rows.values()))
        self.assertFalse(s['authority'] or s['qualification'] or s['executed_third'])
        for k,n in (('loaded',11),('support',37)):
            self.assertEqual(s[k]['photos'],n)
            self.assertEqual(s[k]['measured']['22']['rows'],0)
            self.assertEqual(s[k]['projected']['22']['states'],{'foreground':4*n})
        key = next(k for k,r in rows.items() if r['verified'])
        del rows[key]['return']
        with self.assertRaises(ValueError):
            exp.summarize(rows)
