"""Paired evidence must keep the terminal exposure and its original motion reference separate."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn','build')]
import phase4_held_sync_audit as trial
from phase4_held_sync_audit import run,read,sha,peak,old,HOME,ID,TAG,HD,WIDE,SLOTS


def sample():
    d = {}
    for i,(k,h) in enumerate(zip(WIDE,HD,strict=True)):
        t = old.TIMES[i]
        d[h] = dict(digest=str(2*i+1),steps=t,stamp=t*.05)
        d[k] = dict(digest=str(2*i),instant=dict(tick=t,stamp=t*.05))
    d[TAG] = dict(steps=383,stamp=d[HD[2]]['stamp'],serial=run.SERIAL,authority=False,
                  hd=HD[2],paired_digest=d[HD[2]]['digest'],digest='4')
    return d


def motion(i,j,mm):
    def obs(x):
        return dict(uv=[x,0.],score=1.,coverage=1.)
    def pair():
        return dict(forward=obs(mm),reverse=obs(-mm),mm=mm,cycle_px=0.)
    channels = {s:{f:pair() for f in peak.FEATURES} for s in peak.shaft.SIDES}
    axis = np.array([1.,0.,0.])
    return dict(peak.screen(channels,axis),pairs=channels,axis=axis.tolist(),ms=1.,
                images=[str(2*i),str(2*j)],negative_controls=4)


class PairedShutters(unittest.TestCase):
    def test_prescribed_paths_and_roles(self):
        cfg = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(sha(HOME/old.ID/'summary.json'),cfg['prior'])
        orders = run.schedule(cfg)
        for i,g in enumerate(cfg['groups']):
            p = HOME/g
            self.assertEqual(sha(p/'lock.json'),cfg['sources'][g])
            parent = read(p/'registration.json')['binding']['field_protocol']
            self.assertEqual(parent['orders'][i],list(orders[i]))
        self.assertEqual(orders[0][-2:],orders[3][-2:])
        self.assertNotEqual(orders[1],orders[2])
        for key,value in [('wide_tick',382),('authority',True),('step_m',-.0001),('qualification',True)]:
            with self.assertRaises(ValueError):
                run.schedule(dict(cfg,**{key:value}))
        cfg['orders'][2][4] = 2
        with self.assertRaises(ValueError):
            run.schedule(cfg)

    def test_synchronized_fresh_images(self):
        self.assertEqual(trial.exposure(sample()),list('012345'))
        for key,value in [('paired_digest','3'),('stamp',382*.05),('steps',382),('digest','2'),
                          ('authority',True),('serial',4),('hd',HD[1])]:
            d = sample()
            d[TAG][key] = value
            with self.assertRaises(ValueError):
                trial.exposure(d)
        d = sample()
        d[WIDE[1]]['instant']['tick'] = 381
        with self.assertRaises(ValueError):
            trial.exposure(d)

    def test_stopped_pair_is_not_full_return(self):
        ids = trial.exposure(sample())
        values = [motion(0,1,.2),motion(0,2,.2),motion(1,2,0.)]
        self.assertEqual(trial.measurements(values,ids),dict(first=False,final=False,both=False,reset=True))
        values[0] = motion(0,1,0.)
        self.assertFalse(trial.measurements(values,ids)['both'])
        for key,value in [('images',['0','2']),('authority',True),('negative_controls',3),('bracket',True)]:
            bad = deepcopy(values)
            bad[1][key] = value
            with self.assertRaises(ValueError):
                trial.measurements(bad,ids)

    def test_incomplete_observations_remain_in_denominator(self):
        rows = {k:dict(observed=False,verified=False,steps=353,closures=2) for k in SLOTS}
        grade = trial.summarize(rows)
        self.assertEqual(grade['attempts'],4)
        self.assertEqual(grade['observed']['n'],0)
        self.assertEqual(grade['verified'],0)
        self.assertEqual(grade['autonomous_completions'],0)
        with self.assertRaises(ValueError):
            trial.summarize(dict(list(rows.items())[:3]))

    def test_independent_scores_and_original_trajectories(self):
        p = HOME/ID
        rows = read(p/'held/scores.json')
        total = read(p/'held/summary.json')
        field = read(p/'field/summary.json')
        cases = read(p/'field/scores.json')
        plan = read(p/'held/start.json')
        self.assertEqual(sha(p/'held/summary.json'),'7e348949b7183d177368df1cdf0f1efdd456dc70f1c0f551dc99058535fcf2bc')
        self.assertEqual(sha(Path(trial.__file__)),plan['code'])
        self.assertEqual(plan['physical'],sha(p/'lock.json'))
        self.assertEqual(plan['protocol'],run.PIN)
        for k in ('held','field'):
            report = read(p/k/'summary.json')
            self.assertEqual(report['lock'],sha(p/k/'lock.json'))
            self.assertEqual(report['scores'],sha(p/k/'scores.json'))
            self.assertEqual(sha(p/k/'start.json'),read(p/k/'lock.json')['start'])
        self.assertEqual(total,dict(trial.summarize(rows),field=sha(p/'field/summary.json'),
                         physical=plan['physical'],scores=sha(p/'held/scores.json'),lock=sha(p/'held/lock.json')))
        self.assertTrue(field['reproduced'])
        self.assertEqual([total[k] for k in ('verified','matched','closures','steps','controls')],[4,4,8,1532,48])
        previous = read(HOME/old.ID/'scores.json')
        for n,g in zip(SLOTS,plan['parents'],strict=True):
            x = rows[n]
            self.assertEqual(x['pair']['parent'],g)
            self.assertEqual(x['pair']['images'],x['pair']['identical'])
            self.assertEqual(x['support'],previous[g][n])
            self.assertTrue(cases[n]['verified'] and cases[n]['damage']['exact'])
            self.assertEqual(x['loss'],10)
            self.assertEqual(x['steps'],383)
        self.assertEqual(total['full_return'],dict(n=2,normal=2,abnormal=0))
        self.assertEqual(total['residual'],dict(n=2,normal=1,abnormal=1))
        self.assertEqual(total['wide']['both'],dict(n=1,normal=1,abnormal=0))
        self.assertEqual(total['wide']['reset'],total['observed'])
        self.assertFalse(total['authority'] or total['qualification'] or total['autonomous_completions'])

    def test_contradictions_cannot_create_recovery(self):
        rows = read(HOME/ID/'held/scores.json')
        for branch,key in [('pair','matched'),('wide','both'),('support','normal')]:
            altered = deepcopy(rows)
            x = altered[SLOTS[-1]][branch]
            x[key] = not x[key]
            with self.assertRaises(ValueError):
                trial.summarize(altered)


if __name__=='__main__':
    unittest.main()
