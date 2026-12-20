"""No control permission from forecasts or from a successful crossed third bite."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_pull_timing as study
from phase4_pull_timing import forecast,ROOT,HOME,read,sha,transfer


def sample(i,e):
    m = dict(pair=[1,14],rows=[4,5,6],usable=True,action='would_pull',
             ref_mm=[12.]*3,cur_mm=[12.-e]*3,e_out_mm=e,MAD_out_mm=0.)
    return dict(paired=True,mode='transverse',baseline='missing',wide='inward',jaw=True,
                images=[str(2*i),str(2*i+1)],corner=m,chord=deepcopy(m))


class TimingTests(unittest.TestCase):
    def test_optical_response_and_vetoes(self):
        pair = [sample(0,1.60),sample(1,.80)]
        self.assertFalse(forecast.predict(pair)['authority'])
        model = forecast.predict(pair)['candidates']
        self.assertAlmostEqual(model['0']['unit']['mm'],.20)
        self.assertAlmostEqual(model['0']['secant']['mm'],0.)
        self.assertAlmostEqual(model['150']['secant']['mm'],.20)
        self.assertFalse(model['150']['secant']['full_request'])
        for k,v in [('paired',False),('mode','conflict'),('baseline','overstretch_veto'),
                    ('wide','unresolved'),('jaw',False),('images',['0','2'])]:
            self.assertIsNone(forecast.predict([pair[0],dict(pair[1],**{k:v})]))
        for k,v in [('rows',[4,6,7]),('ref_mm',[0.]*3),('action','in_band'),('usable',False),
                    ('MAD_out_mm',.16),('cur_mm',[float('nan')]*3),('pair',[1,22])]:
            bad = deepcopy(pair)
            bad[1]['chord'][k] = v
            self.assertIsNone(forecast.predict(bad))

    def test_same_endpoints_waypoints_and_budget(self):
        cfg = read(HOME/study.control.ID/'start.json')
        schedule = cfg['schedule']
        start = np.zeros((2,3,4))
        u = np.array([1.,0.,0.])
        base = transfer.trajectory(start,u,schedule,'right')
        for amount in forecast.DELAYS:
            moves = study.timing(schedule,amount)
            self.assertEqual(moves[:42],schedule[:42])
            self.assertEqual([t for t,_ in moves],[t for t,_ in schedule])
            self.assertAlmostEqual(sum(x for _,x in moves[42:54])*1.e6,600-amount)
            self.assertAlmostEqual(sum(x for _,x in moves[54:])*1.e6,300+amount)
            path = transfer.trajectory(start,u,moves,'right')
            np.testing.assert_array_equal(path[:439-353],base[:439-353])
            np.testing.assert_allclose(path[482-353:],base[482-353:],atol=1.e-15,rtol=0.)
            self.assertAlmostEqual(1.e6*(path[463-353,0,0,3]-base[463-353,0,0,3]),amount)
        self.assertEqual(study.timing(schedule,0),schedule)
        with self.assertRaises(Exception):
            study.timing(schedule,200)
        with self.assertRaises(Exception):
            study.timing(schedule[:-1],50)


    def test_mechanics_and_readback_controls(self):
        p = HOME/study.ID
        s,cfg,rows = [read(p/(k+'.json')) for k in ('summary','start','scores')]
        self.assertEqual(sha(p/'summary.json'),'eede0cb8329493d23ed2d77e92bbd0f669fb0e3e495706894d461301b3418756')
        self.assertEqual(s['lock'],sha(p/'lock.json'))
        self.assertEqual(s['scores'],sha(p/'scores.json'))
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        for f,digest in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/f),digest)
        report = study.summarize(rows)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual([s[k] for k in ('profiles','controls','slots','origins')],[80,20,4,3])
        self.assertFalse(s['authority'] or s['qualification'] or s['eligible'] or s['independent_trials'])
        control = read(HOME/study.control.ID/'scores.json')
        for n,r in rows.items():
            for m,v in r['profiles']['0'].items():
                self.assertEqual({k:x for k,x in v.items() if k!='middle'},control[n]['profiles'][m])
        for v in s['results'].values():
            self.assertEqual((v['nominal'],v['corners'],v['exact'],v['alarms']),(4,14,20,0))
            self.assertEqual([v['models'][m]['sufficient'] for m in ('unit','secant')],[4,3])
            self.assertGreater(v['models']['secant']['mae_mm'],v['models']['unit']['mae_mm'])
        for field in ('authorization','clock','damage','contact','early','paired'):
            t = deepcopy(rows)
            x = t['probe_0_0']
            p = x['profiles']['50']['right']
            if field=='authorization':
                x['forecast']['authority'] = True
            elif field=='clock':
                p['end'] -= 1
            elif field=='damage':
                p['dead'].pop()
            elif field=='contact':
                p['min_kept'] = 2
            elif field=='early':
                p['middle']['left']['mm'] += .01
            else:
                x['shots'][1]['paired'] = False
            with self.subTest(field=field),self.assertRaises(Exception):
                study.summarize(t)


if __name__=='__main__':
    unittest.main()
