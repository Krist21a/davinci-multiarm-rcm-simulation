"""Check the paired optical diagnostic without external images or a simulator."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_uneven_views_v1 as run
import phase4_uneven_views_audit as audit
from phase4_uneven_views_audit import eye,read,sha,HOME


def channels(a,b):
    return {k:dict(sides=[a,b],mm=None if a is None or b is None else a+b) for k in eye.SOURCES}


def sample(i,a,b):
    return dict(channels=channels(a,b),images=[f'{n:064x}' for n in (0,1,2,3+2*i,4+2*i)])


class UnevenViewsTests(unittest.TestCase):
    def setUp(self):
        self.scale = eye.gains([channels(1.5,1.5) for _ in range(4)])
        self.pair = [sample(0,1.,1.5),sample(1,1.001,1.5)]

    def test_calibration_direction_and_repeats(self):
        reading = eye.forecast(self.pair,self.scale)
        self.assertEqual((reading['side'],reading['raw'],reading['stable']),('right','right',True))
        self.assertFalse(reading['authority'])
        gain = eye.gains([channels(v,1.5) for v in (1.45,1.4,1.55,1.6)])
        self.assertEqual(self.scale,gain)
        gain = eye.gains([channels(1.,1.5) for _ in range(4)])
        self.assertEqual(eye.forecast(self.pair,gain)['side'],'even')
        self.assertEqual(eye.forecast([sample(j,1.5,1.) for j in range(2)],self.scale)['side'],'left')
        self.assertEqual(eye.side(.12),eye.side(-.12))
        for x in ([channels(1.,1.)]*3,[channels(1.,None)]*4,[channels(0.,1.5)]*4):
            with self.assertRaises(ValueError):
                eye.gains(x)

    def test_missing_contradictory_and_moving(self):
        for k in eye.WIDE:
            for a,b in ((None,1.5),(1.6,1.),(.12,1.5),(1.5,1.5)):
                p = deepcopy(self.pair)
                p[1]['channels'][k] = channels(a,b)[k]
                self.assertEqual(eye.forecast(p,self.scale)['side'],'unknown')
        moving = eye.forecast([self.pair[0],sample(1,.96,1.5)],self.scale)
        self.assertFalse(moving['stable'])
        self.assertEqual(moving['side'],'unknown')
        for i in (0,1,2,3,4):
            p = deepcopy(self.pair)
            p[1]['images'][i] = 'a'*64 if i<3 else p[0]['images'][i]
            with self.assertRaises(ValueError):
                eye.forecast(p,self.scale)
        self.pair[1]['channels']['wide_texture']['mm'] = float('nan')
        with self.assertRaises(ValueError):
            eye.forecast(self.pair,self.scale)

    def test_mirrored_imposed_motion(self):
        protocol = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(protocol['mechanics'],sha(HOME/run.screen.ID/'summary.json'))
        self.assertEqual(protocol['gap_um'],max(read(HOME/run.screen.ID/'summary.json')['optical_screen_um']))
        for k,v in protocol['sources'].items():
            self.assertEqual(sha(HOME/k/'summary.json'),v)
        for i,n in enumerate(run.SLOTS):
            x = protocol['levels_um'][n]
            self.assertEqual(x,[1000,1500] if i%2 else [1500,1000])
            path = np.asarray(run.task.schedule(x))
            self.assertEqual(path.shape,(30,2))
            step = np.diff(path,axis=0,prepend=np.zeros((1,2)))
            self.assertTrue((step<0.).all() and abs(step).max()<=.00005+1.e-15)
            np.testing.assert_allclose(-1.e6*path[-1],x)
        for x in ([1500,1500],[1500,0],[1500],[1500,1200,1000]):
            with self.assertRaises(Exception):
                run.task.schedule(x)


    def test_receipts(self):
        p = HOME/run.ID
        q = p/'audit'
        cfg = read(q/'start.json')
        s = read(q/'summary.json')
        self.assertEqual(sha(q/'summary.json'),'d9677a5916ebdea0cef2ead01e63a0b4be1f6c7456c7c510132dbccae57dd7a9')
        self.assertEqual(sha(p/'lock.json'),cfg['physical'])
        self.assertEqual(sha(q/'lock.json'),s['lock'])
        self.assertEqual(sha(q/'start.json'),read(q/'lock.json')['start'])
        self.assertEqual(sha(q/'scores.json'),s['scores'])
        self.assertEqual(sha(audit.BASE/'lock.json'),cfg['baseline'])
        self.assertEqual(sha(Path(audit.__file__)),cfg['audit'])
        self.assertEqual(read(run.SPEC),cfg['config'])
        sources = read(p/'registration.json')['acquisition_sources']
        for k in (run.SPEC,Path(run.task.__file__),Path(eye.__file__),Path(run.__file__),Path(audit.__file__)):
            self.assertEqual(sha(k),sources[k.relative_to(run.ROOT).as_posix()])
        rows = read(q/'scores.json')
        report = audit.summarize(rows,cfg)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertFalse(s['authority'] or s['qualification'] or s['independent_trials'])
        self.assertEqual(s['attempts'],4)
        for n,r in rows.items():
            if r['verified']:
                self.assertEqual((r['steps'],r['cuts']),(415,2))
                np.testing.assert_allclose(r['actual_mm'],np.array(cfg['config']['levels_um'][n])/1000.,atol=.01)
                self.assertEqual(r['observation']['status'],'read')
                for change in ('prediction','contact','tracking','direction'):
                    altered = deepcopy(rows)
                    v = altered[n]
                    if change=='prediction':
                        v['observation']['prediction']['authority'] = True
                    elif change=='contact':
                        v['min_deep'] = 1
                    elif change=='tracking':
                        v['error_mm'] = .02
                    else:
                        v['reference'] = 'even'
                    with self.subTest(change=change),self.assertRaises(Exception):
                        audit.summarize(altered,cfg)


if __name__=='__main__':
    unittest.main()
