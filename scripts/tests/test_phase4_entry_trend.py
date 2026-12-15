"""Offline tests for a lead estimated from three already available WORK exposures."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_entry_trend_replay as audit
from phase4_entry_trend_replay import read,sha,vision


class Trend(unittest.TestCase):
    def test_timestamped_regression_and_anchor(self):
        t = np.array([4.,9.3,10.1])
        velocity = np.array([.010,-.006,.035])
        points = [.01,.024,.124]+.001*t[:,None]*velocity
        np.testing.assert_allclose(vision.trend(t,points),.375*velocity,atol=1.e-12)
        np.testing.assert_allclose(vision.trend(t+5.,points+.01),.375*velocity,atol=1.e-12)
        np.testing.assert_allclose(vision.trend(t,np.zeros((3,3))),0.)
        for bad in (t[:2],t[::-1],[0.,5.3,6.15],t+np.nan):
            with self.assertRaises(ValueError):
                vision.trend(bad,points)
        with self.assertRaises(ValueError):
            vision.trend(t,points*6.)

    def frames(self):
        data = []
        for i,stamp in enumerate((1.,6.3,7.1)):
            digest = str(i)*64
            pose = dict(compatible=True,sha256=digest,issue=None,joints=[0.]*6,optical=dict(ok=True))
            data.append(dict(stamp=stamp,finished_stamp=stamp,joints=[0.]*6,jaws=[0.]*2,
                             photo=dict(sha256=digest,digest=digest),estimate=deepcopy(pose),
                             baseline=dict(**pose,edge_issue=None,estimate=dict(state='compatible',ok=True,
                                                                                angle_deg=.05)),
                             timing=dict(stamp=stamp,pixels=digest,image=digest,compatible=True,issue=None)))
        return data

    def test_no_reused_missing_stale_or_moving_frame(self):
        def observed(photo,estimate):
            return np.array([0.,.01,.12])
        np.testing.assert_allclose(vision.offset(self.frames(),observed),0.)
        for field,bad in [('finished_stamp',7.2),('joints',[.01]*6),('jaws',[0.,.1])]:
            frames = self.frames()
            frames[2][field] = bad
            with self.assertRaises(ValueError):
                vision.offset(frames,observed)
        for component,field,value in [('photo','digest','0'*64),('timing','issue','late'),
                                      ('baseline','compatible',False),('estimate','issue','unavailable')]:
            frames = self.frames()
            frames[1][component][field] = value
            with self.assertRaises(ValueError):
                vision.offset(frames,observed)
        with self.assertRaises(ValueError):
            vision.offset(self.frames()[:2],observed)

    def test_forecast_does_not_hide_a_late_or_interior_violation(self):
        errors = np.zeros(32)
        errors[22] = .05
        result = audit.evaluate(errors,300_000_000,True)
        self.assertTrue(result['measured'])
        self.assertFalse(result['stress'])
        self.assertFalse(audit.evaluate(errors,300_000_001,True)['measured'])
        errors[8] = .05
        self.assertFalse(audit.evaluate(errors,1,True)['paused'])
        self.assertFalse(audit.evaluate(None,1,False)['stress'])


class Replay(unittest.TestCase):
    def test_original_records_and_predictions_are_locked(self):
        home = audit.HOME
        start = read(home/'start.json')
        lock = read(home/'lock.json')
        report = read(home/'summary.json')
        data = read(home/'scores.json')
        self.assertEqual(sha(home/'summary.json'),'5e929a1e9f9d58c5daea9a32b03c576faa2a75145bb58263d3a79f49580ba92e')
        self.assertEqual(sha(home/'scores.json'),report['scores'])
        self.assertEqual(sha(home/'lock.json'),report['lock'])
        self.assertEqual(sha(home/'start.json'),lock['start'])
        self.assertEqual(start['protocol'],read(audit.SPEC))
        self.assertEqual(sha(audit.SPEC),audit.PIN)
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        self.assertEqual(list(lock['files']),audit.SLOTS)
        for slot in audit.SLOTS:
            path = home/(slot+'.json')
            self.assertEqual(lock['files'][slot],sha(path))
            self.assertEqual(read(path),[r['proposal'] for r in data if r['slot']==slot])
        for k,v in audit.summarize(data).items():
            self.assertEqual(report[k],v,k)
        self.assertTrue(report['geometric'] and report['retrospective'])
        for k in ('online_control','motion_authority','passed','new_families','within_200ms','qualification'):
            self.assertFalse(report[k],k)
        for k,n in (('paused',6),('measured',5),('stress',5)):
            mode = report['comparison'][k]
            self.assertEqual((mode['fixed'],mode['held'],mode['losses']),(n,6,0))
        self.assertEqual(sum(r['after']['stress_mm']>r['before']['stress_mm'] for r in data),4)

    def test_tampered_delay_or_jump(self):
        for mode in ('timing','error','image','jump','coverage'):
            data = read(audit.HOME/'scores.json')
            if mode == 'timing':
                data[0]['duration_ns'] -= 1
            elif mode == 'error':
                data[2]['errors_mm'][23] = .05
            elif mode == 'image':
                data[1]['proposal']['images'][2] = data[2]['proposal']['images'][2]
            elif mode == 'jump':
                data[1]['proposal']['jump_mm'] = .05
            else:
                data.pop()
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                audit.summarize(data)


if __name__ == '__main__':
    unittest.main()
