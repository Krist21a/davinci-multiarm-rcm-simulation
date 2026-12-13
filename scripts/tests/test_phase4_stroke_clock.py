"""Fixed fixture timing. A guard violation is terminal before any next aim."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import run_phase4_stroke_clock as trial

clock = trial.timing


class Stroke(unittest.TestCase):
    def test_live_clock_and_its_shutters(self):
        proof = ROOT/'validation/task/phase4_stroke_clock_v1'
        self.assertEqual(trial.sha(proof/'summary.json'),'013485662f9d2a61a606f6eeb28f21999d9c3172b185a0bd0e8dc9338c3dc8a7')
        plan,start,lock,doc = [trial.read(proof/f) for f in ('plan.json','start.json','lock.json','summary.json')]
        self.assertEqual(doc['plan'],trial.sha(proof/'plan.json'))
        self.assertEqual(doc['lock'],trial.sha(proof/'lock.json'))
        self.assertEqual(lock['start'],trial.sha(proof/'start.json'))
        self.assertEqual(plan['spec'],trial.read(trial.SPEC))
        for section in ('source','mechanical'):
            for file,pin in plan[section].items():
                self.assertEqual(trial.sha(ROOT/file),pin,file)
        self.assertTrue(doc['passed'] and not doc['qualification'] and not doc['online'])
        self.assertEqual(len(doc['groups']),4)
        for i,g in enumerate(doc['groups']):
            name = f'family_{i:03d}'
            file = proof/(name+'.json')
            self.assertEqual(g['prediction'],trial.sha(file))
            self.assertEqual(g['prediction'],lock['files'][name])
            obs = trial.read(file)
            self.assertEqual(start['sensors'][name],
                             {k+'/'+shot:v['sha256'] for k,row in obs.items() for shot,v in row.items()})
            self.assertEqual(len(start['sensors'][name]),80)
            self.assertTrue(all(t['matched'] and t['fk_mm']<=.15 for t in g['pairs']))
            self.assertEqual(len(g['pairs']),4)
            self.assertEqual(len(g['episodes']),8)
            for ep in g['episodes']:
                self.assertTrue(ep['passed'])
                self.assertTrue(all(q['correct'] and q['ms']<=200 for q in ep['reviews']))
                self.assertEqual(ep['support']['steps'],672)
                self.assertLess(max(ep['stroke'][k] for k in ('max_gap_um','residual_um','tip_error_um')),50)
                self.assertLessEqual(ep['stroke']['travel_mm'],2.+1e-9)
                self.assertLessEqual(max(ep['stroke']['adjustment_um']),12.5+1e-6)

    def test_archived_failure_and_replay_scope(self):
        cfg = trial.read(trial.SPEC)
        self.assertEqual(cfg['stop'],trial.sha(trial.STOP))
        doc = trial.read(trial.ESTIMATE)
        self.assertEqual(cfg['replay'],trial.sha(trial.ESTIMATE))
        self.assertEqual(doc['timing'],trial.sha(Path(clock.__file__)))
        self.assertEqual(doc['source'],trial.sha(ROOT/'scripts/analysis/phase4_stroke_replay.py'))
        self.assertEqual([len(g['cases']) for g in doc['groups']],[148,76])
        self.assertTrue(doc['all_fresh'])
        self.assertGreater(doc['maximum']['original_um'],60.)
        self.assertLess(doc['maximum']['peak_um'],34.)
        for result in doc['groups']:
            for r in result['cases'].values():
                self.assertLess(r['peak_um'],50.)
                self.assertLessEqual(r['update_um'],12.5+1e-6)
                self.assertLessEqual(r['step_mm'],2.+1e-9)

    def test_no_extrapolation_or_overshoot(self):
        rng = np.random.default_rng(17)
        first = np.zeros(3)
        v = np.array([1.,0.,0.])
        for _ in range(128):
            goal = first
            for i in range(3):
                q = rng.normal(size=3)
                measured = goal+q/np.linalg.norm(q)*rng.uniform(0.,49.999)*1e-6
                later,r = clock.track(first,goal,measured,v)
                self.assertLessEqual(np.linalg.norm(later-goal),.0000125+1e-12)
                self.assertLessEqual(np.linalg.norm(later-measured),np.linalg.norm(goal-measured)+1e-12)
                self.assertLessEqual(r['step_mm'],2.+1e-9)
                self.assertLessEqual(np.linalg.norm(later-first),(i+1)*.0000125+1e-12)
                goal = later

    def test_unusable_measurement(self):
        v = np.array([0.,1.,0.])
        for d in (50.,100.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                clock.track(np.zeros(3),np.zeros(3),np.array([d/1e6,0.,0.]),v)
        points = np.zeros((34,14,24,3))
        points[20] = .00006
        self.assertFalse(clock.replay(points,v)['all_fresh'])
        with self.assertRaises(ValueError):
            clock.replay(points[:-1],v)


if __name__=='__main__':
    unittest.main()
