"""Keep real arrival refusals, unpaired shutters and unsafe start hypotheses out of control."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_arrival_work as original
import phase4_arrival_surface as surface
from phase4_arrival_work import sha,read


def record(study):
    root = ROOT/'validation/task'/study.ID
    return [read(root/(name+'.json')) for name in ('start','lock','scores','summary')]


class ArrivalWork(unittest.TestCase):
    def test_native_rays_only(self):
        reader = original.eye
        data = np.zeros(reader.window.SHAPE,dtype=np.float32)
        with self.assertRaises(ValueError):
            reader.Rays(data)
        data.flags.writeable = False
        rays = reader.Rays(data)
        y,x = reader.window.ORIGIN
        self.assertFalse(rays.flags.writeable)
        self.assertTrue(np.shares_memory(data,rays[y:y+10,x:x+10]))
        for index in ((y-1,x),(y,x-1),(y+len(data),x),(y,x+data.shape[1])):
            with self.assertRaises(IndexError):
                rays[index]

    def test_no_timing_or_binding_override(self):
        for late,token,bound,ms in ((True,'a',True,50.),(False,'b',True,55.),
                                    (False,'a',False,15.),(False,'a',True,200.1)):
            call = dict(result=dict(digest=token,bound=bound),late=late,ms=ms)
            with self.assertRaises(ValueError):
                original.propose(call,'a',None,None,None)
            with self.assertRaises(ValueError):
                surface.solve(call,'a','station',None,None,None)

    def test_measured_tip_is_preserved_and_required_with_station_calibration(self):
        R = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        t = np.array([.2,.3,.4])
        station = dict(cam_R=R,cam_t=t)
        tip = np.array([0.,.001,.134])
        goal = tip+[0.,.003,0.]
        obs = dict(tip_m=tip.tolist(),front_m=(tip+[0.,.001,0.]).tolist(),
                   landmark=dict(prefix=0,cross_checked=False,point_m=goal.tolist(),
                                 displacement_m=(goal-tip).tolist()),
                   chart=dict(axes=np.eye(3).tolist()),mode='measured',uncut_hypothesis=True,
                   jaw='closed',bound=True)
        before = deepcopy(obs)
        pose = np.column_stack([np.eye(3),R@tip+t+[.0002,0.,0.]])
        with patch.object(surface.experiment.prior.near,'geometry',return_value={'ok':True}) as check:
            for mode in surface.MODES:
                chart = surface.anchored(mode,obs,pose,station,None)
                point = pose[:,3]+R@chart['landmark']['displacement_m']
                expected = R@goal+t if mode=='station' else pose[:,3]+R@(goal-tip)
                np.testing.assert_allclose(point,expected,atol=1.e-12,rtol=0.)
                self.assertEqual(obs,before)
            self.assertEqual(check.call_count,4)
            for invalid in (dict(obs,jaw='open'),dict(obs,landmark=dict(obs['landmark'],prefix=3)),
                            dict(obs,landmark=dict(obs['landmark'],displacement_m=[0.,0.,0.])),
                            dict(obs,uncut_hypothesis=False)):
                with self.assertRaises(ValueError):
                    surface.anchored('station',invalid,pose,station,None)
            pose[0,3] += .00021
            for mode in surface.MODES:
                with self.assertRaises(ValueError):
                    surface.anchored(mode,obs,pose,station,None)

    def test_locked_sources_and_denominators(self):
        for study in (original,surface):
            root = ROOT/'validation/task'/study.ID
            spec,lock,scores,summary = record(study)
            self.assertEqual(lock['start'],sha(root/'start.json'))
            self.assertEqual(summary['lock'],sha(root/'lock.json'))
            self.assertEqual(summary['scores'],sha(root/'scores.json'))
            self.assertTrue(all(sha(ROOT/k)==v for k,v in spec['sources'].items()))
            self.assertFalse(spec['online'] or spec['authority'] or spec['new_families'])
            stats = study.summarize(scores)
            self.assertEqual(stats,{k:summary[k] for k in stats})
            cases = scores if study is original else scores['station']
            del cases['bisector']['probe_2_0']['verify']
            with self.assertRaises(ValueError):
                study.summarize(scores)

    def test_refusals_and_partial_losses_are_never_substituted(self):
        old = record(original)[2]
        grade = record(surface)[2]
        goal = [[p,p+d] for p in (11,35,59) for d in (1,25)]
        missing = 0
        for group,cases in old.items():
            for slot,shots in cases.items():
                for key,item in shots.items():
                    self.assertTrue(item['held_intact'])
                    self.assertFalse(item['measured'] or item['passed'] or 'exact' in item)
                    self.assertEqual(item['diagnostic'][-1][1],'sections' if group=='planar' else 'tool')
                    for mode in surface.MODES:
                        row = grade[mode][group][slot][key]
                        self.assertEqual(item['digest'],row['digest'])
                        self.assertTrue(row['held_intact'] and row['stage_intact'] and row['start_ok'])
                        self.assertTrue(row['measured'] and row['oriented'] and row['room_mm']>0)
                        self.assertTrue(0.<row['travel_mm']<=3. and row['tip_mm']<=.40 and row['ms']<=200.)
                        if row['passed']:
                            self.assertEqual(row['losses'],goal)
                        else:
                            self.assertEqual((mode,group),('relative','planar'))
                            self.assertEqual(row['losses'],goal[:-1])
                            missing += 1
        self.assertEqual(missing,5)
        grade['station']['planar']['probe_1_0']['near']['digest'] = 'unrelated'
        with self.assertRaises(ValueError):
            surface.summarize(grade)


if __name__=='__main__':
    unittest.main()
