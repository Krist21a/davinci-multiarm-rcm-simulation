"""Fail closed on an obstructed front, expired visual permit or wrong damage."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_first_bite as live
from run_phase4_first_bite import grade,read,sha,optical,transfer


class FirstBite(unittest.TestCase):
    def test_shadow_requires_measured_flanks_and_metal(self):
        u = np.arange(-44,45)
        d = np.arange(155,-1,-1)[:,None]
        covered = (u>=-28)&(u<=0)
        metal = (d>=14)&(d<=119)&covered
        skin = (d<=95)&~metal
        edge = np.where(covered,13,95)
        width = np.where(covered,0,12)
        def fit():
            return optical.centre(u,edge,width,skin,metal)
        self.assertAlmostEqual(fit()[1],95.)
        for i in (2,31,59):
            width[i] = 12-width[i]
            edge[i] = 95
            with self.assertRaises(ValueError):
                fit()
            width[i] = 12-width[i]
            edge[i] = 13 if covered[i] else 95
        edge[58] += 8
        with self.assertRaises(ValueError):
            fit()
        edge[58] -= 8
        metal[:,:] = False
        with self.assertRaises(ValueError):
            fit()

    def test_armed_once_under_native_guard(self):
        world = object.__new__(live.World)
        world.index,world.cutter = dict(psm2=2),'psm2'
        world.spent = world.advanced = True
        world.armed_verb = 0.
        calls = []
        def arm():
            calls.append(1)
        with patch.object(live.sync.monitor.Synchronous,'call',return_value=True) as send:
            for verb in ((2,0.),(2,.5),(1,0.)):
                with self.assertRaises(ValueError):
                    world.call('setGrip',*verb)
            world.authorizer = arm
            self.assertTrue(world.call('setGrip',2,0.))
            world.authorizer = arm
            with self.assertRaises(ValueError):
                world.call('setGrip',2,0.)
            send.assert_called_once_with(world,'setGrip',2,0.)
        self.assertEqual(calls,[1])

    def test_gate_burns_when_readback_fails(self):
        world = object.__new__(live.World)
        world.index,world.cutter = dict(psm2=2),'psm2'
        world.spent = world.advanced = True
        world.armed_verb = 0.
        def fail():
            raise ValueError('expired')
        with patch.object(live.sync.monitor.Synchronous,'call') as send:
            world.authorizer = fail
            with self.assertRaises(ValueError):
                world.call('setGrip',2,0.)
            self.assertTrue(world.bitten)
            self.assertIsNone(world.authorizer)
            send.assert_not_called()

    def test_three_rows_requires_all_six_edges_only(self):
        before = [[i,i+d,1] for i in (11,35,59,83) for d in (1,25)]
        after = deepcopy(before)
        for row in after[:6]:
            row[-1] = 0
        self.assertTrue(grade.damage(before,after)['exact_three'])
        after[5][-1] = 1
        self.assertFalse(grade.damage(before,after)['exact_three'])
        after[6][-1] = 0
        self.assertFalse(grade.damage(before,after)['exact_three'])
        after[4][0] += 1
        with self.assertRaises(ValueError):
            grade.damage(before,after)

    def test_arrival_transfer(self):
        root = live.HOME/transfer.ID
        plan,lock,summary,scores = [read(root/(k+'.json')) for k in ('start','lock','summary','scores')]
        self.assertEqual(sha(live.SPEC),live.PIN)
        self.assertEqual(read(live.SPEC)['arrival'],sha(root/'summary.json'))
        self.assertEqual(plan['parent'],read(live.SPEC)['previous'])
        self.assertEqual(lock['start'],sha(root/'start.json'))
        self.assertEqual(summary['scores'],sha(root/'scores.json'))
        self.assertEqual(summary['lock'],sha(root/'lock.json'))
        self.assertTrue(summary['passed'] and not summary['cut_authority'] and not summary['qualification'])
        self.assertEqual(list(scores),live.SLOTS)
        self.assertEqual(summary['negative'],36)
        for s in scores.values():
            self.assertTrue(s['passed'] and s['unchanged'] and s['tool'] and s['timely'])
            self.assertLess(s['tip_mm'],.05)
            self.assertLessEqual(s['front_mm'],.4)
            self.assertLess(s['decision']['change_mm'],.05)
            for k in ('image','encoder'):
                self.assertLessEqual(s['decision']['checks'][k]['gap_mm'],.15)
                self.assertGreater(s['decision']['checks'][k]['margin_mm'],0.)
        for k,v in plan['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)


    def test_sealed_bites(self):
        folder = live.HOME/live.ID
        batch,physical,start,proof,scores,report = [read(folder/(k+'.json')) for k in
             ('registration','lock','audit/start','audit/lock','audit/scores','audit/summary')]
        self.assertEqual(live.PIN,sha(live.SPEC))
        self.assertEqual(batch['binding'],read(live.SPEC))
        self.assertEqual(start['protocol'],batch['binding'])
        self.assertEqual(batch['acquisition_sources'],start['sources'])
        self.assertEqual(batch['controllers'],read(live.HOME/live.previous.ID/'registration.json')['controllers'])
        self.assertEqual(batch['shutter'],physical['combined.lua'])
        self.assertEqual(sha(folder/'registration.json'),start['registration'])
        self.assertEqual(physical['registration.json'],start['registration'])
        self.assertEqual(start['lock'],sha(folder/'lock.json'))
        self.assertEqual(start['lock'],report['physical'])
        self.assertEqual(sha(folder/'audit/start.json'),proof['start'])
        self.assertEqual(sha(folder/'audit/lock.json'),report['lock'])
        self.assertEqual(sha(folder/'audit/scores.json'),report['scores'])
        self.assertEqual(list(scores),live.SLOTS)
        for k,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/k),pin,k)
        for k,v in grade.summarize(scores).items():
            self.assertEqual(report[k],v)
        self.assertFalse(report['cut_authority'] or report['qualification'] or report['advance_authority'])
        self.assertEqual(report['passed'],report['bite_passed'] and report['excursion_timely']==4)
        for name,g in scores.items():
            self.assertIn(name+'/uncut.json',physical)
            self.assertIn(name+'/final.json',physical)
            self.assertEqual(bool(g['arrival']),name+'/advanced.npz' in physical)
            self.assertEqual(g['closures'],int(g['bite'] is not None))
            if g['bite'] is not None:
                evidence = g['bite']
                self.assertEqual(g['support']['steps'],203)
                self.assertTrue(g['opening']['accepted'] and g['arrival']['accepted'])
                self.assertEqual(g['arrival']['stamp'],evidence['events'][0]['t'])
                self.assertAlmostEqual(evidence['stamp']-g['arrival']['stamp'],.40)
                self.assertEqual(len(evidence['events']),1)
                for arm in ('psm1','psm3'):
                    grip = g['support'][arm]
                    self.assertGreaterEqual(grip['retained'],3)
                    self.assertGreaterEqual(grip['deepest_mm'],2.5)
                    self.assertGreaterEqual(grip['min_deep_nodes'],2)
                if evidence['passed']:
                    self.assertTrue(g['stroke']['actual']['exact_three'])
                    self.assertEqual(evidence['lost'],[[11,12],[11,36],[35,36],[35,60],[59,60],[59,84]])
                    self.assertEqual(evidence['lost'],g['stroke']['actual']['lost'])
                    self.assertEqual(evidence['native_cut']+evidence['seam'],6)
                    self.assertEqual(evidence['unexpected'],[])
                    self.assertLessEqual(evidence['front_mm'],.40)
                    self.assertLess(g['arrival']['tip_mm'],.05)
                    self.assertLess(g['arrival']['decision']['change_mm'],.05)
            else:
                self.assertLessEqual(g['support']['steps'],195)
        damaged = deepcopy(scores)
        damaged[live.SLOTS[-1]]['bite'] = None
        self.assertFalse(grade.summarize(damaged)['bite_passed'])
        damaged.pop(live.SLOTS[-1])
        with self.assertRaises(ValueError):
            grade.summarize(damaged)


if __name__=='__main__':
    unittest.main()
