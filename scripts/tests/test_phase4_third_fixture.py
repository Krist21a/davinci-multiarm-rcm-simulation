"""Pair integrity, calibration stops and replay of post-third optical evidence."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k)
                for k in ('task','analysis','tests','vision','learn','build')]
import run_phase4_third_fixture_v3 as run
import phase4_third_fixture_audit as audit
from phase4_third_fixture_audit import HOME,read,sha,eye
from run_phase4_third_fixture_v3 import fixture


class ThirdFixture(unittest.TestCase):
    def test_parent_camera_command_and_disjoint_worker_outputs(self):
        self.assertTrue(callable(fixture.World.command))
        self.assertIs(fixture.World.command,fixture.base.World.command)
        self.assertIsNone(fixture.World.fixture_command)
        self.assertNotEqual(run.OUT,run.previous.OUT)
        self.assertEqual(run.LUA.parent,run.OUT)
        self.assertEqual(run.STAGE.name,run.ID+'_stage')
        root = HOME/'unused_optical_test'
        out = root/run.ID
        with (patch.object(run.live,'worker') as launch,
              patch.multiple(run,DATA=root,OUT=out,LUA=out/'combined.lua')):
            run.worker(24780,[])
            launch.assert_called_once_with(run.OUT,run.LUA,24780,[])
        with patch.multiple(run,OUT=run.previous.OUT,LUA=run.previous.LUA):
            with self.assertRaisesRegex(ValueError,'fresh shutter'):
                run.worker(24780,[])

    def test_bounded_independent_targets_and_feedback(self):
        initial = np.stack([np.eye(3,4)]*2)
        initial[1,0,3] = .016
        u = np.array([1.,0.,0.])
        for order,signs in zip(fixture.ORDERS,audit.SIGNS,strict=True):
            for n in range(7):
                travel = fixture.distances(order,n)
                np.testing.assert_allclose(travel,np.asarray(signs)*n*.000025)
                pose = initial.copy()
                pose[:,:,3] = fixture.targets(initial,u,travel)
                reading = fixture.feedback(initial,u,travel,pose)
                np.testing.assert_allclose(reading['displacement_mm'],np.asarray(signs)*n*.025,atol=1.e-11)
                pose[0,1,3] += .00002
                with self.assertRaisesRegex(ValueError,'incorrect fixture'):
                    fixture.feedback(initial,u,travel,pose)
        for i in (-1,7,False):
            with self.assertRaisesRegex(ValueError,'fixture index'):
                fixture.distances('both_out',i)
        with self.assertRaisesRegex(ValueError,'invalid travel'):
            fixture.targets(initial,u,[.000025,.000100])

    def test_guard_rejects_unmatched_command_and_early_step(self):
        world = object.__new__(fixture.World)
        world.testing = True
        world.locked = True
        with self.assertRaisesRegex(ValueError,'incomplete support'):
            world.steps(2)
        with self.assertRaisesRegex(ValueError,'unbound third-park'):
            world.support('psm3',[0.]*6,fixture.Instant(0.,463,0,0))
        park = {k:dict(jaw=0.,joints=[1],q=[0.]*6) for k in ('psm1','psm2','psm3')}
        for arm in park:
            changed = deepcopy(park)
            changed[arm]['jaw'] += .1
            with self.assertRaisesRegex(ValueError,'cutter or jaws changed'):
                audit.checked_arms(changed,park)

    def test_reject_changed_cut_topology(self):
        uncut = np.zeros((1219,3),int)
        uncut[:,2] = 1
        for i in range(14):
            x = (i//2)*24+11
            uncut[i,:2] = x,x+(1,25)[i%2]
        final = uncut.copy()
        final[:14,2] = 0
        events = [dict(constraints=n,arm='psm2',from_angle=.5,to_angle=0.) for n in (6,4,4)]
        result = dict(tissue=dict(torn=0,cut=14,seam_releases=0,cut_events=events),checkpoints={})
        for k,n in zip(('visual_bite','visual_second_park','visual_third_park','third_fixture_closed'),
                       (3,5,7,7),strict=True):
            result['checkpoints'][k] = dict(stats=dict(torn=0),edges=dict(prefix_rows=n,
                farthest_row_end=n,farthest_partial_row_end=n,newly_dead_edges=2*n))
        self.assertEqual(len(audit.edge_audit(uncut,final,result)),14)
        final[0,2] = 1
        final[14,2] = 0
        with self.assertRaisesRegex(ValueError,'off-centre'):
            audit.edge_audit(uncut,final,result)

    def test_archived_optical_pairs_and_alarms(self):
        p = HOME/run.ID
        q = p/'fixture'
        self.assertEqual(sha(p/'lock.json'),'18ca62f2a4859d23f1d261a884f3e2abdbb4ba44ca55ec9c0052877b974b4fdc')
        self.assertEqual(sha(q/'lock.json'),'f75ab5420f1372c8c2f0c4eb6977fb4c0a51b5cc4940a0fe1c1138da688f6f98')
        self.assertEqual(sha(q/'summary.json'),'5c563f1d3a185e76bb6d6f1402455792c1f48e839f8936c98f845ce51abdeb7f')
        cfg = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(read(p/'registration.json')['binding']['third_fixture'],cfg)
        self.assertEqual(read(p/'lock.json')['registration.json'],sha(p/'registration.json'))
        self.assertEqual(cfg['orders'],list(audit.ORDERS))
        setup = read(q/'start.json')
        self.assertEqual(read(q/'lock.json')['start'],sha(q/'start.json'))
        self.assertEqual(setup['physical'],sha(p/'lock.json'))
        self.assertEqual(setup['methods'],list(eye.METHODS))
        self.assertEqual(setup['protocol'],sha(run.SPEC))
        for k,digest in setup['inputs'].items():
            self.assertEqual(sha(run.ROOT/k),digest)
        rows = read(q/'scores.json')
        stats = audit.summarize(rows)
        self.assertEqual(dict(stats,physical=sha(p/'lock.json'),lock=sha(q/'lock.json'),
                              scores=sha(q/'scores.json')),read(q/'summary.json'))
        self.assertEqual((stats['attempts'],stats['paired'],stats['negatives']),(4,4,16))
        self.assertEqual((stats['closures'],stats['steps'],stats['samples']),(12,1900,48))
        self.assertGreaterEqual(stats['min_deep'],2)
        self.assertLess(stats['worst_slip_mm'],.15)
        self.assertFalse(stats['authority'] or stats['autonomous_completions'] or
                         stats['qualification'] or stats['independent_trials'])
        self.assertTrue(stats['fixture_passed'])
        for name,item in rows.items():
            self.assertTrue(item['pair']['matched'])
            self.assertEqual(item['pair']['different'],[])
            self.assertTrue(all(item['pair']['replayed'].values()))
            self.assertEqual(item['views']['third_park']['images'][0],item['views'][audit.KEY]['images'][0])
            self.assertNotEqual(item['views']['third_park']['images'][1],item['views'][audit.KEY]['images'][1])
        metrics = stats['screens'][audit.KEY]['metrics']
        self.assertEqual(metrics['optical']['correct'],1)
        for key in ('jaw_axis','fraction_transverse'):
            self.assertEqual(metrics[key]['correct'],3)
            self.assertEqual(metrics[key]['false_clear'],1)
        right = rows[audit.SLOTS[2]]['views'][audit.KEY]
        self.assertEqual(right['reference']['action'],'overstretch_veto')
        self.assertTrue(all(m['action']=='in_band' for m in right['methods'].values()))
        x = rows[audit.SLOTS[1]]
        x['pair']['replayed']['jaw_axis'] = False
        self.assertFalse(audit.summarize(rows)['fixture_passed'])
        x['pair']['replayed']['jaw_axis'] = True
        x['views'][audit.KEY]['negatives'] = 1
        with self.assertRaisesRegex(ValueError,'missing prediction'):
            audit.summarize(rows)
        rows.popitem()
        with self.assertRaisesRegex(ValueError,'missing attempt'):
            audit.summarize(rows)
