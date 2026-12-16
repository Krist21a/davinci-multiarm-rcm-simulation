"""A guarded pose permit applies once, only to the registered first open advance."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_first_advance_v2 as exp
from run_phase4_first_advance import read,sha,gate,grade,prior,previous
from types import SimpleNamespace


class FirstAdvance(unittest.TestCase):
    @staticmethod
    def world():
        world = object.__new__(exp.World)
        world.spent = True
        world.cutter = 'psm2'
        world.index = dict(psm2=2)
        world.armed_verb = None
        return world

    def test_only_registered_pose(self):
        q = np.arange(6,dtype=float)
        world = self.world()
        for name in ('setGrip','setToolPose','setRCMTarget','setToolTarget','homeRCM'):
            with self.assertRaises(ValueError):
                world.call(name,2,0.)
        with self.assertRaises(ValueError):
            world.tool_command('psm2',q)
        calls = []
        world.stroke = (q.copy(),lambda:calls.append(1))
        with self.assertRaises(ValueError):
            world.tool_command('psm2',q+.000001)
        with self.assertRaises(ValueError):
            world.tool_command('psm2',q)
        self.assertFalse(calls)
        def atomic(w,arm,target,n):
            return w.call('setToolPose',w.index[arm],*map(float,target))
        with patch.object(exp.first.cut.SimWorld,'tool_command',atomic),patch.object(
                prior.World,'call',return_value=True) as submit:
            world.stroke = (q.copy(),lambda:calls.append(1))
            self.assertTrue(world.tool_command('psm2',q))
            self.assertTrue(world.advanced)
            world.stroke = (q.copy(),lambda:calls.append(2))
            with self.assertRaises(ValueError):
                world.tool_command('psm2',q)
            submit.assert_called_once_with('setToolPose',2,*map(float,q))
        self.assertEqual(calls,[1])

    def test_failed_readback_blocks_submission(self):
        def stale():
            raise ValueError('expired')
        world = self.world()
        world.commit_pose = ((2,1.),stale)
        with patch.object(prior.World,'call') as submit:
            for _ in range(2):
                with self.assertRaises(ValueError):
                    world.call('setToolPose',2,1.)
            self.assertIsNone(world.commit_pose)
            submit.assert_not_called()

    def test_work_lens_restarts_and_restores(self):
        info = dict(initial=exp.lens.NORMAL,final=exp.lens.NORMAL,seconds=dict.fromkeys(exp.lens.CLOCKS,.001))
        exp.session(info,10)
        with self.assertRaises(ValueError):
            exp.session(info,9)
        for key in ('initial','final'):
            with self.assertRaises(ValueError):
                exp.session(dict(info,**{key:exp.lens.WORK}),10)
        self.assertEqual(exp.lens.SHOTS,9)

    def test_strain_history_stays_separate(self):
        tracking,images = [1,2],{}
        fields = dict.fromkeys(('w','port','data','batch','r','raw','limits','open_interlock','open_reader'))
        trial = SimpleNamespace(**fields,frames=tracking,open_images=images)
        def capture(view,model,rng,advanced):
            view.frames['advanced' if advanced else 'open'] = 1
            tracking.append(3)
        with patch.object(exp,'EXPOSE',capture):
            exp.expose(trial,None,None)
            exp.expose(trial,None,None,True)
            self.assertIs(trial.frames,tracking)
            self.assertEqual(trial.frames,[1,2,3,3])
            self.assertEqual(trial.open_images,dict(open=1,advanced=1))
            trial.frames = {}
            with self.assertRaises(ValueError):
                exp.expose(trial,None,None)

    def test_advanced_view_is_fresh_and_independent(self):
        station = dict(cam_R=np.eye(3).tolist(),cam_t=[0.,0.,0.])
        tip = [0.,.002,.13]
        far = [0.,.010,.13]
        q = [0.]*6
        stamp = 9.75
        model = SimpleNamespace(pose=lambda _:np.column_stack((np.eye(3),tip)))
        plan = dict(projection=dict(hypothetical_q=q,travel_mm=2.,target_m=tip),tip=[0.,0.,.13],
                    encoder_mm=.01,entrance_mm=.02,v=[0.,1.,0.])
        opened = dict(stamp=9.,consumed=True,digest='a'*64,ms=195.,decision=plan,jaws=[.5,.5],
                      shutter=dict(sensor=4),call=dict(result=dict(edge_m=far)))
        packet = dict(bound=True,digest='b'*64,observed=True,jaw='open',samples=222,width=14,tip_m=tip,
                      edge_m=far,profiles=dict(station=dict(valid=True),original=dict(valid=False)))
        row = dict(stamp=stamp,steps=195,digest=packet['digest'],q=q,jaws=[.5,.5],
                   shutter=dict(sensor=4,stamp=stamp,serial=10),call=dict(result=packet,late=False,ms=64.))
        def inspect(r):
            return exp.arrival(r,opened,station,model,['c'*64])
        self.assertEqual(inspect(row)['travel_mm'],2.)
        for changed in (dict(steps=194),dict(stamp=9.),dict(q=[.01]*6),dict(jaws=[0.,0.]),
                        dict(shutter=dict(row['shutter'],serial=9)),dict(call=dict(row['call'],late=True))):
            with self.assertRaises(ValueError):
                inspect(dict(row,**changed))
        for changed in (dict(digest='a'*64),dict(digest='c'*64),dict(bound=False),dict(observed=False),
                        dict(edge_m=[0.,.012,.13]),dict(tip_m=[0.,.0025,.13]),
                        dict(profiles=dict(original=dict(valid=True),station=dict(valid=True)))):
            bad = dict(packet,**changed)
            with self.assertRaises(ValueError):
                inspect(dict(row,digest=bad['digest'],call=dict(row['call'],result=bad)))

    def test_schedule(self):
        plan = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        parent = read(previous.SPEC)
        for k in ('views','slots','camera','review','response','profile'):
            self.assertEqual(plan[k],parent[k])
        self.assertGreaterEqual(plan['seed_base'],parent['seed_base']+4)
        self.assertEqual(plan['entrance'],sha(exp.HOME/exp.transfer.ID/'summary.json'))
        self.assertEqual(plan['previous'],sha(exp.HOME/previous.ID/'audit/summary.json'))

    def test_registered_exposures_and_results(self):
        path = exp.HOME/exp.ID
        start,batch,lock,proof,grades,summary = [read(path/k) for k in (
            'audit/start.json','registration.json','lock.json','audit/lock.json',
            'audit/scores.json','audit/summary.json')]
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(start['protocol'],read(exp.SPEC))
        self.assertEqual(batch['binding'],start['protocol'])
        stop = batch['interruption']
        self.assertEqual(stop['registration'],start['protocol']['interrupted'])
        self.assertEqual(list(stop['results']),exp.SLOTS)
        for r in stop['results'].values():
            self.assertEqual((r['phase'],r['steps'],r['poses'],r['closures']),('reference',129,0,0))
        self.assertEqual(start['sources'],batch['acquisition_sources'])
        self.assertEqual(start['registration'],sha(path/'registration.json'))
        self.assertEqual(start['registration'],lock['registration.json'])
        self.assertEqual(start['lock'],sha(path/'lock.json'))
        self.assertEqual(start['lock'],summary['physical'])
        self.assertEqual(proof['start'],sha(path/'audit/start.json'))
        self.assertEqual(summary['lock'],sha(path/'audit/lock.json'))
        self.assertEqual(summary['scores'],sha(path/'audit/scores.json'))
        self.assertEqual(batch['shutter'],lock['combined.lua'])
        self.assertEqual(batch['controllers'],read(exp.HOME/previous.ID/'registration.json')['controllers'])
        self.assertEqual(start['protocol']['profile'],exp.optical.station.PIN)
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in grade.summarize(grades).items():
            self.assertEqual(summary[k],v)
        for n,g in grades.items():
            self.assertFalse(g['closures'] or g['confirmed'] or g['returned'])
            if g['opening'] and g['opening']['passed']:
                row = g['opening']
                self.assertTrue(row['matched'] and row['observed'] and row['accepted'])
                self.assertLessEqual(row['ms'],200.)
                self.assertLessEqual(row['coarse_mm'],.4)
                self.assertLess(row['tip_mm'],.05)
                self.assertEqual(row['jaw'],'open')
            keys = list(g['observations'])
            self.assertEqual(keys,list(gate.PREFIX[:len(keys)]))
            for k in keys:
                self.assertIn(n+'/'+k+'.npz',lock)
            self.assertEqual(bool(g['opening']),n+'/open.npz' in lock)
            if g['opening']:
                self.assertTrue(g['binding']['accepted'] and g['aligned'] and len(keys)==8)
                self.assertEqual(g['support']['steps'],195 if g['arrival'] else 180)
                self.assertEqual(n+'/advanced.npz' in lock,bool(g['arrival']))
                self.assertEqual(bool(g['arrival']),bool(g['stroke']))
                if g['stroke'] and g['stroke']['passed']:
                    self.assertLessEqual(g['stroke']['travel_mm'],3.)
                    self.assertTrue(g['stroke']['actual']['exact_three'] and g['stroke']['predicted']['passed'])
                    self.assertGreater(g['stroke']['room_mm'],0.)
                if g['arrival'] and g['arrival']['passed']:
                    self.assertTrue(g['arrival']['matched'] and g['arrival']['accepted'])
                    self.assertLess(g['arrival']['tip_mm'],.05)
                    self.assertLessEqual(g['arrival']['ms'],200.)
            else:
                self.assertLessEqual(g['support']['steps'],177)
            if not (g['binding'] and g['binding']['accepted']):
                self.assertFalse(g['approached'] or g['opening'])
                self.assertLessEqual(g['support']['steps'],144)
        self.assertFalse(summary['qualification'] or summary['cut_authority'] or summary['advance_authority'])
        missing_open = deepcopy(grades)
        missing_open[exp.SLOTS[0]]['opening'] = None
        self.assertFalse(grade.summarize(missing_open)['advance_passed'])
        missing = deepcopy(grades)
        missing.pop(exp.SLOTS[-1])
        with self.assertRaises(ValueError):
            grade.summarize(missing)


if __name__=='__main__':
    unittest.main()
