"""Stationary opening is independent of the previous batch and grants no further command."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_first_open as exp
from run_phase4_first_open import gate,grade,check,read,sha


class FirstOpen(unittest.TestCase):
    def test_native_guard_only_one_opening(self):
        world = object.__new__(exp.World)
        world.index,world.cutter,world.armed_verb = {'psm2':2},'psm2',.5
        with patch.object(exp.sync.monitor.Synchronous,'call',return_value=True) as send:
            with self.assertRaises(ValueError):
                world.call('setGrip',2,.5)
            proofs = []
            for bad in (0.,.3):
                world.opening = lambda:proofs.append('bad')
                with self.assertRaises(ValueError):
                    world.call('setGrip',2,bad)
                self.assertIsNone(world.opening)
            world.opening = lambda:proofs.append('ok')
            self.assertTrue(world.call('setGrip',2,.5))
            self.assertEqual(proofs,['ok'])
            self.assertTrue(world.spent)
            for args in [('setGrip',2,0.),('setGrip',2,.5),('setGrip',1,0.),('setRCMTarget',2)]:
                with self.assertRaises(ValueError):
                    world.call(*args)
            with self.assertRaises(ValueError):
                world.command('psm2')
            with self.assertRaises(ValueError):
                world.tool_command('psm2')
            send.assert_called_once_with('setGrip',2,.5)

    def test_arm_state(self):
        base = {n:dict(q=[0.]*6,joints=[0.,0.]) for n in ('psm1','psm2','psm3')}
        open_state = deepcopy(base)
        open_state['psm2']['joints'] = [.5,.5]
        gate.stationary(base,open_state)
        for name,k in [('psm1','q'),('psm2','q'),('psm3','q'),('psm2','joints')]:
            bad = deepcopy(open_state)
            bad[name][k][0] += .00001
            with self.assertRaises(ValueError):
                gate.stationary(base,bad)

    def test_open_frame(self):
        stamp = 12.
        q = [0.]*6
        ticket = dict(exposures=['1'*64],review=['2'*64,'3'*64],q=q,stamp=stamp-.15)
        result = dict(jaw='open',observed=True,bound=True,digest='4'*64,width=21,samples=220,
                      tip_m=[0.,0.,.12])
        row = dict(stamp=stamp,steps=180,q=q,jaws=[.5,.5],digest=result['digest'],
                   shutter=dict(stamp=stamp,serial=9),call=dict(late=False,ms=15.,result=result))
        pose = np.eye(3,4)
        pose[2,3] = .12
        args = ticket,[0.,0.,.12],SimpleNamespace(pose=lambda q:pose),dict(cam_R=np.eye(3),cam_t=[0.]*3)
        good = gate.inspect(row,*args)
        self.assertTrue(gate.valid(good,200.))
        self.assertFalse(gate.valid(good,200.01))
        self.assertFalse(gate.valid(dict(good,encoder_mm=.401),150.))
        self.assertFalse(gate.valid(dict(good,entrance_mm=.401),150.))
        self.assertFalse(gate.valid(None,50.))
        for data in (dict(steps=179),dict(stamp=12.05),dict(q=[.1]*6),dict(jaws=[.5,0.]),
                     dict(shutter=dict(stamp=stamp,serial=8)),dict(call=dict(row['call'],late=True))):
            with self.assertRaises(ValueError):
                gate.inspect(dict(row,**data),*args)
        for data in (dict(observed=False),dict(jaw='closed'),dict(width=22),dict(samples=219),
                     dict(digest='1'*64),dict(digest='2'*64),dict(bound=False)):
            packet = dict(result,**data)
            with self.assertRaises(ValueError):
                gate.inspect(dict(row,digest=packet['digest'],call=dict(row['call'],result=packet)),*args)

    def test_one_commit_per_trial(self):
        interlock = gate.Interlock()
        state = SimpleNamespace(aligned=True,index=8,pending=None,complete=False,stopped=False,
                                base=SimpleNamespace(target=[1]),stamp=11.)
        pair = dict(accepted=False,committed=False)
        accept = SimpleNamespace(status='UNCUT',closures=0)
        with patch.object(gate,'reference',return_value=1),patch.object(gate,'proposal',return_value=7):
            interlock.reconcile = lambda *args:accept
            interlock.witness(SimpleNamespace(phase='advance'),pair)
            pair.update(accepted=True,committed=True)
            self.assertEqual(interlock.take(pair,{},11.,[],state,[1]),7)
            self.assertTrue(state.stopped)
            with self.assertRaises(ValueError):
                interlock.take(pair,{},11.,[],state,[1])
            with self.assertRaises(ValueError):
                gate.Interlock().take(pair,{},11.,[],state,[1])
            with self.assertRaises(ValueError):
                interlock.witness(SimpleNamespace(phase='advance'),pair)
        with self.assertRaises(ValueError):
            gate.proposal(pair,{},11.,[0]*6)



    def test_registered_exposures_and_results(self):
        path = exp.HOME/exp.ID
        start,batch,lock,proof,grades,summary = [read(path/k) for k in (
            'audit/start.json','registration.json','lock.json','audit/lock.json',
            'audit/scores.json','audit/summary.json')]
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(start['protocol'],read(exp.SPEC))
        self.assertEqual(batch['binding'],start['protocol'])
        self.assertEqual(start['sources'],batch['acquisition_sources'])
        self.assertEqual(start['registration'],sha(path/'registration.json'))
        self.assertEqual(start['registration'],lock['registration.json'])
        self.assertEqual(start['lock'],sha(path/'lock.json'))
        self.assertEqual(start['lock'],summary['physical'])
        self.assertEqual(proof['start'],sha(path/'audit/start.json'))
        self.assertEqual(summary['lock'],sha(path/'audit/lock.json'))
        self.assertEqual(summary['scores'],sha(path/'audit/scores.json'))
        self.assertEqual(batch['shutter'],lock['combined.lua'])
        self.assertEqual(batch['controllers'],read(exp.PRIOR/'registration.json')['controllers'])
        for k,v in start['sources'].items():
            self.assertEqual(sha(ROOT/k),v,k)
        for k,v in grade.summarize(grades).items():
            self.assertEqual(summary[k],v)
        for n,g in grades.items():
            self.assertFalse(g['closures'] or g['confirmed'] or g['returned'])
            keys = list(g['observations'])
            self.assertEqual(keys,list(gate.PREFIX[:len(keys)]))
            for k in keys:
                self.assertIn(n+'/'+k+'.npz',lock)
            self.assertEqual(bool(g['opening']),n+'/open.npz' in lock)
            if g['opening']:
                self.assertTrue(g['binding']['accepted'] and g['aligned'] and len(keys)==8)
                self.assertEqual(g['support']['steps'],180)
            else:
                self.assertLessEqual(g['support']['steps'],177)
            if not (g['binding'] and g['binding']['accepted']):
                self.assertFalse(g['approached'] or g['opening'])
                self.assertLessEqual(g['support']['steps'],144)
        self.assertFalse(summary['qualification'] or summary['cut_authority'] or summary['advance_authority'])
        missing = deepcopy(grades)
        missing.pop(exp.SLOTS[-1])
        with self.assertRaises(ValueError):
            grade.summarize(missing)


if __name__=='__main__':
    unittest.main()
