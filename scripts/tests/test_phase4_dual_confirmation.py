"""Regression tests for the additional optical veto and the two independent confirmation pairs."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k)
                for k in ('task','analysis','tests','vision','learn','build')]
import run_phase4_dual_confirmation_v1 as run
from run_phase4_dual_confirmation_v1 import dual,HOME,read,sha
import phase4_dual_confirmation_audit as audit


def view(label,images=None):
    return dict(images=images,authority=False,missing=4,
                uncertainty=dict(authority=False,labels=dict(combined=label)))


def event(transition):
    pull = transition=='RECOVER_TENSION'
    return dict(transition=transition,action='would_pull' if pull else 'in_band',
                requested_m=.0003 if pull else 0.,micro_m=[.00015,.00015] if pull else [])


def sample():
    origin = ['arrival','park','wide']
    tags = ['recovery_0','recovery_1']
    d = dict(observations=dict(arrival=dict(digest=origin[0])),second_park=dict(digest=origin[1]),
             split_wide_0=dict(digest=origin[2]),recovery=dict(complete=True,observed=tags),dual_evidence={})
    for j,key in enumerate(tags,1):
        s = dual.key(j)
        names = origin+[key,s]
        d[key] = dict(digest=key,consumed=True,steps=353+j,arms={'grip':3},
                      decision=event('CONFIRM_SECOND_READ' if j==1 else 'COMPLETE'))
        d[s] = dict(digest=s,paired_digest=key)
        d['dual_evidence'][key] = dict(view=view('quiet',names),accepted=True,tick=353+j,wide=s)
    return d


class DualConfirmation(unittest.TestCase):
    def test_original_and_additional_interlocks(self):
        for label in ('inward','outward','quiet','unresolved'):
            v = view(label)
            self.assertFalse(dual.match(None,v))
            pull = event('RECOVER_TENSION')
            self.assertEqual(dual.match(pull,v),label=='inward')
            self.assertFalse(dual.match(dict(pull,action='overstretch_veto'),v))
            self.assertFalse(dual.match(dict(pull,requested_m=0.),v))
            for stage in ('CONFIRM_SECOND_READ','COMPLETE'):
                check = event(stage)
                self.assertEqual(dual.match(check,v),label=='quiet')
                self.assertFalse(dual.match(dict(check,action='missing'),v))
                self.assertFalse(dual.match(dict(check,micro_m=[.001]),v))
        with self.assertRaisesRegex(ValueError,'changed optical'):
            dual.match(None,dict(view('quiet'),authority=True))

    def test_fresh_confirmation_requires_two_pairs_and_unchanged_pose(self):
        d = sample()
        dual.confirmed(d)
        for change in ('pose','tick','same','wrong','missing','veto','consumed','id'):
            row = deepcopy(d)
            latest = row['recovery_1']
            proof = row['dual_evidence']['recovery_1']
            if change=='pose':
                latest['arms']['grip'] = 2
            if change=='tick':
                latest['steps'] = proof['tick'] = 356
            if change=='same':
                row['split_wide_2']['digest'] = proof['view']['images'][-1] = 'split_wide_1'
            if change=='wrong':
                latest['decision'] = event('RECOVER_TENSION')
            if change=='missing':
                proof['view']['uncertainty']['labels']['combined'] = 'unresolved'
            if change=='veto':
                proof['accepted'] = False
            if change=='consumed':
                latest['consumed'] = False
            if change=='id':
                proof['view']['images'][1] = 'old'
            with self.subTest(change=change),self.assertRaises(ValueError):
                dual.confirmed(row)
        for index in (True,-1,9):
            with self.assertRaisesRegex(ValueError,'wrong confirmation'):
                dual.key(index)

    def test_active_pairs_reuse_only_the_requested_stimulus(self):
        cfg = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertTrue(set(cfg['controls']).isdisjoint(cfg['calibration']))
        self.assertEqual(cfg['scenarios'],['relax_large']*4)
        batch = read(HOME/run.previous.ID/'registration.json')
        batch['stage'] = run.ID
        batch['binding']['dual_confirmation'] = cfg
        jobs = run.conditions(batch)
        self.assertEqual(list(jobs),list(run.SLOTS))
        for k,p in zip(run.SLOTS,cfg['controls'],strict=True):
            old = read(HOME/p/'registration.json')
            self.assertEqual(jobs[k],run.previous.conditions(old)[k])
            self.assertEqual(run.bridge.fixture.recipe(jobs[k]),run.bridge.fixture.RAMP)
        training = read(HOME/'phase4_global_change_v1/scores.json')
        frames = [f for k in cfg['calibration'] for row in training[k].values() for f in row['frames']]
        self.assertEqual(len(frames),77)
        for m,radius in cfg['radii'].items():
            self.assertEqual(radius,max(abs(f['relative']['full']['mm']-f['results'][m]['mm']) for f in frames
                                        if f['results'][m]['mm'] is not None))
        root = HOME/'unused_optical_test'
        out = root/run.ID
        with (patch.object(run.bridge,'worker') as worker,
              patch.multiple(run,DATA=root,OUT=out,LUA=out/'combined.lua')):
            run.worker(24780,[])
            worker.assert_called_once_with(out,out/'combined.lua',24780,[])
        self.assertIsNot(run.bridge.Trial,dual.Trial)

    def test_entering_idle_or_earlier_shutter_never_skips_image(self):
        d = sample()
        self.assertEqual(audit.schedule(d),[('recovery_0','split_wide_1',1),('recovery_1','split_wide_2',2)])
        d.pop('split_wide_2')
        with self.assertRaisesRegex(ValueError,'different shutters'):
            audit.schedule(d)
