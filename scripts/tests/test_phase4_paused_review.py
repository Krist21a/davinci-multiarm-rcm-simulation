"""Only complete, same-instant paired reads may be scored independently of host speed."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_field_step_v2 as exp
import phase4_field_step_interrupted as incomplete
import phase4_paused_review as dev
from importlib.util import module_from_spec,spec_from_file_location
from test_phase4_review_veto import example,advance,MODELS,CFG,Veto,fsm

# Exercise the receipt checks without importing the separate GPU runtime.
spec = spec_from_file_location('isolated_review',dev.WORKER)
worker = module_from_spec(spec)
with patch.dict(sys.modules,phase4_distal_review_worker=SimpleNamespace(Endpoint=object,transport=None)):
    spec.loader.exec_module(worker)


class Timing(unittest.TestCase):
    def test_interrupted_history(self):
        prior = exp.previous
        root = exp.HOME/prior.ID
        data = exp.read(root/'interruption.json')
        self.assertEqual(exp.sha(root/'interruption.json'),exp.read(exp.SPEC)['previous'])
        self.assertEqual(data['installation'],exp.sha(exp.HOME/(prior.ID+'_install')/'check.json'))
        self.assertEqual(data['spec'],exp.sha(prior.SPEC))
        self.assertEqual(data['archiver'],exp.sha(Path(incomplete.__file__)))
        self.assertEqual(data['files']['registration.json'],exp.sha(root/'registration.json'))
        self.assertEqual([s['status'] for s in data['slots'].values()],
                         ['rejected','rejected','interrupted_after_preload','not_started'])
        self.assertFalse(data['verified'] or data['resume'] or data['qualification'])
        self.assertEqual(exp.PIN,exp.sha(exp.SPEC))

    def test_signed_gate_unchanged(self):
        before = dev.bridge.Camera,dev.paired.reconcile
        gate = dev.PausedVeto(MODELS,CFG)
        for i in range(5):
            pair = example(i)
            pair['call'].update(ms=312.,ready_ms=350.,late=True)
            pair['row'].update(wall_ms=260.,ready_to_reply_ms=300.,observer_wall_ms=230.)
            evidence = deepcopy(pair)
            metrics = dev.clocks(pair['row'],pair['call'])
            self.assertEqual(metrics['wide_action_200_ms'],'timeout')
            self.assertEqual(metrics['narrow_decision_200_ms'],'UNKNOWN')
            self.assertFalse(metrics['individual_200_ms'])
            if not i:
                with dev.development(),self.assertRaises(fsm.Stop):
                    Veto(MODELS,CFG).reconcile(**pair)
            self.assertEqual(gate.reconcile(**pair).prefix,(0,3,5,7,9)[i])
            self.assertEqual(pair,evidence)
            if i!=4:
                advance(gate)
        self.assertEqual((dev.bridge.Camera,dev.paired.reconcile),before)

    def test_no_fabrication_or_retry(self):
        for case in ('stale','late','malformed','duplicate','unbound','disagreement'):
            pair = example(0)
            pair['call'].update(ms=290.,ready_ms=310.,late=True)
            if case=='stale':
                pair['row']['attempt_at_pause'] = 2
            elif case=='late':
                pair['call']['late'] = False
            elif case=='malformed':
                pair['row']['observer_wall_ms'] = float('nan')
            elif case=='duplicate':
                pair['wide_hash'] = pair['narrow_hash']
            elif case=='unbound':
                pair['call']['result']['bound'] = False
            else:
                pair['row']['certificate'] = 'UNKNOWN'
            gate = dev.PausedVeto(MODELS,CFG)
            with self.assertRaises(fsm.Stop):
                gate.reconcile(**pair)
            self.assertEqual(gate.phase,'stopped')

    def test_real_packet_required(self):
        obj = dict(state='READ',tick=4,epoch=0,reference=True)
        msg = dict(obj,action='timeout',raw_action='UNCUT',certificate='UNCUT',wall_ms=226.)
        pending = dict(obj,eligible=False,value=dict(token='measured'))
        for invalid in (dict(tick=5),dict(certificate='UNKNOWN'),dict(wall_ms=190.),dict(state='HOLD')):
            self.assertEqual(worker.functional(obj,dict(msg,**invalid),pending)['action'],'timeout')
            self.assertFalse(pending['eligible'])
        self.assertEqual(worker.functional(obj,msg,None)['action'],'timeout')
        self.assertEqual(worker.functional(obj,msg,pending)['action'],'UNCUT')
        self.assertTrue(pending['eligible'])
        self.assertEqual(msg['action'],'timeout')

    def test_narrow_fault_stays_latched(self):
        camera = dev.Camera.__new__(dev.Camera)
        camera.buffer = (np.zeros(10),)
        camera.fault = False
        camera.proc = SimpleNamespace(stdin=None,stdout=None)
        packet = (np.ones(10),)
        result = dict(digest=dev.optics.fingerprint(packet),bound=True,decision='UNCUT')
        with (patch.object(dev.bridge,'write'),patch.object(dev.bridge,'receive',side_effect=[
                dict(result),dict(result,bound=False),dict(result)]),
              patch.object(dev,'perf_counter_ns',side_effect=[0,300000000,0,10000000,0,10000000])):
            first = camera.read(packet)
            self.assertTrue(first['late'] and first['result']['bound'])
            self.assertFalse(camera.read(packet)['result']['bound'])
            self.assertFalse(camera.read(packet)['result']['bound'])
