"""The staged negative controls can observe but can never reopen the cutter."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p)
                for p in ('task','analysis','tests','vision','learn','build')]
import run_phase4_stage_views_v1 as run
from run_phase4_stage_views_v1 import probe,HOME,read,sha
import phase4_stage_views_audit as audit
import phase4_shaft_transfer_audit as transfer
import phase4_stage_support_audit as support
from phase4_shaft_transfer_audit import eye


class StageViews(unittest.TestCase):
    def test_frozen_disturbance_signs_and_readback(self):
        initial = np.tile(np.eye(3,4),(2,1,1))
        initial[:,0,3] = [-.012,.012]
        u = np.array([1.,0.,0.])
        cfg = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(cfg['orders'],list(probe.ORDERS))
        self.assertEqual(cfg['exposures'],[390,396,402])
        self.assertFalse(cfg['authority'] or cfg['qualification'] or cfg['independent_trials'])
        for k,signs in zip(probe.ORDERS,cfg['outward_signs'],strict=True):
            for j in range(7):
                ds = probe.distances(k,j)
                np.testing.assert_allclose(ds,np.array(signs)*j*25.e-6)
                t = initial.copy()
                t[:,:,3] = probe.targets(initial,u,ds)
                proof = probe.feedback(initial,u,ds,t)
                np.testing.assert_allclose(proof['displacement_mm'],np.array(ds)*1000.)
                t[0,0,3] += .00002
                with self.assertRaises(ValueError):
                    probe.feedback(initial,u,ds,t)
        for bad in [True,7,-1,3.5]:
            with self.assertRaises(ValueError):
                probe.distances('hold',bad)
        with self.assertRaises(ValueError):
            probe.distances('left_out',1)
        with self.assertRaises(ValueError):
            probe.targets(initial,u,[.00015,.00015])

    def test_only_closed_approach_permits_a_fixture_transaction(self):
        with self.assertRaises(ValueError):
            probe.World.support(SimpleNamespace(testing=False),'psm1',[],None)
        t = object.__new__(probe.Trial)
        t.w,t.data = Mock(),dict(cycles={})
        with self.assertRaises(ValueError):
            t.stroke(3)
        t.w.update = t.w.pending = 0
        t.ensure = Mock(return_value={})
        t.data = dict(cycles={'2':dict(actions=[dict(after={})],reserve={})},
                      third_stage=dict(consumed=True))
        t.raw = [0]*390
        t.w.locked = False
        t.open_interlock = SimpleNamespace(veto=SimpleNamespace(phase='advance'))
        with self.assertRaises(ValueError):
            t.calibrate()
        self.assertEqual(t.open_interlock.veto.phase,'advance')

    def test_signed_command_and_monotone_calibration(self):
        cfg = read(transfer.protocol(transfer.FIT[0]))
        self.assertEqual(transfer.command(cfg,0,354),[0.,0.])
        self.assertEqual(transfer.command(cfg,0,366),[.15,.15])
        self.assertEqual(transfer.command(cfg,0,382),[.15,.15])
        with self.assertRaises(ValueError):
            transfer.command(cfg,0,365)
        m = eye.fit([(.04,.05),(-.08,-.10),(.079,.15),(.17,.20),(None,.25)])
        self.assertEqual(len(m['knots']),4)
        self.assertEqual(m['n'],4)
        for model in eye.METHODS:
            self.assertEqual(eye.project(0.,m,model),0.)
            self.assertIsNone(eye.project(None,m,model))
            for v in (.035,.105,1.):
                self.assertEqual(eye.project(-v,m,model),-eye.project(v,m,model))
            with self.assertRaises(ValueError):
                eye.project(float('nan'),m,model)
        with self.assertRaises(ValueError):
            eye.fit([(.1,.1)])
        q = eye.estimate({k:[None,0.] for k in eye.CHANNELS},{k:[m,m] for k in eye.CHANNELS})
        self.assertFalse(q['authority'])
        self.assertTrue(all(item['labels']['agreement']==['unresolved','quiet'] for item in q['methods'].values()))

    def test_quiet_width_does_not_certify_both_tools(self):
        good = dict(action='in_band')
        absolute = {k:good for k in ('full','right','left')}
        relative = dict(full=good)
        moves = {k:dict(sides=[.15,-.15]) for k in audit.METHODS}
        v = dict(measurements=moves,uncertainty=dict(labels=dict(combined='quiet')))
        j = dict(consistent=dict(local=True,width=True,joint=False),
                 stationary=False,negative_controls=8,authority=False)
        e = audit.classify(v,j,relative,absolute,[.15,-.15])
        self.assertTrue(e['correct'])
        self.assertFalse(e['reference'] or e['consistent']['joint'])
        self.assertEqual(e['expected'],['inward','outward'])
        self.assertEqual(audit.metrics([dict(e,read_ms=290.)])['shifting_quiet_width'],1)

    def test_support_without_tool_or_width_cancellation(self):
        judge = support.hypotheses
        shift = judge([.15,-.15],True,True)
        self.assertEqual(shift['label'],'quiet')
        self.assertFalse(shift['tests']['bilateral'] or shift['tests']['conservative'])
        pair = judge([.075,.075],True,True)
        self.assertEqual(pair['label'],'inward')
        self.assertFalse(pair['tests']['combined'])
        for sides in ([None,0.],[0.,None],[None,None]):
            result = judge(sides,True,True)
            self.assertEqual(result['label'],'unresolved')
            self.assertFalse(result['tests']['bilateral'] or result['tests']['conservative'])
        for sides in ([float('nan'),0.],[False,0.],[0.],[]):
            with self.assertRaises(ValueError):
                judge(sides,True,True)
        self.assertFalse(judge([0.,0.],False,False)['tests']['combined'])
        self.assertTrue(judge([0.,0.],True,False)['tests']['combined'])
        self.assertFalse(judge([0.,0.],True,False)['tests']['conservative'])
        with self.assertRaises(ValueError):
            judge([0.,0.],False,True)

    def test_replay_receipt_and_conservative_counts(self):
        folder = HOME/support.ID
        config,seal,rows,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'start.json'),seal['start'])
        self.assertEqual(sha(folder/'lock.json'),report['lock'])
        self.assertEqual(sha(folder/'scores.json'),report['scores'])
        self.assertEqual(config['parents'],support.PRIOR)
        for key,pin in config['inputs'].items():
            self.assertEqual(sha(run.ROOT/key),pin)
        for key,pin in config['parents'].items():
            self.assertEqual(sha(HOME/key/'summary.json'),pin)
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials'])
        self.assertEqual(report['routes'],dict(supplement=3,adjacent=1))
        self.assertEqual(report['reproduced'],4)
        self.assertEqual(list(rows),list(support.GROUPS))
        old = []
        for group,table in rows.items():
            entries = [x for seq in table.values() for x in seq]
            self.assertEqual(support.stats(entries),report['groups'][group])
            for x in entries:
                t = x['tests']
                self.assertEqual(t,support.hypotheses(x['sides'],t['local'],t['interval_local'])['tests'])
                self.assertFalse(x['authority'])
            if group!=run.ID:
                old.extend(entries)
        self.assertEqual(len(old),104)
        self.assertEqual(support.stats(old),report['history'])
        self.assertEqual(report['current'],report['groups'][run.ID])
        self.assertEqual(report['current']['n'],8)
        self.assertEqual(report['negatives'],248)

    def test_recompute_fixture_and_transfer_receipts(self):
        p,q = HOME/run.ID,HOME/transfer.ID
        f = p/'fixture'
        expected = read(f/'summary.json')
        gallery = read(q/'summary.json')
        self.assertEqual(sha(p/'lock.json'),expected['physical'])
        self.assertEqual(sha(p/'registration.json'),read(p/'lock.json')['registration.json'])
        self.assertEqual(sha(f/'start.json'),read(f/'lock.json')['start'])
        self.assertEqual(sha(f/'lock.json'),expected['lock'])
        self.assertEqual(sha(f/'summary.json'),gallery['paired'])
        self.assertEqual(sha(q/'lock.json'),gallery['history_lock'])
        self.assertEqual(sha(q/'paired/lock.json'),gallery['fresh'])
        self.assertEqual(sha(q/'paired/start.json'),read(q/'paired/lock.json')['start'])
        self.assertEqual(read(q/'paired/start.json')['visual'],expected['lock'])
        for folder in (q,f):
            for k,v in read(folder/'start.json')['inputs'].items():
                self.assertEqual(sha(run.ROOT/k),v)
        primary = read(f/'scores.json')
        for folder,fn,report,rows in [(f,audit.summarize,expected,primary),
                                    (q,transfer.summarize,gallery,read(q/'scores.json'))]:
            self.assertEqual(sha(folder/'scores.json'),report['scores'])
            fresh = fn(rows)
            self.assertEqual(fresh,{k:report[k] for k in fresh})
            self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials'])
        self.assertEqual(expected['attempts'],4)
        self.assertEqual(expected['autonomous_completions'],0)
        self.assertEqual(gallery['current']['n'],2*expected['comparisons']['n'])
        self.assertEqual(gallery['history']['n'],208)
        name = next(k for k,v in primary.items() if v['complete'])
        for k in ('tick','stale','different','thin','missing','side'):
            data = deepcopy(primary)
            r = data[name]
            x = r['rows'][2]
            if k=='tick':
                x['tick'] -= 1
            if k=='stale':
                x['images'] = r['rows'][1]['images']
            if k=='different':
                x['correct'] = not x['correct']
            if k=='thin':
                r['physical']['samples'][0]['psm1']['deep'] = 1
            if k=='missing':
                data.pop(name)
            if k=='side':
                x['arms'][0] += .20
            with self.subTest(k=k),self.assertRaises(ValueError):
                audit.summarize(data)
