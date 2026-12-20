"""Paired fourth-approach observations, preserved refusals and independent comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_approach_resume_v1 as run
import phase4_approach_resume_audit as audit
from run_phase4_approach_resume_v1 import HOME,ROOT,read,sha,history as live


def previous():
    p = HOME/'phase4_approach_baselines_v1'/'scores.json'
    return read(p)[run.first.ID]['probe_2_0'][audit.STAGE]


def proof():
    v = previous()['levels']['return']
    return dict(rim=v['bound'],normal=v['normal'],local=dict(current={'points':[]},accepted=True),
                spans={j:dict(accepted=True) for j in live.RETURNS})


class ApproachTests(unittest.TestCase):
    def test_program_and_parent_protocol(self):
        before = run.surface.measure,run.live.observe,run.live.verify
        with run.bound():
            self.assertIs(run.surface.measure,live.measure)
            self.assertIs(run.surface.Trial,live.Trial)
            self.assertIs(run.live.observe,run.stationary.observe)
            self.assertIs(run.live.verify,run.stationary.verify)
            self.assertEqual(run.trial.ID,run.ID)
        self.assertEqual(before,(run.surface.measure,run.live.observe,run.live.verify))
        old,new = read(run.first.SPEC),read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(sha(run.first.SPEC),run.first.PIN)
        self.assertTrue(all(new[k]==v for k,v in old.items() if k!='id'))
        for k in ('approach_parent','approach_baselines','approach_history','approach_screen'):
            p = HOME/new[k]/('dual' if k=='approach_parent' else '')
            self.assertEqual(new[k+'_pin'],sha(p/'summary.json'))
        self.assertEqual(new['comparison_ms'],200)
        self.assertFalse(new['qualification'] or new['independent_trials'])

    def test_long_displacement_and_readable_veto(self):
        y = proof()
        x = live.distant(y)
        self.assertTrue(x['accepted'])
        self.assertFalse(x['original'])
        self.assertLess(max(x['peaks']),.10)
        self.assertTrue(previous()['levels']['approach']['stable'])
        y['spans'][live.RETURNS[-1]]['accepted'] = False
        self.assertFalse(live.distant(y)['accepted'])
        y = proof()
        rim = y['rim']
        rim['levels']['outer']['left'][0]['distances']['peak'] += 3.
        with self.assertRaises(Exception):
            live.distant(y)
        rim['votes'] = live.envelope.evaluate(rim['levels'],rim['scale'],rim['pitch'])
        self.assertFalse(live.distant(y)['bound'])

    def test_no_veto_override_on_nonunique_points(self):
        y = proof()
        v = dict(distinct=False,mm=[.01,.04],mad=[.01,.02])
        m = dict(match=dict(accepted=True,forward=0),agreement_px=.2,mm=.08)
        y['local'] = dict(current=None,accepted=False,summary=v,direct=dict(distinct=True,normal=True),
                          stations=[deepcopy(m) for _ in range(3)])
        self.assertTrue(live.distant(y)['accepted'])
        for bad in (dict(distinct=True),dict(mad=[.001,.2]),dict(mm=[-.121,.01])):
            z = deepcopy(y)
            z['local']['summary'].update(bad)
            self.assertFalse(live.distant(z)['accepted'])
        y['local']['stations'][1]['agreement_px'] = 1.1
        self.assertFalse(live.distant(y)['accepted'])

    def test_preserve_original_and_terminal_branch(self):
        seq = SimpleNamespace(anchors=dict.fromkeys(live.ANCHORS),pooled=True,returns=dict.fromkeys(live.RETURNS))
        for index,functional,missing in [(10,True,True),(10,False,False),(14,False,True),(15,False,True)]:
            seq.index = index+1
            prev = (None,None,dict(timing=dict(functional=functional)))
            with (patch.object(live.stationary,'measure',return_value=prev),
                  patch.object(live.prior,'missing',return_value=missing),
                  patch.object(live,'reconstruct',side_effect=AssertionError)):
                self.assertEqual(live.measure(seq,None,None,None,None,True),prev)

    def test_synchronized_shutters_and_restoration(self):
        d = dict(recovery=dict(observed=['recovery_0']),dual_evidence={'recovery_0':{}},
                 split_wide_0={},split_wide_1={})
        for k in live.TAGS:
            d[k] = d['dual_'+k] = {}
        before = audit.dual.session.LATE
        self.assertEqual(audit.schedule(d)[1:],[(k,'dual_'+k,30+i) for i,k in enumerate(live.TAGS)])
        del d['dual_'+live.APPROACH[2]]
        with self.assertRaises(Exception):
            audit.schedule(d)
        self.assertEqual(audit.dual.session.LATE,before)

    def test_absent_wide_halts(self):
        held = {audit.STAGE:dict(history_check=dict(accepted=True))}
        with self.assertRaisesRegex(Exception,'missing paired view'):
            live.verify(dict(cycles={'3':dict(hold=held)}))

    def test_approach_causal_prefix_and_material(self):
        p = HOME/run.ID
        self.assertEqual(sha(p/'dual/summary.json'),'fadfb5073e605381afd16685ce9873d697f5c8d0c10b2a503dd1a31b019bf07c')
        self.assertEqual(sha(p/'lock.json'),'f0587867c93c0ab92ba597bd561834f73a3cfc9076c418266203f3fd2ccdfafb')
        for name in ('recovery','dual'):
            record = read(p/name/'summary.json')
            self.assertEqual(sha(p/name/'lock.json'),record['lock'])
            self.assertEqual(sha(p/name/'scores.json'),record['scores'])
            self.assertEqual(sha(p/name/'start.json'),read(p/name/'lock.json')['start'])
        rows = read(p/'dual/scores.json')
        summary = audit.summarize(rows)
        self.assertEqual(summary,{k:record[k] for k in summary})
        self.assertEqual([v['steps'] for v in rows.values()],[464,483,638,623])
        self.assertEqual([v['lost'] for v in rows.values()],[10,10,14,14])
        self.assertTrue(summary['approach_progress'])
        self.assertFalse(summary['qualification'] or summary['off_axis'] or summary['verified'])
        self.assertEqual([summary['approach_'+k] for k in ('steps','images','verified','errors','refused')],
                         [2185,242,5,0,2])
        for key in ('image','motion','measure','physical','repeat'):
            copy = deepcopy(rows)
            v = copy['probe_2_0']['approach'][audit.STAGE]
            if key=='image':
                v['images'].reverse()
            elif key=='motion':
                v['motion'][live.ANCHORS[0]] = False
            elif key=='measure':
                v['widths'][live.END]['rows'].pop()
            elif key=='physical':
                v['references'][live.ANCHORS[1]]['full']['action'] = 'would_pull'
            else:
                v['assessment']['direct']['repeat'][0] += .05
            with self.assertRaises(Exception):
                audit.summarize(copy)


if __name__=='__main__':
    unittest.main()
