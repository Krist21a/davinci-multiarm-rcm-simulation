"""Stationary post-cut sites, preserved refusals and independent comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_sites_resume_v1 as run
import phase4_sites_resume_audit as audit
from run_phase4_sites_resume_v1 import HOME,ROOT,read,sha,new as live


def reference_pair():
    refs = {k:dict(measurement=dict(rows=[4,5,6]),p=np.ones((4,2,3))) for k in live.sites.guard.BASES}
    refs[live.END]['p'][:,0,0] += .001
    closed = {}
    for k in live.CLOSED:
        v = dict(accepted=True,assessment=dict(accepted=True),
                 result=dict(accepted=True,images=[k],current=k))
        closed[k] = k,dict(ids=['arrival',k],reply=dict(current=k),timing=dict(functional=True),history_check=v)
    return refs,closed


class SiteTests(unittest.TestCase):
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
        for k in ('sites_parent','sites_change','sites_screen'):
            p = HOME/new[k]/('dual' if k=='sites_parent' else '')
            self.assertEqual(new[k+'_pin'],sha(p/'summary.json'))
        self.assertEqual(new['comparison_ms'],200)
        self.assertFalse(new['qualification'] or new['independent_trials'])

    def test_only_prepare_before_opening(self):
        with (patch.object(live.sites,'points',side_effect=lambda y:y['p']),
              patch.object(live,'identities',side_effect=lambda k:(k,k))):
            refs,closed = reference_pair()
            self.assertTrue(live.prepare(refs,closed))
            first,second = live.RETURNS
            refs[first]['p'][0,1,0] += .00014
            self.assertIsNone(live.prepare(refs,closed))
            refs,closed = reference_pair()
            refs[live.END]['p'][:,0,0] -= .001
            self.assertIsNone(live.prepare(refs,closed))
            refs,closed = reference_pair()
            refs[second]['measurement']['rows'].pop()
            self.assertIsNone(live.prepare(refs,closed))
            refs,closed = reference_pair()
            closed[live.CLOSED[0]][1]['timing']['functional'] = False
            with self.assertRaises(Exception):
                live.prepare(refs,closed)

    def test_preserve_original_and_terminal_policy(self):
        for index,ready,history in [(12,None,True),(12,True,False),(13,None,True),
                                    (13,True,False),(14,True,True),(15,True,True)]:
            seq = SimpleNamespace(index=index+1,ready=ready)
            event = dict(timing=dict(functional=False))
            if history:
                event['history_check'] = dict(accepted=False)
            prev = None,None,event
            with (patch.object(live.old,'measure',return_value=prev),
                  patch.object(live,'reconstruct',side_effect=AssertionError)):
                self.assertEqual(live.measure(seq,None,None,None,None,True),prev)

    def test_no_silent_disagreement_with_old_measurements(self):
        for key in ('arrival',live.END):
            def widths():
                return {k:dict(e_out_mm=.01) for k in ('arrival',live.END)}
            a,b = live.RETURNS
            pair = dict(accepted=True,pair={k:dict(widths=widths()) for k in (a,b)})
            reading = dict(mm=[.01,.125])
            legacy = dict(current=True,summary=reading,direct=deepcopy(reading))
            proof = dict(extra=dict(local=legacy),result=dict(available=True,widths=widths()))
            self.assertTrue(live.corroborated(proof,pair))
            for k in (a,b):
                bad = deepcopy(pair)
                bad['pair'][k]['widths'][key]['e_out_mm'] = -.111
                self.assertFalse(live.corroborated(proof,bad))
            proof['result']['widths'][key]['e_out_mm'] = .14
            self.assertFalse(live.corroborated(proof,pair))

    def test_legacy_overstretch_or_loaded_veto(self):
        def width():
            return dict(action='in_band',rows=[4,5,6],pair=[1,14],usable=True)
        raw = dict(mm=[0.,.125],mad=[.01,.01])
        loc = dict(visible=True,identity=True,contours=True,agree=True,current=True,
                   summary=raw,direct=raw,widths=[width(),width()])
        result = dict(available=True,separate=True,visible=True,aligned=True,agreed={'x':True},
                      current=True,rows=[4,5,6],widths={k:width() for k in live.sites.guard.BASES})
        proof = dict(extra=dict(local=loc,spans={'x':dict(accepted=True)}),result=result)
        with (patch.object(live.sites,'points'),patch.object(live.optics.agreement,'agreed',return_value=True),
              patch.object(live.sites.guard.history,'history',return_value={'x':[0.,0.,0.]}),
              patch.object(live.sites.guard,'margins',return_value=dict(bounded=True))):
            result['widths'][live.END]['action'] = 'would_pull'
            self.assertTrue(live.compatible(proof))
            for k in result['widths']:
                for action in ('overstretch_veto','missing','would_pull'):
                    if k==live.END and action=='would_pull':
                        continue
                    bad = deepcopy(proof)
                    bad['result']['widths'][k]['action'] = action
                    self.assertFalse(live.compatible(bad))
            for key in ('direct','summary'):
                for mm in ([.121,0.],[0.,-.121]):
                    bad = deepcopy(proof)
                    bad['extra']['local'][key] = dict(raw,mm=mm)
                    self.assertFalse(live.compatible(bad))

    def test_no_motion_without_six_wide_checks(self):
        held = {live.OPEN[0]:dict(site_check=dict(accepted=True))}
        with self.assertRaisesRegex(Exception,'missing open evidence'):
            live.verify(dict(cycles={'3':dict(hold=held)}))
        d = dict(observations={'arrival':dict(call=dict(result={'u':[1.,0.,0.]}))})
        for k in (*audit.REFERENCE,*live.OPEN):
            d['dual_'+k] = dict(digest=k)
        v = dict(closed={k:True for k in live.CLOSED})
        with (patch.object(live.old,'decision',return_value=True),
              patch.object(live.stationary,'stable',side_effect=lambda x,*args:x)):
            self.assertTrue(live.decision(d,live.OPEN[0],v))
            v['closed'][live.CLOSED[0]] = False
            self.assertFalse(live.decision(d,live.OPEN[0],v))
            v['closed'].pop(live.CLOSED[0])
            with self.assertRaises(Exception):
                live.decision(d,live.OPEN[0],v)

    def test_closed_prefix_freshness_and_disjoint_scores(self):
        p = HOME/run.ID
        self.assertEqual(sha(p/'lock.json'),'2dd1293a1bf6de851e973b3087d42fad44d6303baa5b9ca690c75ee8b4f090a3')
        self.assertEqual(sha(p/'dual/summary.json'),'9be0368b6693c7a14a133bb76083896b272879cd1835974d89baac8cf6787967')
        self.assertEqual(sha(p/'dual/lock.json'),'0a8b6968271499abfd2c493ebe8da4ae004cd8c25d1931710b2ac8c54a8f1fc0')
        self.assertEqual(sha(p/'recovery/summary.json'),'fecbbc7affabbdf678f8c433fef6524810e684b9fc597e37699f480e4bf8ed54')
        for k in ('dual','recovery'):
            summary = read(p/k/'summary.json')
            self.assertEqual(sha(p/k/'scores.json'),summary['scores'])
            self.assertEqual(sha(p/k/'lock.json'),summary['lock'])
            self.assertEqual(read(p/k/'lock.json')['start'],sha(p/k/'start.json'))
        record = read(p/'dual/summary.json')
        for f,digest in read(p/'dual/start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/f),digest)
        rows = read(p/'dual/scores.json')
        s = audit.summarize(rows)
        self.assertEqual(s,{k:record[k] for k in s})
        self.assertTrue(s['sites_progress'])
        self.assertFalse(s['qualification'] or s['independent_trials'] or s['verified'] or s['released'])
        self.assertEqual([s[k] for k in ('steps','fourth','off_axis','sites_steps','sites_verified',
                                         'sites_errors','sites_retained','sites_matched')],[2329,2,0,2208,4,0,2,4])
        self.assertEqual([v['steps'] for v in rows.values()],[464,483,691,691])
        self.assertEqual([v['lost'] for v in rows.values()],[10,10,18,18])
        self.assertEqual(s['terminal_signals'],dict(single=0,robust=2,difference=2,agreement=0))
        self.assertFalse(s['terminal_authority'])
        for r in list(rows.values())[2:]:
            self.assertFalse(r['aperture']['fourth_post']['consumed'])
            self.assertEqual(r['aperture']['fourth_post']['bands']['terminal']['n'],3)
            self.assertEqual(len(r['sites']),2)
        for key in ('time','swapped','no_motion','coverage','interval','material','history','terminal'):
            bad = deepcopy(rows)
            r = bad['probe_2_0']
            item = r['sites'][live.OPEN[1]]
            fit = item['fits'][live.RETURNS[0]]
            if key=='time':
                item['tick'] -= 1
            elif key=='swapped':
                fit['images'].reverse()
            elif key=='no_motion':
                item['motion'][live.CLOSED[0]] = False
            elif key=='coverage':
                item['past'][0]['not_contradicted'] = False
            elif key=='interval':
                fit['widths'][live.END]['action'] = 'would_pull'
            elif key=='material':
                item['references'][live.CLOSED[1]]['full']['action'] = 'overstretch_veto'
            elif key=='history':
                item['ready']['jump'][0]['median_mm'][0] = 0.
            else:
                r['aperture']['fourth_post']['result']['agreement'] = True
            with self.assertRaises(Exception):
                audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
