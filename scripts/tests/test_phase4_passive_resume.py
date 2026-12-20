"""Stationary post-cut sites, preserved refusals and independent comparisons."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_passive_resume_v1 as run
import phase4_passive_resume_audit as audit
from run_phase4_passive_resume_v1 import HOME,ROOT,read,sha,new as live


class PassiveReturnTests(unittest.TestCase):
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
        for k in ('passive_parent','passive_challenge','passive_screen'):
            p = HOME/new[k]/('dual' if k=='passive_parent' else '')
            self.assertEqual(new[k+'_pin'],sha(p/'summary.json'))
        self.assertEqual(new['comparison_ms'],200)
        self.assertFalse(new['qualification'] or new['independent_trials'])

    def test_preserve_earlier_decisions_and_require_missing_only(self):
        for i,ready,accepted,missing in [(8,True,False,True),(12,True,False,True),(14,False,False,True),
                                         (14,True,True,False),(14,True,False,False),(15,True,False,False)]:
            seq = SimpleNamespace(index=i+1,pre_cut=ready)
            prev = (None,None,dict(timing=dict(functional=accepted)))
            with (patch.object(live.old,'measure',return_value=prev),
                  patch.object(live.prior,'missing',return_value=missing),
                  patch.object(live,'reconstruct',side_effect=AssertionError)):
                self.assertEqual(live.measure(seq,None,None,None,None,True),prev)

    def test_recovered_support_never_issues_active_permission(self):
        seq = SimpleNamespace(index=15,pre_cut=True,returns=dict.fromkeys(live.RETURNS))
        raw = dict(timing=dict(functional=False),ids=['loaded','now'],initial_reply={'current':None})
        proof = dict(accepted=True,current={'points':[]})
        with (patch.object(live.old,'measure',return_value=(None,None,raw)),
              patch.object(live.prior,'missing',return_value=True),
              patch.object(live,'reconstruct',return_value=proof)):
            _,_,event = live.measure(seq,None,None,None,None,True)
            self.assertFalse(event['timing']['functional'])
            self.assertIs(event['passive_check'],proof)
            self.assertEqual(event['reply']['current'],proof['current'])
            self.assertIsNone(raw['initial_reply']['current'])
            proof['accepted'] = False
            _,_,rejected = live.measure(seq,None,None,None,None,True)
            self.assertEqual(rejected,dict(raw,passive_check=proof))

    def test_no_review_from_one_frame_or_missing_wide(self):
        post,park = live.FINAL
        rec = dict(passive_check={},passive=dict(accepted=True,requested_m=0.))
        held = {post:rec}
        d = dict(cycles={'3':dict(hold=held)})
        with self.assertRaises(Exception):
            live.verify(d)
        d[post] = dict(consumed=True)
        d['terminal_evidence'] = {post:dict(clock=dict(functional=True),accepted=True)}
        with patch.object(live,'decision',return_value=True):
            live.verify(d)
            with self.assertRaises(Exception):
                live.verify(d,True)
            held[park] = rec
            with self.assertRaises(Exception):
                live.verify(d,True)
            d[park] = dict(consumed=True)
            d['terminal_evidence'][park] = dict(clock=dict(functional=True),accepted=True)
            live.verify(d,True)
            rec['passive']['requested_m'] = .0001
            with self.assertRaises(Exception):
                live.verify(d,True)

    def test_full_width_and_both_sides_are_independently_scored(self):
        row = dict(loaded={k:dict(action='overstretch_veto') for k in ('left','right','full')})
        self.assertFalse(audit.truth(row))
        row['loaded']['full']['action'] = 'in_band'
        self.assertTrue(audit.truth(row))
        for k in row['loaded']:
            bad = deepcopy(row)
            bad['loaded'][k]['action'] = 'would_pull'
            self.assertFalse(audit.truth(bad))

    def test_terminal_review_rejects_changed_or_missing_physical_receipts(self):
        log = {k:dict(tick=691+i,accepted=True,verified=True) for i,k in enumerate(live.FINAL)}
        visit = dict(accepted=True,matched=True,prefix=9,measurements=[9.,9.,9.,9.])
        row = dict(reviewed=True,verified=True,withdrawn=True,released=True,lost=18,off_axis=0,exact=True,
                   review=dict(receipt=visit,accepted=True,complete=True))
        audit.review_receipt(row,log)
        for field,value in [('reviewed',False),('withdrawn',False),('released',False),('lost',17),
                            ('off_axis',1),('exact',False)]:
            with self.assertRaises(Exception):
                audit.review_receipt(dict(row,**{field:value}),log)
        for field,value in [('prefix',8),('measurements',[9.]*3),('measurements',[9.,9.,9.,7.]),
                            ('matched',False),('accepted',False)]:
            bad = deepcopy(row)
            bad['review']['receipt'][field] = value
            with self.assertRaises(Exception):
                audit.review_receipt(bad,log)
        with self.assertRaises(Exception):
            audit.review_receipt(row,{live.FINAL[0]:log[live.FINAL[0]]})
        log[live.FINAL[-1]]['tick'] -= 1
        with self.assertRaises(Exception):
            audit.review_receipt(row,log)
        incomplete = dict(reviewed=False,released=False,verified=False,withdrawn=False)
        audit.review_receipt(incomplete,{})
        with self.assertRaises(Exception):
            audit.review_receipt(dict(incomplete,withdrawn=True),{})

    def test_closed_prefix_freshness_and_disjoint_scores(self):
        p = HOME/run.ID
        self.assertEqual(sha(p/'lock.json'),'398763a33f7a5f7c256af439e381f08b07b39da225d826e6930df8ae87ab5f67')
        self.assertEqual(sha(p/'dual/summary.json'),'323b6fcc2f2ccee0c6c8858e2a951eb9587d173fc918fba505973d039cfe1599')
        self.assertEqual(sha(p/'dual/lock.json'),'b103b765016fb495fcb4d9a5e4a6edbf40056e68eb9298162f2f431981ce00b1')
        self.assertEqual(sha(p/'recovery/summary.json'),'ee37c31b91e1ae06ba875566682b9d144e1f3e5756302207ae8e0845a497c338')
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
        self.assertTrue(s['passive_progress'])
        self.assertFalse(s['qualification'] or s['independent_trials'] or s['verified'] or s['released'])
        self.assertEqual([s[k] for k in ('steps','fourth','off_axis','passive_steps','passive_images',
                         'passive_verified','passive_errors','passive_retained','passive_matched','reviewed')],
                         [2331,2,0,2329,258,4,0,2,4,2])
        self.assertEqual([v['steps'] for v in rows.values()],[464,483,692,692])
        self.assertEqual([v['lost'] for v in rows.values()],[10,10,18,18])
        actual = []
        for r in list(rows.values())[2:]:
            receipt = r['review']['receipt']
            self.assertEqual((receipt['wide'],receipt['narrow']),('UNKNOWN','TARGET_CANDIDATE'))
            self.assertIsNone(receipt['measurements'][2])
            self.assertFalse(receipt['accepted'] or receipt['matched'] or r['withdrawn'])
            for step in r['passive'].values():
                self.assertTrue(step['verified'] and step['replaced'])
                self.assertEqual(step['material']['action'],'overstretch_veto')
                actual.append(step['material']['agrees'])
        self.assertEqual(sum(actual),1)
        for key in ('tick','move','quiet','paired','history','relative','width','unbound','terminal'):
            bad = deepcopy(rows)
            r = bad['probe_2_0']
            item = r['passive'][live.FINAL[1]]
            if key=='tick':
                item['tick'] -= 1
            elif key=='move':
                item['passive']['requested_m'] = .0001
            elif key=='quiet':
                item['family']['labels']['direct'] = 'unresolved'
            elif key=='paired':
                item['paired'] = False
            elif key=='history':
                item['motion']['dual_'+live.FINAL[0]] = False
            elif key=='relative':
                item['relative']['action'] = 'would_pull'
            elif key=='width':
                item['limits']['limits']['loaded']['high'] = .2
            elif key=='unbound':
                r['rows'][-1]['loaded']['left']['action'] = 'would_pull'
            else:
                r['review']['receipt']['matched'] = True
            with self.assertRaises(Exception):
                audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
