"""Stationary reread eligibility, unchanged baseline and independent material scores."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_stationary_resume_v1 as run
import phase4_stationary_resume_audit as audit
import phase4_approach_baselines as study
import numpy as np
from run_phase4_stationary_resume_v1 import HOME,ROOT,read,sha,stationary as live


def sample():
    return read(HOME/'phase4_rim_pair_v1'/'scores.json')['probe_2_0']


class StationaryTests(unittest.TestCase):
    def test_check_binding_and_original_protocol(self):
        before = run.surface.measure,run.live.observe,run.live.verify
        with run.bound():
            self.assertIs(run.surface.measure,live.measure)
            self.assertIs(run.live.observe,live.observe)
            self.assertIs(run.live.verify,live.verify)
            self.assertEqual(run.trial.ID,run.ID)
        self.assertEqual(before,(run.surface.measure,run.live.observe,run.live.verify))
        old,new = read(run.first.SPEC),read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(sha(run.first.SPEC),run.first.PIN)
        self.assertTrue(all(new[k]==v for k,v in old.items() if k!='id'))
        self.assertEqual(new['stationary_parent_pin'],sha(HOME/old['id']/'dual/summary.json'))
        self.assertEqual(new['stationary_screen_pin'],sha(HOME/new['stationary_screen']/'summary.json'))
        self.assertEqual(new['comparison_ms'],200)
        self.assertFalse(new['qualification'] or new['independent_trials'])

    def test_original_success_and_independent_adverse_result_block_alternative(self):
        base = sample()['methods']['pooled']['result']
        test = dict(accepted=False,normal={},rim={},local=base)
        with patch.object(live.envelope,'verify',return_value=True):
            self.assertTrue(live.unavailable(test))
            self.assertFalse(live.unavailable(dict(test,accepted=True)))
            self.assertFalse(live.unavailable(dict(test,local=dict(base,current={}))))
            self.assertFalse(live.unavailable(dict(test,local=dict(base,direct=dict(distinct=True,normal=False)))))
            self.assertFalse(live.unavailable(dict(test,local=dict(base,summary=dict(distinct=False,
                                                                                    mm=[.13],mad=[.01])))))
            bad = deepcopy(test)
            bad['local']['stations'][0]['agreement_px'] = 2.
            self.assertFalse(live.unavailable(bad))
        with patch.object(live.envelope,'verify',return_value=False):
            self.assertFalse(live.unavailable(test))

    def test_neither_missing_previous_nor_different_cycle_is_eligible(self):
        self.assertEqual(live.PAIRS,dict(fourth_confirm='fourth_near',fourth_settled='fourth_stage'))
        event = dict(rim_check=dict(accepted=False))
        with patch.object(live.live,'measure',return_value=(None,None,event)),patch.object(live,'supplement') as extra:
            for i in range(16):
                seq = SimpleNamespace(index=i+1,stationary_ref=None if i in (9,11) else True)
                self.assertIs(live.measure(seq,None,None,None,None,True)[2],event)
            extra.assert_not_called()

    def test_motion_between_views_is_a_veto(self):
        k = 'fourth_confirm'
        prior = dict(steps=603,stamp=8.,consumed=True,q=[0.],jaws=[0.],digest='near')
        now = dict(steps=604,stamp=8.05,q=[0.],jaws=[0.])
        proof = dict(accepted=True,clock=dict(functional=True),pair=dict(view=dict(images=['near','wide'])))
        d = dict(fourth_near=prior,dual_fourth_near=dict(digest='wide'),fourth_confirm=now,
                 rim_evidence=dict(fourth_near=proof))
        with patch.object(live.live,'decision',return_value=True),patch.object(live.live.signed,'reconstruct'):
            self.assertEqual(live.bound(d,k),'fourth_near')
            for key,value in [('steps',605),('q',[.01]),('jaws',[.1]),('stamp',8.10)]:
                with self.assertRaises(ValueError):
                    live.bound(dict(d,fourth_confirm=dict(now,**{key:value})),k)

    def test_both_adjacent_wide_views_are_bound(self):
        t = sample()['motion']['fourth_near']
        self.assertTrue(live.stable(t,t['images'],t['axis']))
        with self.assertRaises(ValueError):
            live.stable(t,t['images'][::-1],t['axis'])
        with self.assertRaises(ValueError):
            live.stable(dict(t,bracket=False),t['images'],t['axis'])
        with self.assertRaises(ValueError):
            live.stable(t,t['images'],[0.,0.,1.])


class ResultTests(unittest.TestCase):
    def test_independent_pairing_and_all_prior_stops(self):
        p = HOME/run.ID
        self.assertEqual(sha(p/'dual/summary.json'),'385c0b4cf78fba9a7730a358c916a19e2b7d4d193a29c31977f46dc266e0dedf')
        self.assertEqual(sha(p/'lock.json'),study.SOURCE)
        self.assertEqual(sha(p/'recovery/lock.json'),study.PRIMARY)
        self.assertEqual(sha(p/'dual/lock.json'),study.OPTICAL)
        for section in ('dual','recovery'):
            report = read(p/section/'summary.json')
            self.assertEqual(report['lock'],sha(p/section/'lock.json'))
            self.assertEqual(report['scores'],sha(p/section/'scores.json'))
        for path,pin in read(p/'dual/start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),pin)
        self.assertEqual(read(p/'registration.json')['binding']['dual_confirmation'],read(run.SPEC))
        data = read(p/'dual/scores.json')
        r = read(p/'dual/summary.json')
        self.assertEqual(dict(audit.summarize(data),scores=r['scores'],lock=study.OPTICAL,
                              recovery_pin=sha(p/'recovery/summary.json')),r)
        self.assertEqual([x['steps'] for x in data.values()],[464,483,619,619])
        self.assertEqual([x['lost'] for x in data.values()],[10,10,14,14])
        self.assertEqual((r['steps'],r['bearing_steps'],r['bearing_images']),(2185,2155,238))
        self.assertEqual((r['bearing_matched'],r['bearing_retained'],r['bearing_verified']),(4,2,2))
        self.assertEqual((r['bearing_errors'],r['verified'],r['off_axis']),(0,0,0))
        self.assertTrue(r['bearing_progress'])
        self.assertFalse(r['qualification'] or r['independent_trials'])

    def test_mutated_reread_or_material_verification_is_rejected(self):
        original = read(HOME/run.ID/'dual/scores.json')
        for case in ('prior','timing','depth','paired','motion','adjacent','row','span'):
            bad = deepcopy(original)
            trial = bad['probe_2_0']
            item = trial['bearings']['fourth_confirm']
            if case=='prior':
                trial['prefix']['bearings']['flags']['missing'] = False
            elif case=='timing':
                item['tick'] += 1
            elif case=='depth':
                item['stations'][0]['hit']['errors_mm'][1] = .121
            elif case=='paired':
                item['images'].reverse()
            elif case=='motion':
                item['stationary'] = False
            elif case=='adjacent':
                item['adjacent']['left']['action'] = 'overstretch'
            elif case=='row':
                item['rows'].pop()
            else:
                item['widths']['third_park']['action'] = 'missing'
            with self.assertRaises(ValueError):
                audit.summarize(bad)

    def test_approach_comparison_and_shared_bearings(self):
        p = HOME/study.ID
        self.assertEqual(sha(p/'summary.json'),'39944e657d38975c8d4b5df7bad1fec7a6e32d14feda3945102987a270d31459')
        report = read(p/'summary.json')
        self.assertEqual(report['lock'],sha(p/'lock.json'))
        self.assertEqual(report['scores'],sha(p/'scores.json'))
        self.assertEqual(report['dual'],sha(HOME/run.ID/'dual/summary.json'))
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        for path,pin in read(p/'start.json')['inputs'].items():
            self.assertEqual(sha(ROOT/path),pin)
        data = read(p/'scores.json')
        actual = study.summarize(data)
        self.assertEqual(actual,{k:report[k] for k in actual})
        self.assertFalse(actual['authority'] or actual['qualification'] or actual['independent_trials'])
        groups = report['groups']
        self.assertEqual((groups['candidate']['histories'],groups['candidate']['joint']),(1,2))
        self.assertEqual((groups['ordinary']['original'],groups['ordinary']['closer'],groups['ordinary']['rays']),(2,8,0))
        self.assertEqual((groups['after_cut']['adverse'],groups['after_cut']['closer']),(8,0))
        for n in study.SLOTS[2:]:
            stage = data[run.ID][n]['fourth_stage']
            self.assertFalse(stage['levels']['return']['stable'])
            self.assertTrue(stage['wide']['accepted'] and stage['levels']['approach']['stable'])
            a,b = stage['candidates'].values()
            for x,y in zip(a['stations'],b['stations'],strict=True):
                np.testing.assert_allclose(x['hit']['pixel'],y['hit']['pixel'],rtol=0.,atol=1.e-9)
        data[run.ID]['probe_2_0']['fourth_stage']['wide']['accepted'] = False
        self.assertFalse(study.summarize(data)['screen'])


if __name__=='__main__':
    unittest.main()
