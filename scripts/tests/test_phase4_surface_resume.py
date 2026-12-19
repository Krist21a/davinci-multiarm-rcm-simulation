"""Stationary surface transfer never infers a missing receipt, movement or second view."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_surface_resume_v2 as run
from run_phase4_surface_resume_v2 import FIRST,SECOND,START,END,receipt,surface
from phase4_surface_resume import witness
import phase4_surface_resume_audit as audit
import test_phase4_signed_reserve as prior


class ReceiptTests(unittest.TestCase):
    def test_closed_uses_chart_and_open_still_requires_encoder(self):
        d = dict(cycles={'2':dict(images={})})
        for tag in (FIRST,SECOND,START,END):
            closed = tag in (FIRST,SECOND)
            d[tag] = dict(consumed=True,digest=tag)
            d['cycles']['2']['images'][tag] = dict(result=dict(digest=tag,bound=True,
                                                           jaw='closed' if closed else 'open'))
            if not closed:
                d[tag]['decision'] = dict(digest=tag,encoder_mm=.30)
            self.assertEqual(receipt(d,tag),tag)
            for field,value in [('digest','other'),('jaw','other'),('bound',False)]:
                bad = deepcopy(d)
                bad['cycles']['2']['images'][tag]['result'][field] = value
                with self.assertRaises(ValueError):
                    receipt(bad,tag)
            if not closed:
                d[tag]['decision']['encoder_mm'] = .5
                with self.assertRaises(ValueError):
                    receipt(d,tag)

    def test_first_observation_cannot_authorize_opening(self):
        log,held = {},{}
        for k in (FIRST,SECOND):
            log[k] = dict(images=['arrival','park','wp','restart','wr',k,k+'wide'],authority=False,
                          check=dict(consistent=True,authority=False))
            held[k] = dict(surface_check=dict(surface=dict(usable=True,images=['arrival','n','c',k]),
                           selected=True,second=k==SECOND,authority=False))
            self.assertTrue(surface.stationary(log,held,k))
            if k==FIRST:
                with self.assertRaises(ValueError):
                    surface.stationary(log,held,SECOND)
        log[SECOND]['check']['consistent'] = False
        self.assertFalse(surface.stationary(log,held,SECOND))
        log[SECOND]['images'][-1] = log[FIRST]['images'][-1]
        with self.assertRaises(ValueError):
            surface.stationary(log,held,SECOND)

    def test_signed_width_requires_verified_history_and_new_static_data(self):
        v = prior.view
        history = [(prior.PULL,v(0,.32)),(prior.ASK,v(1,.075)),(prior.DONE,v(2,.073))]
        self.assertTrue(witness.recheck(history,v(3,.071)))
        self.assertFalse(witness.recheck(history[:-1],v(3,.071)))
        self.assertFalse(witness.recheck(history,v(3,.095)))
        self.assertFalse(witness.recheck(history,v(3,.30)))
        with self.assertRaises(ValueError):
            witness.recheck(history,v(1,.075))
        changed = v(3,.073)
        changed['images'][0] = 'foreign'
        with self.assertRaises(ValueError):
            witness.recheck(history,changed)

    def test_spawned_worker_keeps_physics_and_design(self):
        before = surface.evidence
        self.assertEqual(run.sha(run.SPEC),run.PIN)
        cfg = run.read(run.SPEC)
        self.assertEqual(cfg,dict(run.read(run.PRIOR_SPEC),id=run.ID,receipt_amendment=cfg['receipt_amendment']))
        with run.bound():
            self.assertIs(surface.evidence,run.evidence)
            self.assertIs(run.trial.worker,run.worker)
            self.assertEqual(run.trial.OUT,run.OUT)
            self.assertIs(run.trial.prior.Ramp,run.trial.reference.prior.Ramp)
            with run.trial.optics():
                self.assertIs(run.trial.dual.repeat.Sequence.__call__,surface.measure)
        self.assertIs(surface.evidence,before)


class ReplayTests(unittest.TestCase):
    def test_sealed_comparison_and_both_earlier_refusals(self):
        home = run.HOME/run.ID
        root = home/'dual'
        rows = run.read(root/'scores.json')
        for name,digest in run.read(root/'start.json')['inputs'].items():
            self.assertEqual(run.sha(run.ROOT/name),digest)
        self.assertEqual(run.sha(root/'summary.json'),'70884124426daa9d60afd0748fdc9f3a84aca951c0c3be74f7252d1685bfb783')
        self.assertEqual(run.read(root/'summary.json'),dict(audit.summarize(rows),
                         scores=run.sha(root/'scores.json'),lock=run.sha(root/'lock.json'),
                         recovery_pin=run.sha(home/'recovery/summary.json')))
        summary = audit.summarize(rows)
        self.assertEqual((summary['surface_matched'],summary['earlier_stops'],summary['stationary_verified'],
                          summary['unverified_decisions'],summary['exact_third']),(4,2,2,0,0))
        self.assertFalse(summary['progress'] or summary['qualification'])
        self.assertEqual([r['steps'] for r in rows.values()],[464,483,534,534])
        for r in list(rows.values())[2:]:
            self.assertTrue(all(r['surface'][k]['verified'] for k in (FIRST,SECOND,START)))
            self.assertFalse(r['surface'][END]['consumed'] or r['surface'][END]['authorized'])
            self.assertEqual(r['surface'][END]['local'],'missing')

    def test_swapped_frames_and_changed_decisions_rejected(self):
        rows = run.read(run.HOME/run.ID/'dual/scores.json')
        for target in list(rows)[2:]:
            for k in (FIRST,SECOND,START):
                bad = deepcopy(rows)
                bad[target]['surface'][k]['decision']['consistent'] = False
                with self.assertRaises(ValueError):
                    audit.summarize(bad)
            bad = deepcopy(rows)
            bad[target]['prefix']['surface']['mismatched'] = ['other']
            with self.assertRaises(ValueError):
                audit.summarize(bad)
