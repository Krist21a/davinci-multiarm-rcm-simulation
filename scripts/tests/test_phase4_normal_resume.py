"""The missing-only third-arrival extension cannot override a veto or select a model post hoc."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_normal_resume_v1 as run
import phase4_normal_resume_audit as audit
from run_phase4_normal_resume_v1 import local,trial,surface,previous
from phase4_normal_resume import normal,START,END


class ReaderTests(unittest.TestCase):
    def test_new_worker_uses_the_same_actuator_and_original_benchmarks(self):
        orig = surface.measure,surface.permit,surface.evidence,trial.worker,trial.OUT
        self.assertEqual(run.sha(run.SPEC),run.PIN)
        cfg = run.read(run.SPEC)
        for k,v in run.read(previous.SPEC).items():
            if k!='id':
                self.assertEqual(cfg[k],v)
        self.assertEqual(cfg['comparison_ms'],200)
        self.assertFalse(cfg['qualification'] or cfg['independent_trials'])
        for k in ('normal_parent','normal_screen','normal_challenge'):
            sub = 'dual' if k=='normal_parent' else ''
            self.assertEqual(run.sha(run.HOME/cfg[k]/sub/'summary.json'),cfg[k+'_pin'])
        with run.bound():
            self.assertIs(trial.worker,run.worker)
            self.assertIs(surface.evidence,previous.evidence)
            self.assertIs(trial.prior.Ramp,trial.reference.prior.Ramp)
            self.assertEqual(trial.OUT,run.OUT)
            with trial.optics():
                self.assertIs(trial.dual.repeat.Sequence.__call__,local.measure)
                self.assertIs(surface.control.permit,local.permit)
        self.assertEqual(orig,(surface.measure,surface.permit,surface.evidence,trial.worker,trial.OUT))

    def test_any_existing_alarm_or_usable_reading_blocks_fallback(self):
        miss = dict(action='missing')
        old = dict(supplement=dict(direct='original'))
        status = dict(cause='missing_only',branches=dict(direct=miss,other=miss),previous=miss)
        with (patch.object(local.repeat,'pending',return_value=True) as pending,
              patch.object(local.eye.paired,'verify',return_value=old['supplement']) as verify,
              patch.object(local.eye.review,'original',return_value=status)):
            self.assertTrue(local.missing(old))
            for k in ('would_pull','in_band','overstretch'):
                status['branches']['other'] = dict(action=k)
                self.assertFalse(local.missing(old))
                status['branches']['other'] = miss
                status['previous'] = dict(action=k)
                self.assertFalse(local.missing(old))
                status['previous'] = miss
            verify.return_value = {}
            with self.assertRaises(ValueError):
                local.missing(old)
            pending.return_value = False
            self.assertFalse(local.missing(old))

    def test_all_seven_images_and_both_models_required(self):
        ids = list('abcdefg')
        near = dict(images=list('abcg'),authority=False,usable=True,rows=[5,6,7])
        methods = {m:dict(usable=False,authority=False,images=ids) for m in normal.MODES}
        proof = dict(near=near,methods=methods,images=ids,authority=False,usable=True)
        self.assertFalse(local.consistent(proof))
        with self.assertRaises(ValueError):
            local.current(proof)
        for bad in (dict(proof,images=list('abcdegg')),dict(proof,near=dict(near,images=list('abcd'))),
                    dict(proof,methods={normal.MODES[0]:methods[normal.MODES[0]]}),dict(proof,authority=True)):
            with self.assertRaises(ValueError):
                local.consistent(bad)

    def test_open_veto_and_missing_exposure_cannot_be_bypassed(self):
        log = {k:dict(images=list('abcde')+list(t),authority=False,
                      check=dict(consistent=True,authority=False)) for k,t in ((START,'fg'),(END,'hi'))}
        logged = dict(images=list('a1234fh'),ids=list('ah'))
        held = {END:dict(normal_check=logged,ids=list('ah'),reply=dict(current=123))}
        with patch.object(local,'current',return_value=123) as current:
            self.assertTrue(local.permit(log,held,END))
            current.reset_mock()
            for k in (START,END):
                bad = deepcopy(log)
                bad[k]['check']['consistent'] = False
                self.assertFalse(local.permit(bad,held,END))
                current.assert_not_called()
            log[END]['images'][-1] = log[START]['images'][-1]
            with self.assertRaises(ValueError):
                local.permit(log,held,END)


class ComparisonTests(unittest.TestCase):
    def test_frozen_raw_controls_and_registered_replay(self):
        home = run.HOME/run.ID
        folder = home/'dual'
        rows = run.read(folder/'scores.json')
        for name,digest in run.read(folder/'start.json')['inputs'].items():
            self.assertEqual(run.sha(run.ROOT/name),digest)
        self.assertEqual(run.sha(folder/'summary.json'),'3a534e92cd54064b4e64430dda3290ad07d967d01f872047376bf52b03a3d5c6')
        self.assertEqual(run.sha(home/'lock.json'),'eac6049890b3ae849f689e0ec4d267b7aec842d2ec7555f19171f3832f396c79')
        self.assertEqual(run.sha(home/'recovery/lock.json'),'8e5c3ecff11bbdfeaa309b537522095056fa366e41581350e984734a036444d4')
        self.assertEqual(run.sha(folder/'lock.json'),'34bb5485cad81d3c91cd587d23da124a44105f928700f270a010c5c62daf57c3')
        self.assertEqual(run.sha(home/'recovery/summary.json'),'538bd453430e8d95abd7d20aef045cb2607bbb1d0ed07d483b297fdd9bfb1410')
        summary = audit.summarize(rows)
        self.assertEqual(run.read(folder/'summary.json'),dict(summary,scores=run.sha(folder/'scores.json'),
                         lock=run.sha(folder/'lock.json'),recovery_pin=run.sha(home/'recovery/summary.json')))
        self.assertEqual((summary['normal_matched'],summary['normal_steps'],summary['normal_images'],
                          summary['normal_retained'],summary['normal_accepted'],summary['normal_verified'],
                          summary['exact_third'],summary['off_axis'],summary['verified']),(4,2015,218,2,2,2,2,0,0))
        self.assertEqual([r['steps'] for r in rows.values()],[464,483,587,587])
        self.assertTrue(summary['arrival_progress'])
        self.assertFalse(summary['paired_progress'] or summary['qualification'] or summary['independent_trials'])
        for v in list(rows.values())[2:]:
            self.assertTrue(v['normal']['verified'])
            self.assertEqual(v['rows'][-1]['local'],'missing')
            self.assertTrue(all(a['action']=='in_band' for a in v['rows'][-1]['loaded'].values()))
            self.assertEqual(v['lost'],14)

    def test_altered_source_or_partial_evidence_fails(self):
        rows = run.read(run.HOME/run.ID/'dual/scores.json')
        for n in list(rows)[2:]:
            for key in ('images','registered','prefix','timing','accepted'):
                bad = deepcopy(rows)
                evidence = bad[n]['normal']
                if key=='images':
                    evidence['images'][-1] = 'unrelated'
                elif key=='registered':
                    evidence['registered'][normal.MODES[1]][3] = False
                elif key=='prefix':
                    del bad[n]['prefix']['normal']['flags']['shadow']
                elif key=='timing':
                    evidence['ms'] = 0.
                else:
                    evidence['accepted'] = False
                with self.assertRaises(ValueError):
                    audit.summarize(bad)
