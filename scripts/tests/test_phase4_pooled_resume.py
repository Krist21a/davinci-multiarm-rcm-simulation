"""Closed return checks are isolated from earlier refusals and fourth-stroke decisions."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import run_phase4_pooled_resume_v1 as run
import run_phase4_pooled_resume_v2 as revised
from run_phase4_pooled_resume_v1 import local,trial,surface,normal
from phase4_pooled_resume import POST,PARK


class PooledReaderTests(unittest.TestCase):
    def test_unchanged_plan_and_scoped_reader(self):
        original = surface.Trial,surface.measure,surface.permit,trial.OUT,local.control.loading
        cfg = run.read(run.SPEC)
        self.assertEqual(run.sha(run.SPEC),run.PIN)
        for k,v in run.read(normal.SPEC).items():
            if k!='id':
                self.assertEqual(cfg[k],v)
        self.assertFalse(cfg['independent_trials'] or cfg['qualification'])
        self.assertEqual(cfg['comparison_ms'],200)
        for key in ('return_parent','return_screen','return_calibration'):
            index = run.HOME/cfg[key]/('dual' if key=='return_parent' else '')
            self.assertEqual(run.sha(index/'summary.json'),cfg[key+'_pin'])
        model = run.read(run.HOME/cfg['return_calibration']/'start.json')['models']
        self.assertEqual(cfg['return_models'],model)
        with run.bound():
            self.assertIs(surface.Trial,local.Trial)
            self.assertIs(surface.permit,normal.local.permit)
            self.assertIs(trial.worker,run.worker)
            self.assertIs(local.control.loading,local.loading)
            with trial.optics():
                self.assertIs(trial.dual.repeat.Sequence.__call__,local.measure)
                self.assertIs(trial.prior.Ramp,trial.reference.prior.Ramp)
        self.assertEqual(original,(surface.Trial,surface.measure,surface.permit,trial.OUT,local.control.loading))

    def test_distinct_native_and_scaled_identifiers(self):
        folder = run.HOME/run.ID
        s = run.read(folder/'refusal/summary.json')
        self.assertEqual(run.sha(folder/'refusal/summary.json'),'0b16f23c06c367dd9bff0df9eb1fe17dec463f49bb613c6b500c2e4ccf3554da')
        self.assertEqual(run.sha(folder/'refusal/scores.json'),s['scores'])
        self.assertEqual(run.sha(folder/'lock.json'),s['physical'])
        self.assertEqual(run.sha(normal.HOME/normal.ID/'lock.json'),s['reference'])
        for f,pin in s['inputs'].items():
            self.assertEqual(run.sha(run.ROOT/f),pin)
        data = run.read(folder/'refusal/scores.json')
        self.assertEqual(sum(r['tick'] for r in data.values()),s['paired_steps'])
        self.assertEqual(sum(r['images'] for r in data.values()),s['paired_images'])
        self.assertEqual((s['paired_steps'],s['paired_images']),(2015,218))
        self.assertEqual(revised.sha(revised.SPEC),revised.PIN)
        self.assertNotEqual(run.OUT,revised.OUT)
        self.assertEqual(revised.ID,'phase4_pooled_resume_v2')
        self.assertIs(revised.first,run)
        for k,v in run.read(run.SPEC).items():
            if k!='id':
                self.assertEqual(v,revised.read(revised.SPEC)[k])
        with revised.bound(),trial.optics():
            self.assertIs(trial.dual.repeat.Sequence.__call__,revised.fixed.measure)
            self.assertIs(local.observe,revised.fixed.observe)
            self.assertEqual(trial.OUT,revised.OUT)
            self.assertIs(surface.Trial,local.Trial)
        for r in data.values():
            self.assertTrue(all(r['paired'].values()))
            if r['earlier']:
                continue
            self.assertEqual(r['tick'],534)
            self.assertNotEqual(r['native'],r['tracking'])
            a,b = r['native']
            u,v = r['tracking']
            raw = dict(usable=True,images=[a,b],ids=[u,v])
            event = dict(ids=[u,v],normal_check=raw,timing=dict(functional=True),reply=dict(current=True))
            seq = local.repeat.Sequence()
            seq.index = 6
            with (patch.object(local.prior,'measure',return_value=(None,None,event)),
                  patch.object(local.prior,'current',return_value=True),
                  patch.object(local.control,'LOADING') as loaded,
                  patch.object(local,'AXES') as axes,
                  patch.object(revised.fixed,'AXES',axes),
                  patch.object(revised.fixed,'identities') as ids):
                loaded.get.return_value = ('reference',[1,0,0])
                axes.get.return_value = dict(u=[1,0,0],digest=a)
                ids.side_effect = [(a,u),(b,v)]
                revised.fixed.measure(seq,None,None,None,'arrival',True)
                self.assertIs(seq.pooled[-1],event)
                for changed in (((a,a),(b,b)),((a,u),(a,v)),((a,u),(b,u)),((u,a),(v,b))):
                    ids.side_effect = changed
                    with self.assertRaises(ValueError):
                        revised.fixed.measure(seq,None,None,None,'arrival',True)

    def test_unchanged_alarms_and_other_exposures(self):
        for index in range(16):
            seq = local.repeat.Sequence()
            seq.index,seq.pooled = index+1,object()
            result = (None,None,dict(timing=dict(functional=False)))
            with (patch.object(local.prior,'measure',return_value=result),
                  patch.object(local.prior,'missing',return_value=False) as missing,
                  patch.object(local.optics,'observe') as fitter):
                self.assertEqual(local.measure(seq,None,None,None,None,True),result)
                self.assertEqual(missing.called,index in (6,7))
                fitter.assert_not_called()

    def test_no_motion_with_reused_or_unpaired_shutter(self):
        def entry(hd):
            return dict(bank=dict(ids=['park','wide',hd,'dual_'+hd]),accepted=True,
                        clock=dict(functional=True))
        data = {k:dict(steps=i+587,q=[.2],jaws=[0,0],digest=k) for i,k in enumerate((POST,PARK))}
        data.update({'dual_'+k:dict(digest='dual_'+k) for k in (POST,PARK)})
        data['pooled_evidence'] = {k:entry(k) for k in (POST,PARK)}
        with patch.object(local.signed,'reconstruct',return_value=[]),patch.object(local,'decision',return_value=True):
            local.confirmed(data)
            for key in ('q','steps','digest','wide','accepted','clock'):
                bad = deepcopy(data)
                p = bad['pooled_evidence'][PARK]
                if key=='wide':
                    p['bank']['ids'][-1] = bad['dual_'+PARK]['digest'] = 'dual_'+POST
                elif key=='accepted':
                    p[key] = False
                elif key=='clock':
                    p[key]['functional'] = False
                else:
                    bad[PARK][key] = None
                with self.assertRaises(ValueError):
                    local.confirmed(bad)
