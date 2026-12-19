"""Reproduce the fifth-shutter collision and exercise the original motor interlocks."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k)
                for k in ('task','analysis','tests','vision','learn','build')]
import run_phase4_dual_confirmation_v2 as run
from run_phase4_dual_confirmation_v2 import dual,HOME,read,sha
from test_phase4_dual_confirmation import event,view


def fixture():
    # bilateral_adaptive_trial sets this instance attribute in its constructor.
    t = object.__new__(dual.Trial)
    t.extra = ['sample']
    t.raw = [None]*484
    t.open_images = {k:k for k in ('second_park','split_wide_0','recovery_4','third_stage')}
    t.loaded_work = 'arrival'
    t.batch = dict(binding=dict(dual_confirmation=read(run.SPEC)))
    t.data = dict(seed=19,third=dict(sensor=37,render_targets=dict(wide=44)),
        observations=dict(arrival=dict(call=dict(result={}))),hold=dict(arrival=dict(reply={})),
        dual_evidence={str(i):{} for i in range(4)},second_park=dict(digest='second_park'),
        split_wide_0=dict(digest='split_wide_0'),third_stage=dict(steps=484,stamp=1.,digest='third_stage'),
        recovery_4=dict(steps=484,stamp=1.,digest='recovery_4',event={}))
    t.w = SimpleNamespace(receiver=SimpleNamespace(targets=dict(wide=44)),
          cam=37,markers=False,truth=SimpleNamespace(strict=True),sim=SimpleNamespace(getSimulationTime=lambda:1.))
    t.fixed_view = Mock(return_value=SimpleNamespace(tick=484,stamp=1.))
    t.ensure = Mock(return_value=7)
    t.port = SimpleNamespace(closed=lambda:True)
    return t


class Repair(unittest.TestCase):
    def test_second_confirmation_does_not_call_sample_log(self):
        original = object.__new__(dual.original.Trial)
        original.extra = []
        self.assertFalse(callable(original.extra))
        for label in ('quiet','unresolved'):
            t = fixture()
            tag = 'split_wide_5'
            result = event('COMPLETE')
            response = view(label,['arrival','second_park','split_wide_0','recovery_4',tag])
            with (patch.object(dual.prior.Trial,'expose_support',return_value=result),
                  patch.object(dual.bridge,'arms',return_value=2),
                  patch.object(dual.wide,'capture',return_value=(tag,dict(digest=tag))) as capture,
                  patch.object(dual,'read_pair',return_value=response)):
                if label=='quiet':
                    self.assertIs(t.expose_support(4,None,None),result)
                else:
                    with self.assertRaisesRegex(ValueError,'conflicting dual view'):
                        t.expose_support(4,None,None)
                capture.assert_called_once_with(t.w.sim,44,t.data['third'],1.,19,5)
            self.assertEqual(t.extra,['sample'])
            self.assertEqual(t.data[tag]['paired_digest'],'recovery_4')
            self.assertEqual(t.data['dual_evidence']['recovery_4']['accepted'],label=='quiet')

    def test_refusal_at_stage_is_recorded_but_never_reversed(self):
        t = fixture()
        with (patch.object(dual.prior.Trial,'observe_chain',side_effect=ValueError('support refused')),
              patch.object(dual.wide,'capture',return_value=('pair',dict(digest='detached'))) as capture):
            with self.assertRaisesRegex(ValueError,'support refused'):
                t.observe_chain(2,2,None)
            capture.assert_called_once_with(t.w.sim,44,t.data['third'],1.,19,22)
        self.assertEqual(t.extra,['sample'])
        self.assertEqual(t.data['dual_third_stage']['paired_digest'],'third_stage')
        self.assertEqual(t.ensure.call_count,2)
        self.assertEqual(t.open_images['dual_third_stage'],'pair')

    def test_unbound_wide_image_is_not_saved(self):
        t = fixture()
        with patch.object(dual.wide,'capture',return_value=(None,{})):
            with self.assertRaisesRegex(ValueError,'motion during'):
                t.take_confirmation_view('late','third_stage',22,Mock(side_effect=[1,2]))
            t.w.markers = True
            with self.assertRaisesRegex(ValueError,'wrong observation'):
                t.take_confirmation_view('late','third_stage',22,Mock())
        self.assertNotIn('late',t.open_images)
        self.assertNotIn('late',t.data)

    def test_identical_conditions_including_calibration(self):
        cfg = read(run.SPEC)
        self.assertEqual(sha(run.SPEC),run.PIN)
        self.assertEqual(cfg['interruption'],sha(HOME/run.first_batch.ID/'interruption.json'))
        original = read(run.first_batch.SPEC)
        self.assertEqual(cfg,dict(original,id=run.ID,repeat_of=run.first_batch.ID,
                         correction=cfg['correction'],interruption=cfg['interruption']))
        old = read(HOME/run.first_batch.ID/'registration.json')
        new = dict(old,stage=run.ID,binding=dict(old['binding'],dual_confirmation=cfg))
        self.assertEqual(run.conditions(new),run.first_batch.conditions(old))

    def test_archived_comparator_delegates_once_and_restores_the_hook(self):
        import phase4_dual_confirmation_score as grade
        receipt = read(HOME/run.ID/'dual/scoring.json')
        self.assertEqual(receipt['dual'],sha(HOME/run.ID/'dual/lock.json'))
        self.assertEqual(receipt['adapter'],sha(Path(grade.__file__)))
        self.assertEqual(receipt['source'],sha(Path(grade.audit.__file__)))
        self.assertEqual(receipt['original'],sha(Path(grade.baseline.__file__)))
        def extended(source,n,d):
            self.assertIs(grade.baseline.prefix,grade.ORIGINAL)
            self.assertEqual((source,n,d),(run,'test',{}))
            return True
        with patch.object(grade,'EXTENDED',extended),patch.object(grade.baseline,'prefix',grade.prefix):
            self.assertTrue(grade.baseline.prefix(run,'test',{}))
            self.assertIs(grade.baseline.prefix,grade.prefix)
        self.assertIs(grade.baseline.prefix,grade.ORIGINAL)
