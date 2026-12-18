"""V13 outer bindings only. See test_phase4_reference_route for effective process selection."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_resume_v13 as exp
import phase4_cross_audit as audit
import audit_phase4_visual_resume_v13 as baseline


class ReferenceSelection(unittest.TestCase):
    def test_archived_baseline_keeps_the_original_dependency_and_lock(self):
        old = exp.parent.candidate.WORKER
        def verify(module,pin):
            self.assertIs(module,exp)
            self.assertEqual(exp.parent.candidate.WORKER,old)
            self.assertEqual(exp.adapter.plan(),exp.read(exp.HOME/exp.adapter.ID/'start.json'))
            self.assertEqual(pin,'sealed')
        with patch.object(exp,'OUT',exp.HOME/exp.ID),patch.multiple(audit,predict=verify,score=verify):
            for choice in (True,False):
                args = SimpleNamespace(workers=1,out=exp.OUT,stage_dir=exp.STAGE,
                                       predict='sealed' if choice else None,score=None if choice else 'sealed')
                baseline.run(args)

    def test_first_image_experiment(self):
        cfg = exp.read(exp.SPEC)
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
        self.assertEqual((cfg['seed_base'],cfg['n']),(4241176,4))
        self.assertEqual(cfg['previous'],exp.sha(exp.HOME/exp.previous.ID/'resume/summary.json'))
        for k,m in [('reference_adapter',exp.adapter),('reference_sampling',exp.adapter.recent)]:
            self.assertEqual(cfg[k],exp.sha(exp.HOME/m.ID/'summary.json'))
        for k,v in exp.read(exp.previous.SPEC).items():
            if k not in ('id','inherit','seed_base','previous'):
                self.assertEqual(cfg[k],v)

    def test_outer_reader_is_scoped(self):
        previous = exp.parent.candidate.WORKER
        def verify(*args):
            self.assertEqual(exp.parent.candidate.WORKER,exp.adapter.WORKER)
            reader = exp.parent.channel()
            self.assertEqual(reader.__wrapped__.__globals__['W'],exp.adapter.WORKER)
            raise RuntimeError('selection checked')
        with patch.object(exp.live,'worker',verify),patch.multiple(audit,predict=verify,score=verify):
            with self.assertRaisesRegex(RuntimeError,'selection checked'):
                exp.worker(24780,[])
            self.assertEqual(exp.parent.candidate.WORKER,previous)
            for choice in (True,False):
                args = SimpleNamespace(workers=1,out=exp.OUT,stage_dir=exp.STAGE,predict=choice,score=not choice)
                with self.assertRaisesRegex(RuntimeError,'selection checked'):
                    exp.run(args)
                self.assertEqual(exp.parent.candidate.WORKER,previous)
