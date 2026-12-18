"""Keep the fitted endpoint in both collection and scoring, with two fresh observations."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','analysis','vision','learn')]
import run_phase4_visual_resume_v15 as exp
from phase4_third_placement import visible,staged,near,MODE


class DirectionPlacement(unittest.TestCase):
    def test_no_second_centring_and_scope(self):
        seen = []
        before = visible.near,visible.centre.prepare
        def inspect(*args):
            seen.append((visible.near,visible.centre.prepare))
            self.assertIs(exp.heading.live.BASE,exp.heading.prepare)
        opts = dict(workers=1,out=exp.OUT,stage_dir=exp.STAGE)
        with (patch.object(exp.live,'worker',inspect),patch.object(exp.control.audit,'predict',inspect),
              patch.object(exp.fitted,'score',inspect)):
            exp.worker(24780,[])
            exp.run(SimpleNamespace(**opts,predict='dry',score=None))
            exp.run(SimpleNamespace(**opts,predict=None,score='dry'))
        self.assertEqual(seen,[(near,staged)]*3)
        self.assertEqual(before,(visible.near,visible.centre.prepare))

    def test_different_stage_refused(self):
        with self.assertRaisesRegex(ValueError,'unknown placement'):
            staged({},3,None,None,None,'registered')
        with self.assertRaisesRegex(ValueError,'unknown placement'):
            staged({},2,None,None,None,'half')

    def test_selected_from_paired_replay_only(self):
        cfg = exp.read(exp.SPEC)
        old = exp.read(exp.previous.SPEC)
        self.assertEqual(exp.sha(exp.SPEC),exp.PIN)
        self.assertEqual(cfg['seed_base'],old['seed_base']+old['n'])
        for k in old.keys()-{'id','inherit','seed_base','previous'}:
            self.assertEqual(cfg[k],old[k])
        q = exp.HOME/exp.study.ID/'summary.json'
        self.assertEqual(exp.sha(q),cfg['third_joint_fit'])
        self.assertEqual(exp.read(q)['eligible'],[MODE])
        self.assertEqual(cfg['placement_method'],MODE)
        self.assertEqual(cfg['previous'],exp.sha(exp.HOME/exp.previous.ID/'resume/summary.json'))
