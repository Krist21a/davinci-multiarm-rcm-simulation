"""The optical correction applies at a verified seven-row return only."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_resume_span as live
import run_phase4_visual_resume_v3 as experiment
import phase4_blade_bisector_replay as study


class SpanSelection(unittest.TestCase):
    def test_registered_selection(self):
        spec = experiment.read(experiment.SPEC)
        self.assertEqual(experiment.sha(experiment.SPEC),experiment.PIN)
        path = experiment.HOME/study.ID/'summary.json'
        self.assertEqual(spec['span'],experiment.sha(path))
        self.assertEqual(spec['method'],live.METHOD)
        self.assertEqual(live.METHOD,experiment.read(path)['chosen'])

    def test_earlier_motion_unchanged(self):
        with patch.object(live,'BASELINE',return_value='original') as before,patch.object(live.span,'propose') as plan:
            self.assertEqual(live.near({},2,1,2),'original')
            before.assert_called_once_with({},2,1,2)
            plan.assert_not_called()

    def test_only_linked_observations(self):
        def proposal(proof,split=False):
            return dict(candidates=[dict(bisector=split,basis=2,sources=['a','b','c'],span=proof)])
        good = dict(datum='entry',digests=['a','b','c'],entrance_mm=-.3,distal_mm=[.12,.15])
        example = proposal(good)
        with patch.object(live.span,'propose',return_value=example):
            self.assertIs(live.near({},3),example)
        for bad in [proposal(dict(good,datum='current')),proposal(dict(good,entrance_mm=.1)),
                    proposal(dict(good,distal_mm=[-.1,.2])),proposal(dict(good,digests=['x','b','c'])),
                    proposal(good,True)]:
            with patch.object(live.span,'propose',return_value=bad),self.assertRaises(ValueError):
                live.near({},3)
