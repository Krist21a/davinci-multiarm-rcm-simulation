"""No fallback after a missing early wall or acceptance of a different joint command."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','vision','learn','tests')]
import phase4_approach_audit as audit
import run_phase4_visual_resume_v11 as experiment
from phase4_approach_audit import approach,KEYS


class EarlyAdjustment(unittest.TestCase):
    def setUp(self):
        self.plan = dict(digests=['a','b'],direction=dict(drift_deg=1.),goal_q=[.2]*6)
        self.d = dict(cycles={'2':dict(near=deepcopy(self.plan))})
        self.d.update({k:dict(digest=x) for k,x in zip(KEYS,self.plan['digests'],strict=True)})

    def compare(self):
        return audit.compare(self.d,None,None,None,None,None)

    def test_distinct_stage_and_parent(self):
        self.assertEqual(experiment.sha(experiment.SPEC),experiment.PIN)
        self.assertEqual(experiment.ID,'phase4_visual_resume_v11')
        spec = experiment.read(experiment.SPEC)
        self.assertEqual(spec['inherit'],experiment.previous.ID)
        self.assertEqual(spec['seed_base'],4241168)
        self.assertEqual(spec['early_direction'],
                         experiment.sha(experiment.HOME/'phase4_early_wall_v1/summary.json'))
        with patch.object(approach,'ORIGINAL',return_value=self.plan) as prior:
            with approach.development():
                self.assertIs(approach.visible.near(self.d,3,None),self.plan)
            prior.assert_called_once_with(self.d,3,None)

    def test_same_command_and_no_substitution(self):
        with patch.object(approach,'ORIGINAL',return_value=self.plan):
            with patch.object(approach,'near',return_value=self.plan):
                self.assertTrue(self.compare()['early']['ok'])
            other = dict(self.plan,goal_q=[.3]*6)
            self.d['cycles']['2']['near'] = other
            with patch.object(approach,'near',return_value=other),self.assertRaises(ValueError):
                self.compare()
            with patch.object(approach,'near',side_effect=ValueError('no evidence')):
                with self.assertRaises(ValueError):
                    self.compare()
                del self.d['cycles']['2']['near']
                verdict = self.compare()
                self.assertFalse(verdict['early']['ok'])
                self.assertTrue(verdict['prior']['ok'])
