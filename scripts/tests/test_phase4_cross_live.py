"""Require a crossed-pair decision on the same evidence and attribute joint use separately."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','vision','learn','tests')]
import phase4_cross_audit as audit
import run_phase4_visual_resume_v12 as experiment
from phase4_cross_audit import early,live,KEYS


class CrossedAdjustment(unittest.TestCase):
    def setUp(self):
        self.plan = dict(digests=['a','b'],direction=dict(drift_deg=1.),
                         candidates=[dict(basis='joint',bisector=True)],goal_q=[.2]*6)
        self.d = dict(cycles={'2':dict(near=deepcopy(self.plan))})
        self.d.update({k:dict(digest=x) for k,x in zip(KEYS,self.plan['digests'],strict=True)})

    def compare(self,other):
        with patch.object(early,'ORIGINAL',side_effect=ValueError('denied')), \
             patch.object(early,'near',side_effect=ValueError('no wall')), \
             patch.object(live.paired,'near',side_effect=other):
            return audit.compare(self.d,None,None,None,None,None)

    def test_scope(self):
        self.assertEqual(experiment.sha(experiment.SPEC),experiment.PIN)
        self.assertEqual(experiment.ID,'phase4_visual_resume_v12')
        spec = experiment.read(experiment.SPEC)
        self.assertEqual(spec['inherit'],experiment.previous.ID)
        self.assertEqual(spec['seed_base'],4241172)
        self.assertEqual(spec['pair_heading'],experiment.sha(experiment.HOME/'phase4_pair_heading_v1/summary.json'))
        original = live.visible.near
        with patch.object(live,'ORIGINAL',return_value=self.plan) as prior,live.development():
            self.assertIs(live.visible.near(self.d,3,None),self.plan)
            prior.assert_called_once_with(self.d,3,None)
        self.assertIs(live.visible.near,original)

    def test_bind_shared_proposal(self):
        missing = ValueError('no feasible shared blade direction')
        pair = self.compare([missing,self.plan])
        self.assertEqual([pair[m]['ok'] for m in audit.MODES],[False,False,False,True])
        for other in [dict(self.plan,goal_q=[0]*6),dict(self.plan,digests=['a','c']),missing]:
            with self.assertRaises(ValueError):
                self.compare([other,self.plan] if isinstance(other,dict) else [self.plan,other])
        del self.d['cycles']['2']['near']
        self.assertFalse(self.compare([missing,missing])['combined']['ok'])

    def test_score_joint_only_with_evidence(self):
        pair = self.compare([ValueError('no feasible shared blade direction'),self.plan])
        hold = {k:dict(functional=True) for k in KEYS}
        hold[KEYS[1]]['cross_pair'] = pair
        groups = [1.]*5
        row = dict(hold=hold,directions=dict(third_near=dict(assessment='cross',drift_deg=1.,
                   group_drift_deg=groups)),closures=3,verified=False,damage=dict(events=[{},{},dict(exact=True)]))
        with patch.object(audit.previous,'summarize',return_value={}):
            r = audit.summarize({'slot':row},{})
            self.assertEqual([r[k] for k in ('third_joint','third_bisector','shared_exact','shared_complete')],
                             [1,1,1,0])
            groups[-1] = 2.01
            with self.assertRaises(ValueError):
                audit.summarize({'slot':row},{})
            groups[-1] = 1.
            pair['cross']['reason'] = 'missing wall'
            with self.assertRaises(ValueError):
                audit.summarize({'slot':row},{})
