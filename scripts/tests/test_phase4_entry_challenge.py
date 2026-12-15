"""The fixed-edge check is diagnostic. No unbound, borderline or tilted blade can pass it."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_entry_challenge_replay as challenge
from phase4_entry_challenge_replay import entry,trial,read,sha


class EntryDecisions(unittest.TestCase):
    def test_challenge_scope_never_contaminates_the_parent_fixture(self):
        before = (entry.fixture.OUT,entry.fixture.SLOTS,entry.fixture.KEYS,entry.fixture.SPEC)
        self.assertEqual(sha(trial.SPEC),trial.PIN)
        self.assertEqual(trial.plan()['slots'],trial.SLOTS)
        with self.assertRaisesRegex(ValueError,'simulated interruption'):
            with trial.layout():
                self.assertEqual(entry.fixture.OUT,trial.OUT)
                self.assertEqual(entry.fixture.SLOTS,trial.SLOTS)
                self.assertEqual(entry.fixture.KEYS,trial.KEYS)
                self.assertEqual(entry.fixture.POSES,trial.plan()['poses'])
                self.assertEqual(len(entry.fixture.KEYS),8)
                raise ValueError('simulated interruption')
        self.assertEqual(before,(entry.fixture.OUT,entry.fixture.SLOTS,entry.fixture.KEYS,entry.fixture.SPEC))

    def test_ambiguous_reading_is_never_an_alignment_permit(self):
        result = dict(state='unknown',actual='compatible',solver_ok=True,ms=34.,angle_deg=.18,
                      solved_deg=.013,shift_mm=.00001,discrepancy_deg=.08,fk_mm=.006,fk_deg=.08)
        self.assertTrue(challenge.decision('boundary',result,True,dict(ok=True),False))
        self.assertFalse(challenge.decision('boundary',result,True,dict(ok=True),True))
        self.assertFalse(challenge.decision('reference',result,True,dict(ok=True),False))
        self.assertFalse(challenge.decision('boundary',dict(state='unknown'),False,dict(ok=False),False))
        clear = dict(result,state='compatible',angle_deg=.005)
        self.assertTrue(challenge.decision('restored',clear,True,dict(ok=True),True))
        self.assertFalse(challenge.decision('restored',clear,False,dict(ok=True),True))
        self.assertFalse(challenge.decision('translation',clear,True,dict(ok=False),True))
        for k,v in [('solver_ok',False),('ms',200.01),('fk_mm',.0101),('fk_deg',.201),
                    ('shift_mm',.001),('solved_deg',.201),('discrepancy_deg',.101)]:
            self.assertFalse(challenge.decision('restored',dict(clear,**{k:v}),True,dict(ok=True),True))

    def test_both_independent_estimates_are_required_for_compatibility(self):
        for state in ('misaligned','unknown','compatible'):
            for edge,blade in [(None,None),('refused',None),(None,'refused'),('late','late')]:
                image = dict(edge=dict(issue=edge,call={}),blade=dict(issue=blade,call={}),sha256='frame')
                with patch.object(challenge.direction,'orient',return_value=dict(state=state,ok=True)) as angle, \
                        patch.object(challenge.correction,'solve',return_value=dict(ok=True)) as position:
                    row = challenge.estimate((),image,np.zeros(6),np.eye(3))
                self.assertEqual(angle.called,not edge)
                self.assertEqual(position.called,not blade)
                self.assertEqual(row['compatible'],not edge and not blade and state=='compatible')

    def test_angular_negative_needs_a_positive_misalignment_measurement(self):
        bad = dict(state='misaligned',actual='misaligned',solver_ok=True,ms=29.,angle_deg=.75,
                   solved_deg=.009,shift_mm=.00002,discrepancy_deg=.07,fk_mm=.007,fk_deg=.08)
        for pose in challenge.NEGATIVE:
            self.assertTrue(challenge.decision(pose,bad,False,dict(ok=False),False))
            self.assertFalse(challenge.decision(pose,bad,True,dict(ok=True),True))
            self.assertFalse(challenge.decision(pose,dict(bad,state='unknown'),False,dict(ok=False),False))
            self.assertFalse(challenge.decision(pose,dict(bad,actual='compatible'),False,dict(ok=False),False))


if __name__=='__main__':
    unittest.main()
