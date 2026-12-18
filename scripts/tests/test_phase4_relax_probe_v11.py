"""Pre-registered control scope and independent movement checks for the damped trial."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v11 as exp


class DampedTrial(unittest.TestCase):
    def test_changes_only_after_authorized_pull(self):
        old = exp.prior.inputs()
        new = exp.inputs()
        self.assertEqual(new['closed_stage']['seed_base'],4241216)
        for key in ('station','probes','joint','controllers','cases','shutter','explicit_ranges'):
            self.assertEqual(old[key],new[key])
        for key in ('slots','result','fixture','routing','sensing','execution','reserve','preload'):
            self.assertEqual(old['binding']['relax_protocol'][key],new['binding']['relax_protocol'][key])
        self.assertIs(exp.Trial,exp.prior.Trial)
        self.assertIs(exp.test.recovery,exp.prior.test.recovery)
        self.assertEqual([v.scenario for v in exp.live.conditions(new).values()],['nominal','relax_large']*2)

    def test_trial_and_replay_binding(self):
        original = exp.audit.optical.Recovery
        with exp.optics(),exp.audit.current.development():
            self.assertIs(exp.visual.stage.control.policy.closed_start,exp.prior.closed)
            self.assertIs(exp.live.optical.Recovery,exp.study.control.Recovery)
            self.assertIs(exp.audit.optical.Recovery,exp.study.control.Recovery)
            self.assertTrue(issubclass(exp.live.optical.Recovery,exp.confirmation.Recovery))
        self.assertIs(exp.audit.optical.Recovery,original)

    def test_cannot_claim_a_larger_request(self):
        proof = dict(nominal_m=.0003,micro_m=[.0001,.0001])
        decision = dict(transition='RECOVER_TENSION',requested_m=.0002,micro_m=proof['micro_m'],feedback=proof)
        sample = dict(tick=15,measured=dict(e_out_mm=.2),decision=decision)
        rows = dict(slot=dict(recovery=dict(shots=[sample])))
        with patch.object(exp.prior,'summarize',return_value={}):
            self.assertEqual(len(exp.summarize(rows,{})['shorter']),1)
            proof['nominal_m'] = .0004
            with self.assertRaisesRegex(ValueError,'prefix'):
                exp.summarize(rows,{})
