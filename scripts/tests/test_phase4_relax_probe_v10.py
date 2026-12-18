"""V10 changes only the pre-move second-stroke choice inside a closed rehearsal."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_relax_probe_v10 as exp


class ReserveTrial(unittest.TestCase):
    def test_new_streams_same_recovery(self):
        old = exp.prior.inputs()
        new = exp.inputs()
        self.assertEqual(new['closed_stage']['seed_base'],4241212)
        for k in ('station','probes','joint','controllers','cases','shutter','explicit_ranges'):
            self.assertEqual(old[k],new[k])
        for k in ('slots','sensing','routing','result','fixture','execution'):
            self.assertEqual(old['binding']['relax_protocol'][k],new['binding']['relax_protocol'][k])
        self.assertIs(exp.Trial,exp.prior.Trial)
        self.assertIs(exp.test.recovery,exp.prior.test.recovery)
        self.assertEqual([v.scenario for v in exp.live.conditions(new).values()],['nominal','relax_large']*2)

    def test_optical_binding_scoped(self):
        planner = exp.study.live
        old = planner.current.closed
        with exp.optics(),exp.audit.current.development():
            self.assertIs(planner.control.policy.closed_start,exp.closed)
            self.assertIs(exp.audit.optical.Recovery,exp.confirmation.Recovery)
            self.assertIs(planner.control.prepare,planner.prepare)
        self.assertIs(planner.current.closed,old)

    def test_selection_enforces_forecast(self):
        old = dict(proposal=dict(digests=['a','b']),retreat_mm=0.)
        record = dict(digest='a',correction_mm=-.2,error_mm=.41,accepted=False)
        chosen = dict(proposal=dict(digests=['a','b'],changed=True),retreat_mm=.05,
                      forecast=[dict(digest=k,accepted=True) for k in 'ab'])
        obj = dict(approach=[record,dict(record,digest='b')],plans=dict(baseline=old,first=chosen))
        with patch.object(exp.study.policy,'candidates',return_value=obj):
            self.assertEqual(exp.closed(),chosen['proposal'])
            chosen['retreat_mm'] = .11
            with self.assertRaisesRegex(ValueError,'reserve'):
                exp.closed()
            chosen['retreat_mm'] = .05
            chosen['forecast'][0]['accepted'] = False
            with self.assertRaisesRegex(ValueError,'reserve'):
                exp.closed()
            obj['plans']['first'] = old
            self.assertEqual(exp.closed(),old['proposal'])
