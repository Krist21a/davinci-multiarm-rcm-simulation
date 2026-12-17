"""Passive-only control in the last pair of stationary terminal observations."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_terminal_hold as stage
import phase4_distal_series as replay


class PassiveOnly(unittest.TestCase):
    def test_signs_and_quality(self):
        for e in (-.21,-.12,0.,.12,.121):
            action = stage.expected_action(e,.05)
            self.assertEqual(stage.no_pull(action,e,.05),e<=.12)
        for row in (('overstretch_veto',.18,.05),('in_band',-.21,.05),('in_band',.1,.16),
                    ('missing',None,None),('in_band',float('nan'),0.),('in_band',True,.01)):
            self.assertFalse(stage.no_pull(*row))
        for tick,active in ((35,True),(36,None),(34,False),(37,False)):
            with self.assertRaises(ValueError):
                stage.permission({},tick,active)

    def test_on_known_physical_returns(self):
        rows = replay.read(replay.HOME/replay.exp.ID/'chain/scores.json')
        actual = [v['physical'] for x in rows.values() for k,v in x['hold'].items() if k in stage.TAGS]
        self.assertEqual(len(actual),5)
        self.assertTrue(all(stage.no_pull(x['action'],x['width_deficit_mm'],x['mad_mm']) for x in actual))
        self.assertEqual(sum(x['agrees'] for x in actual),1)

    def test_passive_keeps_the_original_request_veto(self):
        xyz = [[[.01,0.,.13],[0.,0.,0.],[0.,0.,.13],[0.,0.,0.]] for i in range(4)]
        def view(values):
            return dict(facts=dict(xyz=values,visible=8,lifted=8,on_sheet=8,by_column=[4,0,4,0],
                        pairs={'1-14':4,'1-22':0,'9-22':0}))
        for shift in (.00025,-.00025):
            reply = view(xyz)
            now = reply['current'] = view([[[.01+shift,0.,.13],*r[1:]] for r in xyz])
            m = now['measurement'] = stage.current.supplement.primary.span(reply,now)
            event = dict(reply=reply,timing=stage.CLOCK.assess(False,207.))
            fresh = stage.passive(event,35)
            self.assertIs(fresh['timing']['functional'],shift>0.)
            self.assertFalse(fresh['timing']['timely_200_ms'] or fresh['active_test']['functional'])
            self.assertEqual(fresh['passive']['requested_m'],0.)
            self.assertEqual(fresh['passive']['action'],m['action'])
            self.assertFalse(stage.passive(dict(event,adjacent={}),35)['timing']['functional'])
