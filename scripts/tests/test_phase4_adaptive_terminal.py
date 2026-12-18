"""No new actuator permissions. An allocation has its own independently verified travel receipt."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_adaptive_terminal as planner
import phase4_adaptive_terminal_audit as audit

class AdaptiveTerminal(unittest.TestCase):
    def test_verify_limit_and_allocation(self):
        cap = dict(mode='allocated',refusal='no common closed pose',source='restage',
                   fraction=.75,trim_mm=.2,approach_mm=.15,setback_mm=.05,limit_mm=1.82)
        audit.validate(cap,1.80)
        for change in (dict(source='split'),dict(refusal='camera'),dict(fraction=.7499),
                       dict(approach_mm=.02),dict(setback_mm=.02),dict(limit_mm=2.1)):
            with self.assertRaises(ValueError):
                audit.validate(dict(cap,**change),1.8)
        with self.assertRaises(ValueError):
            audit.validate(cap,1.82)

    def test_no_later_observations_and_no_replacement_after_success(self):
        keys = planner.allocation.budget.tags(3)[:2]
        cycle = dict(images={keys[0]:{},keys[1]:{},'fourth_stage':{}},approach={},proof={})
        d = dict(cycles={'3':cycle},observations={'settled':{}},fourth={},truth='unavailable')
        d.update({k:dict(digest=k) for k in keys})
        plan = dict(preferred=True)
        with patch.object(planner.allocation,'inspect',return_value=dict(baseline=dict(plan=plan))) as spy:
            self.assertIs(planner.near(d,3),plan)
            data = spy.call_args.args[0][0]
            self.assertNotIn('truth',data)
            self.assertEqual(list(data['cycles']['3']['images']),list(keys))
            self.assertNotIn('proof',data['cycles']['3'])
        refused = dict(error='changed optical station')
        with patch.object(planner.allocation,'inspect',return_value=dict(baseline=refused,furthest=refused)):
            with self.assertRaisesRegex(ValueError,'changed optical station'):
                planner.near(d,3)

    def test_original_summary_unmodified(self):
        from run_phase4_visual_resume_v7 import HOME,ID,read
        rows = read(HOME/ID/'resume/scores.json')
        batch = read(HOME/ID/'registration.json')
        control = audit.original.summarize(rows,batch)
        extra = audit.summarize(rows,batch)
        self.assertEqual(extra.pop('allocated'),0)
        extra.pop('allocation_reader')
        self.assertEqual(extra,control)
