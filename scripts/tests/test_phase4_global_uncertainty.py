"""No learned offsets, no cross-cohort contamination and no clearance by a wide-only result."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/k)
                for k in ('task','analysis','tests','vision','learn','build')]
import phase4_global_uncertainty_audit as audit
from phase4_global_uncertainty_audit import eye,HOME,read,sha,NEW


class GlobalUncertainty(unittest.TestCase):
    def test_interval_straddles_boundary(self):
        for x in (.12,-.12):
            self.assertEqual(eye.endpoints(x,0.)['state'],'quiet')
            self.assertEqual(eye.endpoints(x,.01)['state'],eye.UNKNOWN)
        self.assertEqual(eye.endpoints(None,1.)['state'],eye.UNKNOWN)
        self.assertEqual(eye.endpoints(-.31,.1)['state'],'outward')
        for x in (-.1,float('inf'),True,float('nan')):
            with self.assertRaises(ValueError):
                eye.endpoints(0.,x)

    def test_wide_only_never_confirms_and_cannot_override(self):
        def label(a,b,c):
            measured = dict(zip(eye.SOURCES,(a,b,c),strict=True))
            out = eye.screen(measured,{k:.04 for k in eye.SOURCES})
            self.assertFalse(out['authority'])
            return out['labels']['combined']
        for values in [(None,0.,0.),(None,.55,None),(.10,.5,.5),(-.34,.7,.4),(None,.6,-.6)]:
            self.assertEqual(label(*values),eye.UNKNOWN)
        self.assertEqual(label(None,.55,.64),'inward')
        self.assertEqual(label(-.34,-.3,-.4),'outward')

    def test_held_out_labels_never_enter_measurements(self):
        rows = read(audit.PARENT/'scores.json')
        for name in (next(iter(rows)),NEW):
            original = audit.prediction(rows,name)
            self.assertNotIn(name,original['calibration']['train'])
            self.assertNotIn(NEW,original['calibration']['train'])
            changed = deepcopy(rows)
            for _,x,_ in audit.cases(changed[name]):
                x['relative']['full']['mm'] = 200.
                x['relative']['full']['action'] = 'would_pull'
            self.assertEqual(audit.prediction(changed,name),original)
        ref = audit.calibration(rows,NEW)
        self.assertEqual((ref['count'],ref['unique'],ref['excluded']),(100,74,0))

    def test_recalculate_all_sealed_observations(self):
        p = HOME/audit.ID
        self.assertEqual(sha(p/'lock.json'),'660783b77047db7c5f16fc269f178638970875fb932cdc2b92dc96e7434d69bf')
        self.assertEqual(sha(p/'summary.json'),'a65c43d534a97f45c7da8dd906ee1086e022784ce8428618534f9cd6abfd95cd')
        self.assertEqual(read(p/'start.json'),audit.plan())
        self.assertEqual(read(p/'lock.json')['start'],sha(p/'start.json'))
        data = read(audit.PARENT/'scores.json')
        predictions = {k:audit.prediction(data,k) for k in data}
        rows = audit.grade(data,predictions)
        self.assertEqual(rows,read(p/'scores.json'))
        summary = audit.summarize(rows)
        self.assertEqual(dict(summary,lock=sha(p/'lock.json'),scores=sha(p/'scores.json')),read(p/'summary.json'))
        self.assertFalse(summary['prospective'] or summary['authority'] or summary['autonomous_completions'])
        self.assertEqual(summary['total']['intervals']['jaw_texture']['miss'],4)
        expected = ((99,2,3),(76,0,28),(8,0,96),(79,0,25))
        for k,values in zip(eye.METHODS,expected,strict=True):
            m = summary['total']['methods'][k]
            self.assertEqual((m['correct'],m['wrong'],m['unknown']),values)
        predictions[NEW]['calibration']['samples']['jaw_texture']['max_mm'] = 0.
        with self.assertRaisesRegex(ValueError,'different prediction'):
            audit.grade(data,predictions)
