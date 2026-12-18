"""Check the effective worker and sealed comparison, not only the configured reader name."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import run_phase4_support_resume_v3 as exp
from run_phase4_support_resume_v3 import evaluation,read,HOME,sha,integration
import phase4_flow_depth_score as score

wall = evaluation.wall
flow = score.study


class Combined(unittest.TestCase):
    def test_real_program_and_required_flow(self):
        item = dict(current=dict(measurement=dict(action='missing')),alignment=wall.CHOICE,
                    wall_samples=[{}],flow_receipt=dict(program=wall.PIN,corrected_pairs=1,wall_candidates=1))
        wall.verify(item)
        for key,value in [('program','0'*64),('corrected_pairs',0),('wall_candidates',0)]:
            changed = deepcopy(item)
            changed['flow_receipt'][key] = value
            with self.assertRaises(ValueError):
                wall.verify(changed)
        self.assertEqual(sha(wall.WORKER),wall.PIN)
        with exp.optics():
            self.assertIs(wall.wall.WARM,wall.combined)
        self.assertIs(wall.wall.WARM,wall.ORIGINAL)

    def test_control_and_per_frame_receipts(self):
        def data(tag):
            return dict(reply=dict(current={} if tag!='arrival' else None,flow_receipt=dict(
                        program=wall.PIN,corrected_pairs=int(tag!='arrival'),wall_candidates=0)))
        d = dict(hold=dict(arrival=data('arrival'),confirm=data('confirm')),
                 recovery=dict(observed=['recovery_0']),recovery_0=dict(event=data('recover')),cycles={})
        self.assertEqual(len(evaluation.receipts(d)),3)
        d['recovery_0']['event']['reply']['flow_receipt']['corrected_pairs'] = 0
        with self.assertRaises(ValueError):
            evaluation.receipts(d)

    def test_paired_inputs(self):
        p = HOME/flow.ID
        self.assertEqual(sha(p/'summary.json'),integration.PIN)
        self.assertEqual(read(p/'start.json'),flow.plan())
        report = score.summarize(read(p/'scores.json'))
        self.assertEqual(read(p/'summary.json'),dict(report,scores=sha(p/'scores.json'),lock=sha(p/'lock.json')))
        self.assertEqual(sha(p/'lock.json'),score.VISION)
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(report['sections']['entry']['calibrated']['correct'],110)
        self.assertEqual(report['sections']['second']['calibrated']['correct'],183)
        self.assertFalse(report['eligible'])

    def test_calibrated_worker_matches_every_frame(self):
        p = HOME/integration.ID
        self.assertEqual(read(p/'start.json'),integration.plan())
        self.assertEqual(sha(p/'summary.json'),read(exp.SPEC)['integration'])
        rows = read(p/'scores.json')
        self.assertEqual(read(p/'summary.json'),dict(integration.summarize(rows),
            scores=sha(p/'scores.json'),start=sha(p/'start.json')))
        rows[next(iter(rows))]['confirm']['corrected_pairs'] = 0
        with self.assertRaises(ValueError):
            integration.summarize(rows)
