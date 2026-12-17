"""A diagnostic viewpoint request does not complete a movement or a cut."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_field_landmarks as reader
from test_phase4_view_feedback import RIG,frame


def candidate(now,reference=None):
    ref = frame() if reference is None else reference
    def wrap(view):
        return dict(view=view,tool=view['tool_uv'] is not None)
    return reader.propose(RIG,wrap(ref),wrap(now),(.5,-1.,.08),np.eye(3),np.zeros(3))


class Landmarks(unittest.TestCase):
    def test_different_purposes(self):
        self.assertEqual(candidate(frame())['status'],'CONFIRM')
        self.assertEqual(candidate(frame(-45.))['step']['mode'],'tracking')
        result = candidate(frame(obstacle=True,tool=False))
        self.assertEqual(result['status'],'REQUEST')
        self.assertEqual(result['step']['mode'],'parallax')
        self.assertLess(result['clearance_px'],10.)
        self.assertLessEqual(np.linalg.norm(result['step']['delta_deg']),1.25+1.e-9)

    def test_absent_keypoints(self):
        for ref in (frame(tool=False),frame(obstacle=True)):
            self.assertEqual(candidate(frame(),ref)['status'],'HOLD')
        self.assertEqual(candidate(frame(tool=False))['status'],'HOLD')

    def test_no_authority(self):
        rows = {k:dict(frames=[],first=dict(status='HOLD')) for k in reader.SLOTS}
        report = reader.summarize(rows)
        self.assertEqual(report['samples'],0)
        self.assertFalse(any(report[k] for k in ('actual_moves','active_recoveries','authority','qualification')))
        rows[reader.SLOTS[0]]['first'] = dict(status='CONFIRM')
        with self.assertRaises(ValueError):
            reader.summarize(rows)

    def test_real_images(self):
        root = reader.ROOT/'validation/task'
        folder = root/reader.ID
        report = reader.read(folder/'summary.json')
        self.assertEqual(reader.sha(folder/'summary.json'),'0d2bba8be1d67ee47d297a1b1c3f05655b44a225b42d6288ed3fdb0bd2b79f48')
        self.assertEqual(reader.sha(folder/'start.json'),report['start'])
        self.assertEqual(reader.sha(folder/'observations.json'),report['observations'])
        plan = reader.read(folder/'start.json')
        self.assertEqual(plan['source'],'phase4_field_probe_v3')
        for name,pin in plan['sources'].items():
            self.assertEqual(reader.sha(reader.ROOT/name),pin,name)
        source = root/plan['source']
        self.assertEqual(reader.sha(source/'field/summary.json'),plan['report'])
        self.assertEqual(reader.sha(source/'lock.json'),plan['physical'])
        self.assertEqual(reader.read(source/'field/summary.json')['observations'],report['samples'])
        rows = reader.read(folder/'observations.json')
        self.assertEqual(report,dict(reader.summarize(rows),start=report['start'],observations=report['observations']))
        self.assertEqual(len({img['digest'] for v in rows.values() for img in v['frames']}),report['samples'])
        self.assertFalse(report['active_recoveries'] or report['actual_moves'] or report['authority'])
