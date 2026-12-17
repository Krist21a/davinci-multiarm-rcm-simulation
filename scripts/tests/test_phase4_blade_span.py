"""Both ends of the projected blade must be supported by measured optical geometry."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_blade_span_replay as replay
from phase4_blade_span_replay import local


class FullSpan(unittest.TestCase):
    def setUp(self):
        self.ref = dict(axes=np.eye(3),entrance=np.zeros(3),digest='a')
        self.views = [dict(target=[x,.0075,0.],prefix=7,digest=k) for x,k in ((.00001,'b'),(.00003,'c'))]
        self.tip = np.array([.00020,.0076,.00001])
        self.line = np.array([.00065,.0105,.00002])

    def test_transverse_change_only(self):
        positions = []
        for mode in ('current','shared','entry'):
            p,m = local.transverse(self.ref,self.views,self.tip,self.line,mode)
            self.assertEqual(m['digests'],['a','b','c'])
            self.assertLess(m['entrance_mm'],0.)
            self.assertGreater(min(m['distal_mm']),0.)
            np.testing.assert_array_equal(p[1:],self.tip[1:])
            positions.append(p[0])
        self.assertAlmostEqual(positions[0]-positions[2],.00002)
        self.assertAlmostEqual(positions[1],.5*(positions[0]+positions[2]))

    def test_mismatched_inputs(self):
        for key,value in [('prefix',5),('target',[.001,.007,0.]),('target',[0.,0.,0.])]:
            bad = deepcopy(self.views)
            bad[1][key] = value
            with self.assertRaises(ValueError):
                local.transverse(self.ref,bad,self.tip,self.line,'entry')
        with self.assertRaises(ValueError):
            local.transverse(self.ref,self.views,self.tip,-self.line,'current')

    def test_no_fixture_credit(self):
        root = replay.HOME/replay.ID
        self.assertEqual(replay.sha(root/'summary.json'),'5812c6e42b9a4e56cf3643d0e403ecb31f9eb493622acea52c043a826fe5dcfc')
        self.assertEqual(replay.read(root/'start.json'),replay.registration())
        self.assertEqual(replay.read(root/'lock.json')['start'],replay.sha(root/'start.json'))
        scores = replay.read(root/'scores.json')
        report = replay.summarize(scores)
        self.assertEqual(replay.read(root/'summary.json'),dict(report,scores=replay.sha(root/'scores.json'),
                                                                lock=replay.sha(root/'lock.json')))
        self.assertEqual((report['slots'],report['applicable']),(12,11))
        self.assertFalse(report['new_cuts'] or report['authority'] or report['qualification'])
        self.assertEqual(report['chosen'] is not None,report['passed'])
        for case in scores.values():
            if not case:
                continue
            for record in case.values():
                if 'tests' not in record:
                    continue
                if record['passed']:
                    self.assertEqual(record['tests'][0]['lost'],18)
                    self.assertFalse(record['tests'][0]['off_centre'])
        bad = deepcopy(scores)
        value = next(v for case in bad.values() for v in case.values() if v['passed'])
        value['tests'][0]['lost'] = 19
        with self.assertRaises(ValueError):
            replay.summarize(bad)
        with self.assertRaises(ValueError):
            replay.summarize(dict(list(scores.items())[:-1]))
