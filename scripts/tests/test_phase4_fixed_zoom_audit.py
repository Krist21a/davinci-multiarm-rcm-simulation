"""Replicate the fixed detector zoom independently of motor localization."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_fixed_zoom_audit as study


class FixedZoom(unittest.TestCase):
    def test_projection_is_structural_order(self):
        nodes = np.zeros((14,24,3))
        nodes[:,:,2] = .13
        nodes[:,:,0] = np.arange(24)*.001
        nodes[:,:,1] = np.arange(14)[:,None]*.001
        expected = [[x,y] for y in range(0,12,2) for x in (9,14)]
        t = np.array([.02,.01,-.01])
        np.testing.assert_allclose(study.project(nodes+t,np.eye(3),t),
                                   255.5-study.WINDOW.FOCAL*np.array(expected)/130.)
        nodes[-1,-1,2] = 0.
        with self.assertRaisesRegex(ValueError,'invalid mesh'):
            study.project(nodes,np.eye(3),np.zeros(3))

    def test_disjoint_frames_and_scoring_only(self):
        root = study.HOME/study.ID
        self.assertEqual(study.sha(root/'summary.json'),'6e0476cc3b95b95f012fab3297a56d3d411ecbaf91796d121327fa8903208c3b')
        self.assertEqual(study.read(root/'start.json'),study.plan())
        self.assertEqual(study.read(root/'lock.json')['start'],study.sha(root/'start.json'))
        rows = study.read(root/'scores.json')
        s = study.read(root/'summary.json')
        self.assertEqual(s,dict(study.summarize(rows),lock=study.sha(root/'lock.json'),scores=study.sha(root/'scores.json')))
        earlier = study.read(study.STUDY/'scores.json')
        self.assertTrue({v['digest'] for v in earlier.values()}.isdisjoint(
            v['digest'] for v in rows['frames'].values()))
        self.assertEqual(s['initial'],dict(n=24,native=22,zoom=24))
        self.assertEqual(s['cut'],dict(n=61,native=0,zoom=0))
        self.assertTrue(s['replicated'])
        self.assertFalse(s['authority'] or s['qualification'] or s['new_families'])
        for group in s['locations'].values():
            for area in group.values():
                self.assertGreater(area['zoom']['rms_px'],area['native']['rms_px'])
                for kind in ('wide','narrow'):
                    self.assertEqual(area[kind]['supported'],area['points'])
        for i in (0,1):
            bad = deepcopy(rows)
            bad['frames'][study.CASES[i]]['zoom'] = bool(i)
            self.assertFalse(study.summarize(bad)['replicated'])
        rows['geometry'][study.INITIAL[0]]['rays']['narrow'][0]['nearer'] = 10
        with self.assertRaisesRegex(ValueError,'invalid ray counts'):
            study.summarize(rows)
