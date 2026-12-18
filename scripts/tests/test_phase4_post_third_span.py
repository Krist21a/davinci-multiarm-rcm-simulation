"""A change in a cross-cut span need not be a change in within-bank distances."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_post_third_span as study
from phase4_post_third_span import read,sha


class ReturnSpan(unittest.TestCase):
    def test_chord_projection(self):
        x = np.zeros((14,24,3))
        x[:,:,0] = np.arange(24)*.001
        y = x.copy()
        y[:,12:,0] += .0003
        a = study.chords(x,[4,5],1,14)
        b = study.chords(y,[4,5],1,14)
        np.testing.assert_allclose(a-b,[[0.,-.3,0.]]*2,atol=1.e-11)
        y[:,12:,1] += .001
        c = study.chords(y,[4,5],1,14)
        np.testing.assert_allclose(c.sum(1),np.hypot(13.3,1.))
        with self.assertRaises(ValueError):
            study.chords(y,[4,5],1,9)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'a463cc0ecaebec8c699c838b0f2f005a1a174aefbd528546a9c88980d2d7c185')
        self.assertEqual(sha(root/'lock.json'),'36fcf437812a7c57965156ac5465f682abf8dde17b11d65994612d5a9962b53d')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['views'],report['refused']),(48,65,3))
        self.assertEqual(report['rejected_in_band'],3)
        self.assertFalse(report['authority'])
