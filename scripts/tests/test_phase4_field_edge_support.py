"""Test the distinction between a strong local edge and a sufficient span."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_field_edge_support as study
from phase4_field_edge_support import HOME,read,sha

P = HOME/study.ID
PIN = '13ff49b9c179c9e1a73d31d0eaedf7d9905ac92b25bfb11028b7efd233c63852'


class FarEdge(unittest.TestCase):
    def test_same_frame_support(self):
        self.assertEqual(sha(P/'summary.json'),PIN)
        parent = sha(HOME/study.paired.FOLLOW/'comparison.json')
        self.assertEqual(read(P/'start.json'),study.plan(parent))
        self.assertEqual(read(P/'lock.json'),dict(start=sha(P/'start.json'),predictions=sha(P/'scores.json')))
        data = read(P/'scores.json')
        rows = data['rows']
        report = study.summarize(**data)
        self.assertEqual(read(P/'summary.json'),dict(report,parent=parent,
            lock=sha(P/'lock.json'),scores=sha(P/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['independent_trials'])
        self.assertEqual(report['changed_arrivals'],['probe_1_0'])
        old = rows[study.paired.previous.ID]['probe_2_0']['field_2']['edge']
        self.assertFalse(old['axis'])
        self.assertEqual(old['original']['any'][2],351)
        self.assertEqual(old['wide']['any'][2],356)
        old['axis'] = True
        with self.assertRaises(ValueError):
            study.summarize(**data)

    def test_isolated_pixels(self):
        u = np.arange(-190,191)
        mask = np.zeros((7,len(u)),bool)
        self.assertIsNone(study.extent(u,mask)['any'])
        mask[:,10:370] = True
        mask[0,370] = True
        e = study.extent(u,mask)
        self.assertEqual(e['any'],[-180,180,360])
        self.assertEqual(e['strong'],[-180,179,359])
