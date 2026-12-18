"""Separate apparent lip, physical shape and projected scale errors on a frozen shutter."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_terminal_projection_error as study
from phase4_terminal_projection_error import read,sha


class TerminalProjection(unittest.TestCase):
    def test_parts_and_orientation(self):
        r = dict(stations=[[2.,j] for j in range(0,12,2)],angle=0.,front=[3.,9.25],mm=9.23)
        r['planar'] = study.planar(r)
        self.assertEqual(r['planar'],dict.fromkeys(study.MODES,9.25))
        parts = study.split(r,np.array([2.,9.]),[[2.,7.5],[2.,9.5]])
        for k,v in dict(front=.25,shape=.5,stations=-.5,perspective=-.02,total=.23).items():
            self.assertAlmostEqual(parts[k],v)
        with self.assertRaisesRegex(ValueError,'inverted'):
            study.planar(dict(r,angle=np.pi))

    def test_station_rejection(self):
        points = [[1.,float(i)] for i in range(6)]
        for i in (0,4,5):
            values = points.copy()
            values[i] = None
            with self.assertRaisesRegex(ValueError,'missing station'):
                study.axes(values,0.)
        with self.assertRaisesRegex(ValueError,'missing historical slot'):
            study.summarize({})

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'3a7c91382a1ccc26eafaa59938882eb14b68eada2c05801ee5d104f52ac11942')
        self.assertEqual(sha(root/'lock.json'),'a376a402a50ebc1d3e4348d22925262cb1811a103b660776567af45d8acc0f1e')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual([m['n'] for m in report['mounts']],[5,8,5,4])
        self.assertEqual(report['visits'],22)
        self.assertFalse(report['authority'] or report['qualification'])
        self.assertLess(report['overall']['parts']['perspective']['mae_mm'],.01)
        self.assertGreater(report['mounts'][1]['parts']['total']['mean_mm'],.2)
