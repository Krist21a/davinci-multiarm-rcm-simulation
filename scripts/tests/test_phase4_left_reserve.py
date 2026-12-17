"""Test the screened translation, independent face calculation and incomplete evidence refusal."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_left_reserve as study
from phase4_left_reserve import HOME,ROOT,read,sha,geometry

FOLDER = HOME/study.ID


class Reserve(unittest.TestCase):
    def test_reproduce(self):
        start = read(FOLDER/'start.json')
        cfg = read(study.SPEC)
        self.assertEqual(start['plan'],cfg)
        self.assertEqual(sha(study.SPEC),study.PIN)
        self.assertEqual(sha(HOME/study.exp.ID/'lock.json'),start['physical'])
        self.assertEqual(sha(HOME/study.exp.ID/'recovery/summary.json'),cfg['summary'])
        self.assertEqual(sha(FOLDER/'summary.json'),'70a56c16eb7dbc58a9346d71371ff569916e313568c600af26e79068a874432b')
        for path,pin in start['sources'].items():
            self.assertEqual(sha(ROOT/path),pin)
        rows = read(FOLDER/'candidates.json')
        report = study.summarize(cfg,rows)
        self.assertEqual(read(FOLDER/'summary.json'),dict(report,registration=sha(FOLDER/'start.json'),
                                                        candidates=sha(FOLDER/'candidates.json')))
        self.assertEqual((report['tested'],report['eligible'],report['stages']),(152,8,16))
        self.assertEqual(report['selected']['position_mm'],[4.,1.5])
        self.assertEqual(report['selected']['common'],[147,171,172])
        self.assertEqual(report['reference']['common'],[171])
        self.assertFalse(report['qualification'] or report['new_grips'])
        for pos in study.grid(cfg):
            self.assertLessEqual(np.linalg.norm(np.subtract(pos,cfg['entry_mm'])),.70+1.e-10)
        rows[study.SLOTS[-1]]['stages'].pop('final')
        with self.assertRaises(ValueError):
            study.summarize(cfg,rows)

    def test_triangle_hits(self):
        normal = np.array([0.,0.,1.])
        rng = np.random.default_rng(431)
        vertices = rng.uniform(-1.,1.,(150,3))
        triangles = np.arange(150).reshape(-1,3)
        points = np.vstack((rng.uniform(-.6,.6,(287,3)),[2.,2.,2.]))
        for sign in (1,-1):
            actual = study.face(points,normal,(vertices,triangles),sign)
            expected = []
            for point in points:
                try:
                    value = geometry.audit.inner_face([point],normal,vertices,triangles,sign)[0]
                except ValueError as exc:
                    self.assertEqual(str(exc),'missing opposing jaw triangle')
                    value = np.inf
                expected.append(value)
            np.testing.assert_allclose(actual,expected,rtol=0.,atol=1.e-10)
            self.assertEqual(actual[-1],np.inf)

    def test_no_candidate_if_not_common(self):
        cfg = read(study.SPEC)
        rows = read(FOLDER/'candidates.json')
        final = rows[study.SLOTS[-1]]['stages']['final']
        for row in final:
            row.clear()
        self.assertIsNone(study.summarize(cfg,rows)['selected'])


if __name__=='__main__':
    unittest.main()
