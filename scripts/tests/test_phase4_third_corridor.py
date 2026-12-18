"""Check material identity, disconnected bands, censoring and historical anchors."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_third_corridor as study
from phase4_third_corridor import GRID,EXPECTED,read,sha


class Corridor(unittest.TestCase):
    def test_first_failure_even_if_success_returns(self):
        nominal = sorted(map(list,EXPECTED))
        hits = [nominal for _ in GRID]
        hits[GRID.index(-4)] = [[10,11],*nominal]
        hits[GRID.index(8)] = nominal[:-1]
        sides,centres = study.window(hits)
        self.assertEqual(sides,[(.03,'extra_entrance'),(.07,'miss_tip')])
        self.assertEqual(centres,{2})
        self.assertNotIn(0,centres)

    def test_grid_limit_is_censored(self):
        nominal = sorted(map(list,EXPECTED))
        hits = [nominal for _ in GRID]
        sides,centres = study.window(hits)
        self.assertEqual(sides,[(.12,'censored')]*2)
        self.assertEqual(centres,set(range(-7,8)))
        with self.assertRaisesRegex(ValueError,'missing offset'):
            study.window(hits[:-1])
        hits[GRID.index(0)] = nominal[1:]
        with self.assertRaisesRegex(ValueError,'nominal'):
            study.window(hits)
        hits[GRID.index(0)] = [nominal[0],*nominal]
        with self.assertRaisesRegex(ValueError,'malformed'):
            study.window(hits)

    def test_exact_byte_reuse_and_full_coverage(self):
        a = np.array([1.,2.,3.,4.])
        self.assertEqual(study.signature(a),study.signature(a.copy()))
        self.assertNotEqual(study.signature(a),study.signature(a.reshape(2,2)))
        self.assertNotEqual(study.signature(a),study.signature(np.nextafter(a,0)))
        with self.assertRaisesRegex(ValueError,'missing slot'):
            study.summarize({})

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'bcdf9a3c6b46c37b1ef66ae6901293c1b4f7f53ae1cdef76043a25a7b5709efa')
        self.assertEqual(sha(root/'lock.json'),'25f3a2ecaa436772a8cbbd019540dc5b7b0a3146e142fb0ed2443dcaead4adb0')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['slots'],report['available'],report['comparisons']),(52,43,2150))
        self.assertEqual(report['anchors'],258)
        a,b = (report['stats'][k] for k in study.MODES)
        self.assertEqual((a['overall']['nominal_band'],b['overall']['nominal_band']),(10,32))
        self.assertEqual([m['any_band'] for m in b['mounts']],[11,0,11,10])
        self.assertEqual(b['overall']['common_mm'],[])
        self.assertFalse(report['authority'] or report['qualification'])
