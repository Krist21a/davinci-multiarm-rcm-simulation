"""A preview cannot manufacture a placement or claim a newly executed cut."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests')]
import phase4_third_center_preview as study
from phase4_third_center_preview import read,sha


class ThirdCentrePreview(unittest.TestCase):
    def test_preserve_veto(self):
        failure = dict(error='unsupported image')
        early = dict(bisector=failure)
        self.assertEqual(study.predict_one('unused',early,None,None),dict(preview=failure))
        self.assertEqual(study.predict_one('unused',{},None,None),{})

    def test_disallow_incorrect_frozen_grade(self):
        rows = deepcopy(read(study.HOME/study.ID/'scores.json'))
        target = rows[study.TRIALS[-1]+'/'+study.SLOTS[-1]]
        target['tests'][0]['lost'] += 1
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'16548f8ebf58687fcda6563125a65125ffb7c3fa641ad2547b3c8c3c99f67dc2')
        self.assertEqual(sha(root/'lock.json'),'0e43f41502e5b1b92dd4a59ff032830fb8c074624a99033af2f7beca908eef81')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertEqual((report['ready'],report['exact'],report['lost']),(31,31,0))
        self.assertEqual(report['displaced'],[23,7])
        self.assertTrue(report['no_guide'] and report['passed'])
        self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
