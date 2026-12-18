"""Incomplete optical supports cannot borrow a simulated fourth row."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','vision','learn','tests')]
import phase4_hold_dropout as study
from phase4_hold_dropout import sha,read


class MissingRows(unittest.TestCase):
    def test_bounds_are_sharp(self):
        for rows in ((.3,-.1,.07),(-1.,-2.,-1.),(.12,.12,.12)):
            low,high = study.envelope(rows)
            values = [np.median([*rows,x]) for x in (-10.,*rows,0.,10.)]
            self.assertEqual([low,high],[min(values),max(values)])
        for bad in ([.1,.2],[.1,.2,.3,.4],[.1,.2,np.nan]):
            with self.assertRaises(ValueError):
                study.envelope(bad)

    def test_veto_only(self):
        for values,action,ok in [([.01,.02,.24],'in_band',False),([.12]*3,'in_band',True),
                                 ([-.2]*3,'overstretch_veto',False),([-.2,0.,.2],'dispersion',False)]:
            item = study.reading([4,6,7],values)
            self.assertEqual((item['action'],item['robust']),(action,ok))

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'ec0452e6094963a1e7f7c7e61be65ed639b62b7e70faddad224d4def2a5ca784')
        self.assertEqual(sha(root/'lock.json'),'e8e591c852c9a63da9fea4e07aa86d21feb5c218f2d78904100de7be116513fb')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        self.assertEqual(read(root/'start.json'),study.plan())
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        self.assertEqual(report['events'],329)
        self.assertEqual(report['dropped']['n'],4*report['full']['n'])
        self.assertEqual(report['dropped']['remaining'],130)
