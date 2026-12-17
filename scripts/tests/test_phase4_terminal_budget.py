"""No endpoint credit for a physical cut that also severed a side connection."""
import numpy as np
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_terminal_budget_replay as study
from phase4_terminal_budget_replay import HOME,ROOT,read,sha


class TerminalBudget(unittest.TestCase):
    def test_capped_path(self):
        a,b = np.zeros(3),np.array([0.,.002,0.])
        for mode in study.local.MODES:
            q,end,trim = study.local.fit(a,b,1.8,mode)
            self.assertAlmostEqual(trim,.20)
            self.assertAlmostEqual(1000.*np.linalg.norm(end-q),1.8)
            self.assertTrue(a[1]<=q[1]<end[1]<=b[1])
        with self.assertRaises(ValueError):
            study.local.budget(dict(status='TARGET_CERT',prefix=9,closures=4,token=[4,37]))
        with self.assertRaises(ValueError):
            study.local.fit(a,b,.1,'restage')

    def test_fixed_comparison(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'2a9a897ebc277834407aa2d7d40cdd69cfbf01022c4a88f70b7929ffbc5c479c')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'d7b1dd8b5c9ad35af3b133fa7884711b76d57f21c900d06d96a79b32445a601d')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual(summary['applicable'],1)
        self.assertEqual(summary['chosen'],'split')
        self.assertEqual(summary['ranks'],{'restage':[0,0],'split':[1,1],'shorten':[1,1]})
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_cuts'])
        name = study.exp.ID+'/'+study.SLOTS[1]
        self.assertEqual(rows[name]['restage']['tests'][0]['off_centre'],[[204,228]])
        self.assertEqual(rows[name]['split']['tests'][0]['off_centre'],[])
        bad = deepcopy(rows)
        bad[name]['split']['budget']['limit_mm'] = 1.
        with self.assertRaises(ValueError):
            study.summarize(bad)


if __name__=='__main__':
    unittest.main()
