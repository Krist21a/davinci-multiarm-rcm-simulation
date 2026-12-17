"""One measuring method per arm of the comparison, fixed over every original exposure."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_second_relative as study
from phase4_second_relative import read,sha,HOME,ID


class RelativeTest(unittest.TestCase):
    def test_all_frames(self):
        folder = HOME/ID
        plan,lock,rows,report = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'230a10bf6f07d88d06cb88f12e6087bdba35c851e1f61160c376a3bd3b21c7bb')
        self.assertEqual(sha(folder/'start.json'),lock['start'])
        self.assertEqual(report,dict(study.summarize(rows),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json')))
        for filename,pin in plan['files'].items():
            self.assertEqual(sha(ROOT/filename),pin,filename)
        self.assertEqual([report[k] for k in ('frames','histories','interrupted')],[104,56,6])
        counts = report['comparison']
        self.assertEqual([counts[key][mode]['precise'] for key in ('history','new','near')
                          for mode in study.KINDS],[15,8,1,0,1,0])
        self.assertEqual(report['sweep']['off_centre'],2)
        self.assertFalse(report['sweep']['passed'] or report['authority'] or report['qualification'])
        rows[study.RECENT[0]]['near']['relative']['errors_mm'][0] = -1.
        with self.assertRaises(ValueError):
            study.summarize(rows)

    def test_precision_and_repeatability_are_separate(self):
        group = [dict(relative=dict(errors_mm=[.01,.01],repeat_mm=.05)),
                 dict(relative=dict(errors_mm=[.05,.04],repeat_mm=.01)),
                 dict(relative=dict(errors_mm=[.03,.03],repeat_mm=.051))]
        result = study.stats(group,'relative')
        self.assertEqual(result['precise'],1)
        self.assertEqual(result['stable'],2)


if __name__=='__main__':
    unittest.main()
