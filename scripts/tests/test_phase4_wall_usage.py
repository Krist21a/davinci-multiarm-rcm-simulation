"""Keep actual terminal wall use separate from whole-trial completion and frozen planning."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_wall_usage as audit
import phase4_second_transfer_check as study
from phase4_wall_usage import read,sha


class WallUsage(unittest.TestCase):
    def test_usage(self):
        path = audit.ROOT/'usage.json'
        report = read(path)
        self.assertEqual(sha(path),'20aa24ed480a3caf225f9a1bee6b29621bcee280bcd0c92861b5011fb43315b4')
        self.assertEqual(report['study'],sha(audit.ROOT/'resume/summary.json'))
        self.assertEqual(report['source'],sha(Path(audit.__file__)))
        self.assertEqual(report,dict(audit.summarize(report['rows']),rows=report['rows'],
                         study=report['study'],source=report['source']))
        count = sum(r['verified'] for r in report['rows'].values())
        self.assertEqual(count,read(audit.ROOT/'resume/summary.json')['verified'])
        self.assertEqual((count,report['used'],report['recovered']),(3,0,0))
        case = next(v for v in report['rows'].values() if v['verified'])
        case['views']['fourth_park']['actual']['requested_m'] = .0001
        with self.assertRaises(ValueError):
            audit.summarize(report['rows'])

    def test_four_executed_second_cuts(self):
        path = study.HOME/study.ID
        self.assertEqual(sha(path/'summary.json'),'8ed1c32ca88713c87774c2cf615f0790d0edbc4c72c0493dd2a8ba4300ce0a39')
        self.assertEqual(sha(path/'lock.json'),'882d8b5a0f53ba6a32cdfae7c1856445cf5be70af114d6d61532936f3cebd881')
        self.assertEqual(read(path/'lock.json')['start'],sha(path/'start.json'))
        self.assertEqual(study.registration(),read(path/'start.json'))
        rows = read(path/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(path/'summary.json'),dict(report,lock=sha(path/'lock.json'),
                         scores=sha(path/'scores.json')))
        self.assertFalse(report['new_cuts'] or report['authority'] or report['qualification'])
        self.assertEqual(report['counts']['length'],dict(staged=3,exact=4,both=3))
        initial = rows['probe_2_0']['results']['original']
        self.assertEqual(initial['missing'],[[107,132]])
        bad = deepcopy(rows)
        bad['probe_2_0']['results']['original']['missing'] = []
        with self.assertRaises(ValueError):
            study.summarize(bad)
        rows['probe_0_0']['results']['original']['staged'][0]['admissible'] = False
        with self.assertRaises(ValueError):
            study.summarize(rows)
