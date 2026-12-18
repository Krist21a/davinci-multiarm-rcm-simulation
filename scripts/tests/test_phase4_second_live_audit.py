"""Separate live measurement error from frozen-path scores."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_second_live_audit as audit
from phase4_second_live_audit import read,sha


class SecondLiveEvidence(unittest.TestCase):
    def test_all_staged_measurements(self):
        folder = audit.HOME/audit.ID
        start = read(folder/'start.json')
        self.assertEqual(sha(folder/'summary.json'),'ed3d0cfb7256153c1aadd6873096a86f6f11f81921cc7d4d11f05fba32eb8d31')
        self.assertEqual(start['source'],sha(Path(audit.__file__)))
        self.assertEqual(start['reader'],sha(Path(audit.stage.__file__)))
        self.assertEqual(start['summary'],sha(audit.ARCHIVE/'resume/summary.json'))
        self.assertEqual(start['physical'],sha(audit.ARCHIVE/'lock.json'))
        rows = read(folder/'scores.json')
        stats = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(stats,start=sha(folder/'start.json'),
                         scores=sha(folder/'scores.json')))
        self.assertEqual((stats['frames'],stats['original_ready'],stats['confirmed'],stats['exact'],
                          stats['invalid'],stats['complete']),(8,4,4,4,0,2))
        self.assertGreater(stats['mae_mm']['wall'],stats['mae_mm']['raw'])
        bad = deepcopy(rows)
        first = bad[audit.SLOTS[0]]['shots']
        first[0]['digest'] = first[1]['digest']
        with self.assertRaises(ValueError):
            audit.summarize(bad)
