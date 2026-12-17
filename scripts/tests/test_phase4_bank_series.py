"""No promotion of a late wide reading without common performance and intact controls."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_bank_series as study
from phase4_bank_series import HOME,ROOT,read,sha


class BankSeries(unittest.TestCase):
    def test_fixed_comparison(self):
        folder = HOME/study.ID
        plan = read(folder/'start.json')
        self.assertEqual(plan,study.registration())
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin)
        self.assertEqual(sha(folder/'lock.json'),'440ac660cc876298feb55fbedd62993dd6524b48cf9a3dd7a63e86277a8a1394')
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(sha(folder/'summary.json'),'e71014290b2ceeb9a91ea016d8d42e329dca9d5b21eabf8c3b613791ed4c9122')
        rows = read(folder/'scores.json')
        summary = study.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(summary,lock=sha(folder/'lock.json'),
                                                         scores=sha(folder/'scores.json')))
        self.assertEqual([summary[k] for k in ('cases','early','accepted','late')],[4,12,16,4])
        self.assertTrue(summary['passed'])
        self.assertFalse(summary['authority'] or summary['qualification'] or summary['new_cuts'])
        invalid = deepcopy(rows)
        invalid[study.SLOTS[0]]['fourth']['original'][0] = 'UNKNOWN'
        with self.assertRaises(ValueError):
            study.summarize(invalid)

    def test_scope(self):
        for a,b in ((5.,5.),(7.,8.),(6.,7.),(9.,9.)):
            self.assertFalse(study.live.use(dict(tag='closed_secondary',mm=a,post_mm=b)))
        self.assertTrue(study.live.use(dict(tag='closed_secondary',mm=7.,post_mm=7.1)))
        self.assertFalse(study.live.use(dict(tag='entrance_work_ref')))


if __name__=='__main__':
    unittest.main()
