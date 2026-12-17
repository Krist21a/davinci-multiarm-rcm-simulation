"""Verify registration, the two historical stops and the difference between parked and continuous HOLD."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_transfer as transfer
from phase4_hold_transfer import HOME,ID,read,sha


class HoldTransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = HOME/ID
        cls.rows = read(cls.folder/'scores.json')
        cls.report = read(cls.folder/'summary.json')

    def test_archive(self):
        root,r = self.folder,self.report
        plan,lock = [read(root/(n+'.json')) for n in ('start','lock')]
        self.assertEqual(sha(root/'summary.json'),'28c04d28b09132fdfb1b819773ffb5378d7a8b075d5f5cde1280335db5aa910d')
        self.assertEqual(lock['start'],sha(root/'start.json'))
        self.assertEqual(plan['parent'],sha(transfer.BASE/'summary.json'))
        self.assertEqual(plan['choice'],10)
        self.assertEqual(transfer.worker.OFFSETS[plan['choice']],(-1,-1))
        self.assertEqual(len(set(plan['seeds'])),36)
        self.assertFalse(set(plan['names'])&set(read(transfer.BASE/'start.json')['names']))
        self.assertLess(max(plan['seeds']),4241012)
        for path,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),digest,path)
        self.assertEqual(r,dict(transfer.summarize(self.rows),lock=sha(root/'lock.json'),scores=sha(root/'scores.json')))
        self.assertEqual(r['calls'],452)
        self.assertFalse(r['qualification'] or r['authority'] or r['new_families'] or r['passed'])
        expected = [36,35,35,35,35,34,34,34,34,34,36,36,34]
        self.assertEqual([v['n'] for v in r['stages'].values()],expected)
        self.assertEqual(sum(r['first_stop'].values()),36)
        self.assertEqual(r['stages']['absent']['actions'],{'missing':36})
        self.assertEqual(r['stages']['lost']['actions'],{'missing':34})

    def test_no_credit_for_reappearance(self):
        record = dict(action='in_band',physical=dict(action='in_band',agrees=True),ms=200.)
        self.assertTrue(transfer.accepted(record))
        self.assertFalse(transfer.accepted(dict(record,ms=200.0001)))
        self.assertFalse(transfer.accepted(dict(record,action='missing',physical=None)))
        self.assertFalse(transfer.accepted(dict(record,physical=dict(action='would_pull',agrees=False))))
        bad = deepcopy(self.rows)
        del bad[transfer.NAMES[0]]['near']
        with self.assertRaises(ValueError):
            transfer.summarize(bad)
        bad = deepcopy(self.rows)
        bad[transfer.NAMES[0]]['park']['ids'][0] = bad[transfer.NAMES[1]]['arrival']['ids'][0]
        with self.assertRaises(ValueError):
            transfer.summarize(bad)

    def test_transfer_and_continuity_are_distinct(self):
        report = self.report
        self.assertTrue(report['endpoint'])
        self.assertEqual(report['first_stop'],{'near':35,'interrupted':1})
        self.assertEqual(report['complete'],0)
        for role,item in report['stages'].items():
            self.assertLess(item['max_ms'],200.)
            self.assertEqual(item['mismatches'],0)
            if role in ('near','verify','adjusted','settled','open','advanced'):
                self.assertEqual(item['actions'],{'missing':item['n']})
            else:
                self.assertEqual(item['verified'],item['n'])
        self.assertEqual(report['stages']['park']['verified'],34)
        self.assertLess(report['stages']['park']['max_error_mm'],.052)


if __name__=='__main__':
    unittest.main()
