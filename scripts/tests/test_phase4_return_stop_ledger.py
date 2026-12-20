"""Failure attribution cannot promote a prior static observation to evidence for a later stop."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import phase4_return_stop_ledger as ledger


class StopLedgerTests(unittest.TestCase):
    def test_repeated_exposures_are_not_independent_recoveries(self):
        data = ledger.inspect()
        report = ledger.summarize(data)
        self.assertEqual(sum(x['count'] for x in report.values()),36)
        self.assertEqual(report['conflicting_readings'],
                         dict(count=9,paired=9,image_pairs=1,material_snapshots=1,all_in_band=0))
        self.assertEqual(report['recovery_veto'],
                         dict(count=9,paired=9,image_pairs=3,material_snapshots=3,all_in_band=9))
        self.assertEqual(report['missing_support']['count'],14)
        for group in data.values():
            reading = group['probe_0_0']
            self.assertEqual((reading['hd'],reading['transverse']),('in_band','would_pull'))
            self.assertEqual(set(reading['material'].values()),{'would_pull'})

    def test_earlier_wide_capture_cannot_be_used_for_a_later_decision(self):
        path = ledger.HOME/'phase4_confirmed_rows_v1'
        a = ledger.read(path/'recovery/scores.json')['probe_3_0']
        b = ledger.read(path/'dual/scores.json')['probe_3_0']
        self.assertLess(b['rows'][-1]['tick'],b['steps'])
        x = ledger.record(a,b)
        self.assertEqual(x['category'],'missing_support')
        self.assertFalse(x['paired'])
        self.assertNotIn('material',x)
        b['steps'] = b['rows'][-1]['tick']
        with self.assertRaises(ValueError):
            ledger.record(a,b)

    def test_reject_duplicate_or_unbound_inputs(self):
        for names in (('normal_resume_v1',)*2,('../unrelated',)):
            with self.assertRaises(ValueError):
                ledger.inspect(names)
        with self.assertRaises(ValueError):
            ledger.summarize({'missing':{}})
