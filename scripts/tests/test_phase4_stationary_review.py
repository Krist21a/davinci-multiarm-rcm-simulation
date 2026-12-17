"""Aggregate processing is a performance measure only in the stationary development protocol."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_stationary_review_replay as study
from phase4_stationary_review_replay import policy,read,sha


class StationaryReview(unittest.TestCase):
    def test_separate_clocks_and_original_deadline(self):
        item = dict(wide=dict(ready_to_reply_ms=159.),narrow=dict(ready_ms=42.),
                    acquisition_ms=[33.,120.],processing_ms=201.)
        expected = deepcopy(item)
        before = policy.bind.checked,policy.gate.reference,policy.review.reconcile
        with policy.development():
            self.assertIs(policy.bind.checked,policy.checked)
            self.assertIs(policy.gate.reference,policy.reference)
            self.assertIs(policy.review.reconcile,policy.after_first)
            actual = policy.clocks(item)
            self.assertTrue(actual['processing']['functional'])
            self.assertFalse(actual['processing']['strict'])
            self.assertEqual(actual['processing']['ms'],201.)
            with self.assertRaises(policy.fsm.Stop):
                policy.bind.deadline(item['processing_ms'])
        self.assertEqual(item,expected)
        self.assertEqual((policy.bind.checked,policy.gate.reference,policy.review.reconcile),before)
        for wrong in [200.,float('nan'),float('inf'),None,-1.,False]:
            with self.assertRaises(policy.fsm.Stop):
                policy.clocks(dict(item,processing_ms=wrong))

    def test_all_original_visits_and_negatives(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'be8555acc1ff0e45b6be57c5b634d46b28d0d771a7841fd4ad2cd3445951e250')
        self.assertEqual(sha(root/'lock.json'),'4e07b383abe91823decc8f7d90dfd8e32a3acadbe0d8deca6abe3fb15713f265')
        self.assertEqual(read(root/'start.json'),study.registration())
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        rows = read(root/'scores.json')
        result = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(result,lock=sha(root/'lock.json'),
                                                        scores=sha(root/'scores.json')))
        self.assertEqual([result[k] for k in ('histories','visits','original','functional','negatives',
                          'processing_200_ms','round_trip_200_ms','commands')],[8,15,14,15,120,14,0,0])
        self.assertFalse(result['qualification'] or result['authority'])
        last, = rows[study.NAMES[-1]]
        self.assertEqual(last['status'],'UNCUT')
        self.assertFalse(last['original'] or last['processing']['strict'])
        self.assertGreater(last['processing']['ms'],200.)
        last['negatives'].pop()
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
