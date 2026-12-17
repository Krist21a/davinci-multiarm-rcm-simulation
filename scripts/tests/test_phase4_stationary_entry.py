"""Unchanged per-read checks and original timing comparison on frozen entry poses."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_stationary_entry_replay as study
from phase4_stationary_entry_replay import entry,read,sha


class StationaryEntry(unittest.TestCase):
    def test_unchanged_clock(self):
        row = dict(parts_ns=[20000000,30000000,15000000,99000000,30000000,7747000],
                   ms=201747000*1.e-6,call=dict(ms=98.3168,late=False))
        original = deepcopy(row)
        result = entry.timing(row)
        self.assertEqual(row,original)
        self.assertFalse(result['strict'] or result['timely_200_ms'])
        self.assertTrue(result['functional'])
        for item in [dict(row,ms=199.),dict(row,call=dict(ms=108.,late=False)),
                     dict(row,parts_ns=[1,2,3]),dict(row,call=dict(ms=98.,late=True))]:
            with self.assertRaises(ValueError):
                entry.timing(item)

    def test_scoped_decision(self):
        original = entry.original.Sequence,entry.bind.credential,entry.paired.gate.proposal
        check = entry.near.stage.timed
        with entry.development():
            self.assertIs(entry.original.Sequence,entry.Sequence)
            self.assertIs(entry.bind.credential,entry.credential)
            self.assertIs(entry.paired.gate.proposal,entry.proposal)
            with self.assertRaises(ValueError):
                entry.near.stage.timed(201.)
            model,limits,_ = study.exp.first.reach.constants()
            station = read(study.HOME/study.exp.ID/'registration.json')['station']
            stream = entry.Sequence(model,limits,station)
            q = np.zeros(6)
            stream.pending = ('near',14.,q,None)
            stream.index = 4
            self.assertIsNone(stream.consume(14.,q,True,201.747))
            with self.assertRaises(ValueError):
                stream.consume(14.,q,True,201.747)
            self.assertIs(entry.near.stage.timed,check)
        self.assertEqual((entry.original.Sequence,entry.bind.credential,entry.paired.gate.proposal),original)

    def test_real_late_observations(self):
        root = study.HOME/study.ID
        self.assertEqual(read(root/'start.json'),study.registration())
        self.assertEqual(sha(root/'summary.json'),'be279e89f01b762c457373e0b6a7158a7673be331fe09e013210826118cc67fb')
        self.assertEqual(sha(root/'lock.json'),'3a093182f4e6f75dc0339332cc44764f94ad17289be18ee63877f5960cac96f3')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        rows = read(root/'scores.json')
        result = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(result,lock=sha(root/'lock.json'),
                                                        scores=sha(root/'scores.json')))
        self.assertEqual([result[k] for k in ('slots','exposures','original','functional','timely_200_ms',
                          'negatives','tickets','new_commands','new_cuts')],[4,24,21,24,21,120,1,0,0])
        self.assertFalse(result['qualification'] or result['authority'])
        late = [v for r in rows.values() for v in r['frames'].values() if not v['accepted']]
        np.testing.assert_allclose([v['clock']['ms'] for v in late],[201.747,211.804,209.2467])
        self.assertTrue(all(v['clock']['functional'] and not v['clock']['strict'] and v['reader_ms']<200.
                            for v in late))
        late[0]['clock']['strict'] = True
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
