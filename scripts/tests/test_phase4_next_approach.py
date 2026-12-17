"""Interior progress must be observed on two distinct, closed, stationary images."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import phase4_next_approach as study
from phase4_next_approach import path,read,sha,SLOTS


class NextApproach(unittest.TestCase):
    def test_duplicate_or_moving_pair(self):
        row = dict(q=[.1]*6,steps=352,stamp=12.,shutter=dict(sensor=1,serial=19),digest='a'*64)
        after = dict(row,steps=353,stamp=12.05,shutter=dict(sensor=1,serial=20),digest='b'*64)
        for bad in [dict(after,steps=352),dict(after,q=[0.]*6),dict(after,stamp=12.),
                    dict(after,digest=row['digest']),dict(after,shutter=dict(sensor=2,serial=20)),
                    dict(after,shutter=dict(sensor=1,serial=21))]:
            with self.assertRaisesRegex(ValueError,'stale or changed pair'):
                path.pair([None,None],[row,bad],None,None,'remote')

    def test_closed_travel_only(self):
        folder = study.HOME/study.ID
        report,rows = [read(folder/(k+'.json')) for k in ('summary','scores')]
        self.assertEqual(sha(folder/'summary.json'),'fb862d4e47f03f4ef4edbefd266f39807c2a4251a3f8721ac960c3377a72a88a')
        self.assertEqual(sha(folder/'lock.json'),'8c9c0b038f176361176773ed40dafb0770c2cdd7d8960f45654666fbd02fe916')
        self.assertEqual(read(folder/'start.json'),study.registration())
        self.assertEqual(read(folder/'lock.json')['start'],sha(folder/'start.json'))
        self.assertEqual(report,dict(study.summarize(rows),lock=sha(folder/'lock.json'),
                                     scores=sha(folder/'scores.json')))
        self.assertEqual([report[k] for k in ('slots','reproduced_approaches','reproduced_strokes',
                         'available','proposed','corroborated','unsupported','actual_third_bites')],
                         [4,3,2,2,2,2,0,0])
        self.assertFalse(report['authority'] or report['online'] or report['qualification'])
        self.assertEqual([n for n,v in rows.items() if v['corroborated']],[SLOTS[0],SLOTS[2]])
        for tag,value in [('prefix',3),('steps',354),('travel_mm',15.)]:
            bad = deepcopy(rows)
            bad[SLOTS[0]]['plan'][tag] = value
            with self.assertRaises(ValueError):
                study.summarize(bad)
        rows[SLOTS[0]]['geometry'][1]['min_clearance_mm'] = .1
        with self.assertRaises(ValueError):
            study.summarize(rows)


if __name__=='__main__':
    unittest.main()
