"""Keep recent development histories complete and separate function from time."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_recent as study
from phase4_hold_recent import read,sha,HOME,ID,NAMES


class RecentTest(unittest.TestCase):
    def test_reports(self):
        folder = HOME/ID
        plan,lock,rows,r = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(folder/'summary.json'),'eb8c1ee13a6096d33ae8e4795b52c9312ba50736754506249c29517e1d005628')
        self.assertEqual(lock['start'],sha(folder/'start.json'))
        for f,digest in plan['files'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(r,dict(study.summarize(rows),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json')))
        self.assertEqual(r['functional'],dict(complete=12,interrupted=4,stopped=0,calls=174,verified=174,
                         all_available=True,timely_200_ms=174,continuous=False))
        self.assertEqual(r['near_verified'],77)
        self.assertEqual(list(r['column14'].values()),[308,308,303,303,303])
        self.assertEqual(r['stages']['absent']['actions'],dict(missing=16))
        self.assertEqual(r['stages']['lost']['actions'],dict(missing=12))
        self.assertFalse(r['passed'] or r['authority'] or r['qualification'] or r['new_families'])
        self.assertTrue(set(NAMES).isdisjoint(study.source.NAMES))
        slow = deepcopy(rows)
        slow[NAMES[0]]['advanced']['ms'] = 500.
        late = study.summarize(slow)
        self.assertEqual(late['complete'],11)
        self.assertEqual(late['functional']['complete'],12)
        self.assertEqual(late['functional']['timely_200_ms'],173)
        slow[NAMES[0]]['advanced'].update(action='missing',physical=None)
        self.assertEqual(study.summarize(slow)['functional']['complete'],11)
        slow[NAMES[0]].pop('advanced')
        with self.assertRaises(ValueError):
            study.summarize(slow)


if __name__=='__main__':
    unittest.main()
