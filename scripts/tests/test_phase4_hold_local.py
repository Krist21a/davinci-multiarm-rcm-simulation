"""Preserve all paired flow inputs and check failures, control clocks and optical coverage."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_hold_local as experiment
from phase4_hold_local import HOME,read,sha


def verify(test,module,pin):
    folder = HOME/module.ID
    plan,lock,rows,r = [read(folder/(k+'.json')) for k in ('start','lock','scores','summary')]
    test.assertEqual(sha(folder/'summary.json'),pin)
    test.assertEqual(lock['start'],sha(folder/'start.json'))
    for f,digest in plan['files'].items():
        test.assertEqual(sha(ROOT/f),digest,f)
    test.assertEqual(r,dict(module.summarize(rows),scores=sha(folder/'scores.json'),lock=sha(folder/'lock.json')))
    test.assertEqual(r['calls'],452)
    test.assertEqual(r['near_samples'],207)
    test.assertEqual(r['complete_possible'],34)
    test.assertEqual(sum(r['first_stop'].values()),36)
    test.assertFalse(r['authority'] or r['qualification'] or r['new_families'] or r['passed'])
    test.assertEqual(r['stages']['absent']['actions'],{'missing':36})
    test.assertEqual(r['stages']['lost']['actions'],{'missing':34})
    return rows,r


class HoldLocalTest(unittest.TestCase):
    def test_current_only(self):
        rows,r = verify(self,experiment,'836eb199f3e165a65fe753aee2d07631f4f76a143795c5a90924ccfa88b2ae27')
        self.assertTrue(r['endpoint'])
        self.assertEqual(r['complete'],0)
        self.assertEqual(r['first_stop'],{'near':35,'interrupted':1})
        self.assertEqual(list(r['column14'].values()),[828,828,798,0,0])
        bad = deepcopy(rows)
        bad[experiment.NAMES[0]]['near']['counts']['agreement'][2] = 5
        with self.assertRaises(ValueError):
            experiment.summarize(bad)
        bad = deepcopy(rows)
        bad[experiment.NAMES[0]]['open']['counts']['depth'][2] = 3
        with self.assertRaises(ValueError):
            experiment.summarize(bad)


if __name__=='__main__':
    unittest.main()
