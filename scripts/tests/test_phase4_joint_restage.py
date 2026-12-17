"""Check immutable development evidence and counterexamples."""
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_joint_restage_replay as study


class Development(unittest.TestCase):
    def test_sealed(self):
        home = study.HOME/study.ID
        self.assertEqual(study.read(home/'start.json'),study.registration())
        self.assertEqual(study.sha(home/'lock.json'),'1ec7218d68b58e0acb55aaba235de702be0f014347f3e75d8678b95719eedb45')
        self.assertEqual(study.sha(home/'summary.json'),'6a3fd1851558e689a8fa852a7c481b6dcaf0246438136649fb5d41d4eebdd6c2')
        report = study.summarize(study.read(home/'scores.json'))
        self.assertEqual(study.read(home/'summary.json'),dict(report,lock=study.sha(home/'lock.json'),
                         scores=study.sha(home/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['new_cuts'])
        self.assertEqual((report['fallback'],report['exact'],report['displaced']),(1,4,4))
        self.assertTrue(report['passed'])
        body = study.read(home/'scores.json')
        candidate = next(c for c in body.values() if c['fallback'])
        self.assertEqual(candidate['tests'][0]['prefix'],9)
        candidate['budget']['setback_mm'] = .01
        with self.assertRaises(ValueError):
            study.summarize(body)

    def test_live_binding(self):
        from unittest.mock import patch
        local = study.local
        original = local.chain.near
        def inspect(out,lua,port,jobs):
            self.assertIs(local.distal.previous.near,local.near)
            self.assertIsNot(local.prior.near,local.near)
            return 'verified'
        with patch.object(local.prior,'worker',inspect):
            self.assertEqual(local.worker(None,None,None,None),'verified')
        with local.development():
            self.assertIs(local.chain.near,local.near)
        self.assertIs(local.chain.near,original)

    def test_coverage(self):
        rows = study.read(study.HOME/study.ID/'scores.json')
        rows.pop(next(iter(rows)))
        with self.assertRaises(ValueError):
            study.summarize(rows)
