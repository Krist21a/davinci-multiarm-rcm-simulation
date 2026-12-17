"""The token from the live Veto and the JSON archive must give the same planning input."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_terminal_receipt as fixed


def current():
    return dict(accepted=True,token=[3,29],work=dict(closures=3,tick=28),
                verdict=dict(token=(3,29),status='BELOW_CERT',prefix=7,closures=3,primary=6.9,upper=7.6))


class Receipt(unittest.TestCase):
    def test_live_roundtrip(self):
        live = current()
        archived = json.loads(json.dumps(live))
        with self.assertRaises(ValueError):
            fixed.prior.budget.budget(live['verdict'])
        self.assertEqual(fixed.canonical(live),archived)
        self.assertEqual(fixed.canonical(archived),archived)
        self.assertIsInstance(live['verdict']['token'],tuple)
        self.assertAlmostEqual(fixed.prior.budget.budget(fixed.canonical(live)['verdict']),1.88)

    def test_stale_and_invalid(self):
        for key,value in (('accepted',False),('token',[3,28]),('token',[3,29.]),
                          ('work',dict(closures=2,tick=28)),('work',dict(closures=3,tick=29))):
            with self.assertRaises(ValueError):
                fixed.canonical(dict(current(),**{key:value}))
        for token in ([3,28],(3,29.),[True,29],(4,37),[3],None,'3,29'):
            pair = current()
            pair['verdict']['token'] = token
            with self.assertRaises(ValueError):
                fixed.canonical(pair)
        for key,value in (('status','TARGET_CERT'),('prefix',9),('upper',9.),('closures',2)):
            pair = current()
            pair['verdict'][key] = value
            with self.assertRaises(ValueError):
                fixed.prior.budget.budget(fixed.canonical(pair)['verdict'])

    def test_worker_binding(self):
        def inside(*args):
            with fixed.prior.development():
                self.assertIs(fixed.chain.near,fixed.near)
                with patch.object(fixed,'ORIGINAL',lambda d,n: d):
                    record = dict(fourth=current())
                    original = deepcopy(record)
                    self.assertEqual(fixed.chain.near(record,3),json.loads(json.dumps(record)))
                    self.assertEqual(record,original)
                    self.assertIs(fixed.chain.near(record,2),record)
        with patch.object(fixed.previous,'worker',inside):
            fixed.worker(None,None,None,None)
        self.assertIs(fixed.prior.near,fixed.ORIGINAL)


if __name__=='__main__':
    unittest.main()
