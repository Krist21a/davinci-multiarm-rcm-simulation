"""A single fresh optical authorization per simulated stroke, no extra closure after the endpoint."""
import numpy as np
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_chain_v6 as exp
import phase4_chain_bank_audit as audit
from run_phase4_visual_chain_v6 import HOME,ROOT,read,sha,SLOTS,live
from phase4_chain_consensus import chain


class BankStage(unittest.TestCase):
    def test_original_policy_restored(self):
        before = chain.near,chain.prepare
        with live.current.development(),live.development():
            self.assertEqual((chain.near,chain.prepare),(live.near,live.prepare))
            self.assertIs(chain.control.prepare,live.current.prepare)
        self.assertEqual((chain.near,chain.prepare),before)
        self.assertEqual(read(exp.SPEC)['seed_base'],read(exp.previous.SPEC)['seed_base']+4)
        self.assertEqual(live.script(),exp.previous.live.script())

    def test_independent_views(self):
        plan = dict(prefix=7,views=[{'u':[1,0,0],'v':[0,1,0]}]*2,digests=['1','2'])
        ref = dict(digest='0',axes=np.eye(3))
        pair = [dict(prefix=7,u=np.array([1.,0.,0.]),v=np.array([0.,1.,0.]),digest=k) for k in ('3','4')]
        axes,record = live.prior.live.estimate(plan,pair,ref)
        np.testing.assert_array_equal(axes,np.eye(3))
        self.assertEqual(record['parked_deg'],[0.,0.])
        for replacement in (dict(digest='1'),dict(prefix=5),dict(u=np.array([0.,0.,1.]))):
            with self.assertRaises(ValueError):
                live.prior.live.estimate(plan,[pair[0],dict(pair[1],**replacement)],ref)

    def test_live_results(self):
        root = HOME/exp.ID
        folder = root/'chain'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['bank_protocol'],read(exp.SPEC))
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'29ae3ec618722d0962f7773454f0d6cf6ef4b40471d44f3d3a867db28cedbe1f')
        self.assertEqual(read(proof)['start'],sha(root/'registration.json'))
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        raw = read(root/'lock.json')
        self.assertEqual(sha(root/'lock.json'),'eaf880703ac1b99ac7f2beff725b3fca03c22c8c5d5894c97a655fad1eae801a')
        self.assertEqual(raw['combined.lua'],batch['shutter'])
        for file in ('registration.json','outcomes.json'):
            self.assertEqual(sha(root/file),raw[file])
        for name in ('audit','continuation','chain'):
            self.assertEqual(sha(root/name/'start.json'),read(root/name/'lock.json')['start'])
        plan = read(folder/'start.json')
        self.assertEqual(plan['script'],sha(Path(audit.replay.prior.__file__)))
        self.assertEqual(plan['parent'],sha(Path(audit.previous.prior.replay.__file__)))
        self.assertEqual(plan['consensus'],sha(Path(audit.replay.base.base.base.__file__)))
        self.assertEqual(plan['visible'],sha(Path(audit.replay.base.base.__file__)))
        self.assertEqual(plan['budget_replay'],sha(Path(audit.replay.base.__file__)))
        self.assertEqual(plan['planner'],sha(Path(live.prior.budget.__file__)))
        self.assertEqual(plan['frontier'],sha(live.WORKER))
        self.assertEqual(plan['series'],sha(Path(audit.replay.series.__file__)))
        self.assertEqual(plan['bank_replay'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['rim'],sha(Path(live.rim.__file__)))
        self.assertEqual(plan['controller'],sha(Path(live.current.__file__)))
        self.assertEqual(plan['supplement'],sha(Path(live.current.supplement.__file__)))
        self.assertEqual(plan['initial'],sha(root/'audit/lock.json'))
        self.assertEqual(plan['optical'],sha(root/'continuation/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(sha(folder/'lock.json'),'741c8cad19e18ba47d56897bd3a3012e7d823d4ab9a988603ffa3b477835bbb0')
        self.assertEqual(sha(folder/'summary.json'),'f09502ec44dbd1cd6020e4c5e283bb7329325f7ab105623371b4d2e35647dfb0')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.budget.__file__))))
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['closures'],[3,3,3,3])
        self.assertEqual(report['exact'],[4,4,4,0])
        self.assertEqual([report[k] for k in ('steps','visits','accepted','verified_hold','verified')],
                         [1892,16,16,112,0])
        self.assertEqual([report[k]['timely_200_ms'] for k in ('processing','roundtrip','work','hold')],
                         [16,0,54,111])
        self.assertEqual([report[k] for k in ('additional','accepted_extra','verified_extra')],
                         [24,24,24])
        self.assertEqual([report[k] for k in ('bank_attempts','bank_confirmed','bank_covered','final_plans')],
                         [4,4,2,0])
        self.assertFalse(report['authority'] or report['qualification'])
        self.assertEqual(report['off_axis'],0)
        self.assertEqual([report[k] for k in ('third_openings','fourth_openings','withdrawals','released')],
                         [4,0,0,0])
        self.assertEqual(report['passed'],False)
        bad = deepcopy(rows)
        first = next(v['visits']['fourth'] for v in bad.values() if v['visits'].get('fourth',{}).get('accepted'))
        first['frontier']['original']['status'] = 'UNKNOWN'
        with self.assertRaises(ValueError):
            audit.summarize(bad)
        for row in rows.values():
            self.assertEqual(row['verified'],audit.previous.verified(row))
            if row['verified']:
                self.assertEqual([x['target'] for x in row['damage']['events']],[3,5,7,9])
                self.assertTrue(row['withdrawn'] and row['released'] and row['damage']['exact'])
                self.assertFalse(row['damage']['off_centre'])


if __name__=='__main__':
    unittest.main()
