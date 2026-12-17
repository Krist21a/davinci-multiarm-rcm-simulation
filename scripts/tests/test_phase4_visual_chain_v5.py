"""A single fresh optical authorization per simulated stroke, no extra closure after the endpoint."""
import numpy as np
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_chain_v5 as exp
import phase4_chain_budget_audit as audit
from run_phase4_visual_chain_v5 import HOME,ROOT,read,sha,SLOTS,live
from phase4_chain_consensus import chain


class BudgetStage(unittest.TestCase):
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
        axes,record = live.live.estimate(plan,pair,ref)
        np.testing.assert_array_equal(axes,np.eye(3))
        self.assertEqual(record['parked_deg'],[0.,0.])
        for replacement in (dict(digest='1'),dict(prefix=5),dict(u=np.array([0.,0.,1.]))):
            with self.assertRaises(ValueError):
                live.live.estimate(plan,[pair[0],dict(pair[1],**replacement)],ref)

    def test_live_results(self):
        root = HOME/exp.ID
        folder = root/'chain'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['budget_protocol'],read(exp.SPEC))
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'65da29d29a918cac76a9d3b95861589c47d25f246f9b7b487b77c91c1e20fe76')
        self.assertEqual(read(proof)['start'],sha(root/'registration.json'))
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        raw = read(root/'lock.json')
        self.assertEqual(sha(root/'lock.json'),'5de83b3dfbcfb43d44cc5032d071ff85b897b39e46bd5f5a9e50c889ed56e1af')
        self.assertEqual(raw['combined.lua'],batch['shutter'])
        for file in ('registration.json','outcomes.json'):
            self.assertEqual(sha(root/file),raw[file])
        for name in ('audit','continuation','chain'):
            self.assertEqual(sha(root/name/'start.json'),read(root/name/'lock.json')['start'])
        plan = read(folder/'start.json')
        self.assertEqual(plan['script'],sha(Path(audit.replay.prior.__file__)))
        self.assertEqual(plan['parent'],sha(Path(audit.previous.prior.replay.__file__)))
        self.assertEqual(plan['consensus'],sha(Path(audit.replay.base.base.__file__)))
        self.assertEqual(plan['visible'],sha(Path(audit.replay.base.__file__)))
        self.assertEqual(plan['budget_replay'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['planner'],sha(Path(live.budget.__file__)))
        self.assertEqual(plan['rim'],sha(Path(live.rim.__file__)))
        self.assertEqual(plan['controller'],sha(Path(live.current.__file__)))
        self.assertEqual(plan['supplement'],sha(Path(live.current.supplement.__file__)))
        self.assertEqual(plan['initial'],sha(root/'audit/lock.json'))
        self.assertEqual(plan['optical'],sha(root/'continuation/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(sha(folder/'lock.json'),'a239fdffb3d845bc7ff25a0b138c261a4f7a0cddd3cd049bac9a23e601cd5555')
        self.assertEqual(sha(folder/'summary.json'),'b48b4a41b352206dc09dd3c25c45c73d74cb3979c2d36bf5c181a51dc5d57720')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.visible.__file__))))
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['closures'],[3,3,3,3])
        self.assertEqual(report['exact'],[4,4,4,0])
        self.assertEqual([report[k] for k in ('steps','visits','accepted','verified_hold','verified')],
                         [1828,16,12,104,0])
        self.assertEqual([report[k]['timely_200_ms'] for k in ('processing','roundtrip','work','hold')],[16,0,52,101])
        self.assertEqual([report[k] for k in ('additional','accepted_extra','verified_extra')],[15,15,15])
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        self.assertEqual([report[k] for k in ('off_axis','third_openings','fourth_openings','parked')],[0,4,0,16])
        for row in rows.values():
            self.assertTrue(all(c['checkpoint'] and c['passed'] for c in row['damage']['events']))
            self.assertFalse(row['withdrawn'] or row['released'])
            self.assertEqual(row['error'],'inconsistent review readings')
        self.assertEqual(report['final_plans'],0)
        bad = deepcopy(rows)
        bad[SLOTS[0]]['directions']['third_stage']['parked_deg'] = [0.]
        with self.assertRaises(ValueError):
            audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
