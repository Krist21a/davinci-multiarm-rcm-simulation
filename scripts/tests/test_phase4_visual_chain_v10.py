"""A single fresh optical authorization per simulated stroke, no extra closure after the endpoint."""
import numpy as np
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_chain_v10 as exp
import phase4_chain_short_audit as audit
from run_phase4_visual_chain_v10 import HOME,ROOT,read,sha,SLOTS,live
from phase4_chain_consensus import chain


class ShortStage(unittest.TestCase):
    def test_original_policy_restored(self):
        before = chain.near,chain.prepare
        with live.current.development(),live.development():
            self.assertEqual((chain.near,chain.prepare),(live.near,live.prepare))
            self.assertIs(chain.control.prepare,live.current.prepare)
        self.assertEqual((chain.near,chain.prepare),before)
        self.assertEqual(read(exp.SPEC)['seed_base'],4241104)
        self.assertEqual(live.script(),exp.previous.live.script())

    def test_independent_views(self):
        plan = dict(prefix=7,views=[{'u':[1,0,0],'v':[0,1,0]}]*2,digests=['1','2'])
        ref = dict(digest='0',axes=np.eye(3))
        pair = [dict(prefix=7,u=np.array([1.,0.,0.]),v=np.array([0.,1.,0.]),digest=k) for k in ('3','4')]
        axes,record = live.planner.live.estimate(plan,pair,ref)
        np.testing.assert_array_equal(axes,np.eye(3))
        self.assertEqual(record['parked_deg'],[0.,0.])
        for replacement in (dict(digest='1'),dict(prefix=5),dict(u=np.array([0.,0.,1.]))):
            with self.assertRaises(ValueError):
                live.planner.live.estimate(plan,[pair[0],dict(pair[1],**replacement)],ref)

    def test_live_results(self):
        root = HOME/exp.ID
        folder = root/'chain'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['short_protocol'],read(exp.SPEC))
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'a3af026daefcf695b40ff0d3cc16f5c3f88e804dacd23a17fc624c3ed0abfa14')
        self.assertEqual(read(proof)['start'],sha(root/'registration.json'))
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        raw = read(root/'lock.json')
        self.assertEqual(sha(root/'lock.json'),'bb33adda943a31a2ef3cf4a1d459db8a11a6d0b318bb63ec90d4cc4031651473')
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
        self.assertEqual(plan['planner'],sha(Path(live.planner.budget.__file__)))
        self.assertEqual(plan['frontier'],sha(live.WORKER))
        self.assertEqual(plan['series'],sha(Path(audit.replay.series.__file__)))
        self.assertEqual(plan['passive'],sha(Path(live.prior.__file__)))
        self.assertEqual(plan['distal_replay'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['rim'],sha(Path(live.rim.__file__)))
        self.assertEqual(plan['controller'],sha(Path(live.current.__file__)))
        self.assertEqual(plan['supplement'],sha(Path(live.current.supplement.__file__)))
        self.assertEqual(plan['initial'],sha(root/'audit/lock.json'))
        self.assertEqual(plan['optical'],sha(root/'continuation/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(sha(folder/'lock.json'),'c525a3ccfa267995cc0d58c5f36436a035cf4a7e1b66c8070443b97506cfcf8b')
        self.assertEqual(sha(folder/'summary.json'),'9f4b3f0c49b123122b4c2087a2d44b98018c80f8326e77a268ba5399907b8cc8')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.bank.__file__))))
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['closures'],[4,4,3,3])
        self.assertEqual(report['exact'],[4,4,4,1])
        self.assertEqual(report['verified'],1)
        self.assertEqual(report['withdrawals'],1)
        self.assertEqual(report['released'],1)
        self.assertEqual(report['steps'],2117)
        self.assertEqual(report['visits'],18)
        self.assertEqual(report['accepted'],17)
        self.assertEqual(report['terminal_accepted'],1)
        self.assertEqual(report['off_axis'],0)
        self.assertEqual(report['final_plans'],3)
        self.assertEqual(report['joint_plans'],0)
        self.assertEqual(report['stops'],{"probe_0_0":"malformed paired review","probe_2_0":"unconfirmed open pose","probe_3_0":"no shared direction at joint estimate"})
        self.assertEqual([report[k]['timely_200_ms'] for k in ('processing','roundtrip','work','hold')],
                         [18,0,51,127])
        self.assertFalse(report['qualification'] or report['authority'])
        self.assertEqual(report['passed'],report['verified']==4)
        for field in ('travel','clearance','mode','approach','setback'):
            changed = deepcopy(rows)
            plan = next(row['final_plan'] for row in changed.values()
                        if row.get('final_plan',{}).get('budget',{}).get('mode')=='shorten')
            if field=='travel':
                plan['travel_mm'] = plan['budget']['limit_mm']
            elif field=='clearance':
                plan['clearance_mm'] = 0.
            elif field=='mode':
                plan['budget']['mode'] = 'split'
            else:
                plan['budget'][field+'_mm'] += .1
            with self.assertRaises(ValueError):
                audit.summarize(changed)

    def test_closed_pose_does_not_advance(self):
        start,end = np.array([0.,0.,.04]),np.array([0.,0.,.04195])
        a,b,trim = live.planner.budget.fit(start,end,1.8,'shorten')
        np.testing.assert_array_equal(a,start)
        np.testing.assert_allclose(b,[0.,0.,.0418])
        self.assertAlmostEqual(trim,.15)
        with self.assertRaises(ValueError):
            live.near({'fourth':dict(accepted=True,token=[3,29],verdict=dict(token=(3,30)))},3)
