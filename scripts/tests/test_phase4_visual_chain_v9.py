"""A single fresh optical authorization per simulated stroke, no extra closure after the endpoint."""
import numpy as np
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_chain_v9 as exp
import phase4_chain_restage_audit as audit
from run_phase4_visual_chain_v9 import HOME,ROOT,read,sha,SLOTS,live
from phase4_chain_consensus import chain


class RestageStage(unittest.TestCase):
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
        self.assertEqual(batch['binding']['restage_protocol'],read(exp.SPEC))
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'8d7c2b3e9f2c0f50787f85986a57277a9ef7a0655b12b883d16babb5da66c6d6')
        self.assertEqual(read(proof)['start'],sha(root/'registration.json'))
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        raw = read(root/'lock.json')
        self.assertEqual(sha(root/'lock.json'),'9b51d67dd0316e796ccaf975a08a21f83e61379e6792364692133b31fb96c703')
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
        self.assertEqual(sha(folder/'lock.json'),'51e6abb038f6dabba1066516c65063739bc7ac0a618b58af651feff3488cca86')
        self.assertEqual(sha(folder/'summary.json'),'446792272789ffcb1eba664cdfcc55c091d55a8360616e40e4b27d6c2c192a39')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.bank.__file__))))
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['closures'],[4,4,3,4])
        self.assertEqual(report['exact'],[4,4,4,3])
        self.assertEqual([report[k] for k in ('steps','visits','accepted','verified_hold','verified')],
                         [2217,19,19,132,3])
        self.assertEqual([report[k]['timely_200_ms'] for k in ('processing','roundtrip','work','hold')],
                         [19,0,58,130])
        self.assertEqual([report[k] for k in ('additional','accepted_extra','verified_extra')],
                         [36,36,36])
        self.assertEqual([report[k] for k in ('bank_attempts','bank_confirmed','bank_covered','final_plans')],
                         [4,4,2,4])
        self.assertEqual(report['joint_plans'],0)
        self.assertEqual(report['stops'],{'probe_2_0':'unverified clearance or direction'})
        for field in ('travel','clearance','mode'):
            changed = deepcopy(rows)
            plan = changed['probe_3_0']['final_plan']
            if field=='travel':
                plan['travel_mm'] = plan['budget']['limit_mm']
            elif field=='clearance':
                plan['clearance_mm'] = 0.
            else:
                plan['budget']['mode'] = 'restage'
            with self.assertRaises(ValueError):
                audit.summarize(changed)
        self.assertFalse(report['authority'] or report['qualification'])
        self.assertEqual(report['off_axis'],0)
        self.assertEqual([report[k] for k in ('third_openings','fourth_openings','withdrawals','released')],
                         [4,3,3,3])
        self.assertEqual(report['passed'],False)
        bad = deepcopy(rows)
        first = next(v['visits']['fourth'] for v in bad.values() if v['visits'].get('fourth',{}).get('accepted'))
        first['frontier']['original']['status'] = 'UNKNOWN'
        with self.assertRaises(ValueError):
            audit.summarize(bad)
        self.assertEqual([report[x] for x in ('terminal_views','terminal_accepted','passive_observed',
                                            'passive_verified','original_action_agreement')],
                         [3,3,6,6,2])
        for field in ('badge','support','interval'):
            bad = deepcopy(rows)
            case = next(x for x in bad.values() if x['verified'])
            if field=='badge':
                case['visits']['fifth']['distal']['setting'] = []
            elif field=='support':
                case['hold']['fourth_park']['passive']['requested_m'] = .0001
            else:
                case['visits']['fifth']['narrow_interval'] = [7.,7.4]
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
