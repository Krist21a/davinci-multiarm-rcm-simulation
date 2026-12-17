"""A single fresh optical authorization per simulated stroke, no extra closure after the endpoint."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_chain_v3 as exp
import phase4_chain_direction_audit as audit
from run_phase4_visual_chain_v3 import HOME,ROOT,read,sha,SLOTS,live
from phase4_chain_consensus import chain


class DirectionStage(unittest.TestCase):
    def test_original_policy_restored(self):
        before = chain.near,chain.prepare
        with live.current.development(),live.development():
            self.assertEqual((chain.near,chain.prepare),(live.near,live.prepare))
            self.assertIs(chain.control.prepare,live.current.prepare)
        self.assertEqual((chain.near,chain.prepare),before)
        self.assertEqual(read(exp.SPEC)['seed_base'],read(exp.previous.SPEC)['seed_base']+4)
        self.assertEqual(live.script(),exp.previous.live.script())

    def test_live_results(self):
        root = HOME/exp.ID
        folder = root/'chain'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['direction_protocol'],read(exp.SPEC))
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'65bbfa908cd2b70b7786a910ee4fa48e365a03171547fb51217a3e8c9444f666')
        self.assertEqual(read(proof)['start'],sha(root/'registration.json'))
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        raw = read(root/'lock.json')
        self.assertEqual(sha(root/'lock.json'),'f87ec7703c8a55f985a7353fb1465bdab1699c34ff6eed8a382be6ade178b89a')
        self.assertEqual(raw['combined.lua'],batch['shutter'])
        for file in ('registration.json','outcomes.json'):
            self.assertEqual(sha(root/file),raw[file])
        for name in ('audit','continuation','chain'):
            self.assertEqual(sha(root/name/'start.json'),read(root/name/'lock.json')['start'])
        plan = read(folder/'start.json')
        self.assertEqual(plan['script'],sha(Path(audit.replay.prior.__file__)))
        self.assertEqual(plan['parent'],sha(Path(audit.previous.prior.replay.__file__)))
        self.assertEqual(plan['consensus'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['controller'],sha(Path(live.current.__file__)))
        self.assertEqual(plan['supplement'],sha(Path(live.current.supplement.__file__)))
        self.assertEqual(plan['initial'],sha(root/'audit/lock.json'))
        self.assertEqual(plan['optical'],sha(root/'continuation/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(sha(folder/'lock.json'),'8d42533b3f52780dfbd952831db41509c1fc0c3159773088ea497d3b5b8ed833')
        self.assertEqual(sha(folder/'summary.json'),'d31927afc34e6b12cb923161a4431c40b3cdd71caa923137e00801d9c242e3c7')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.parent.__file__))))
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['closures'],[3,0,2,2])
        self.assertEqual(report['exact'],[3,3,0,0])
        self.assertEqual([report[k] for k in ('steps','visits','accepted','verified_hold','verified')],
                         [1343,10,10,70,0])
        self.assertEqual([report[k]['timely_200_ms'] for k in ('processing','roundtrip','work','hold')],[10,0,45,69])
        self.assertEqual([report[k] for k in ('additional','accepted_extra','verified_extra')],[6,6,6])
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        self.assertEqual(report['off_axis'],1)
        self.assertEqual(report['third_openings'],1)
        self.assertEqual(report['fourth_openings'],0)
        stopped = rows[SLOTS[0]]
        self.assertTrue(stopped['damage']['off_centre'])
        self.assertFalse(stopped['damage']['events'][-1]['checkpoint'])
        self.assertFalse(stopped['damage']['events'][-1]['passed'])
        self.assertIn('156-180',stopped['error'])
        bad = deepcopy(rows)
        bad[SLOTS[0]]['directions']['third_stage']['drift_deg'] = 9.
        with self.assertRaises(ValueError):
            audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
