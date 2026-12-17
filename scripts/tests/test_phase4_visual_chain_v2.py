"""A single fresh optical authorization per simulated stroke, no extra closure after the endpoint."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_chain_v2 as exp
import phase4_chain_consensus_audit as audit
from run_phase4_visual_chain_v2 import HOME,ROOT,read,sha,SLOTS,live
from phase4_chain_consensus import chain


class Consensus(unittest.TestCase):
    def test_original_policy_restored(self):
        before = chain.near,chain.control.prepare,chain.control.policy.closed_start
        with live.development():
            self.assertEqual((chain.near,chain.control.prepare,chain.control.policy.closed_start),
                             (live.near,live.prepare,live.closed))
        self.assertEqual(before,(chain.near,chain.control.prepare,chain.control.policy.closed_start))
        self.assertIs(live.supplement.ORIGINAL,live.session.tracked.bridge.read)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(read(exp.SPEC)['inherit'],exp.previous.ID)
        self.assertEqual(read(exp.SPEC)['seed_base'],read(exp.previous.SPEC)['seed_base']+4)
        self.assertEqual(live.script(),exp.previous.live.script())

    def test_live_results(self):
        root = HOME/exp.ID
        folder = root/'chain'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['consensus_protocol'],read(exp.SPEC))
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'0ef1a1cbebb3d7c04de6d05c3cf187be403df95b00f0ab11d1e7a1f3bfe127cf')
        self.assertEqual(read(proof)['start'],sha(root/'registration.json'))
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        raw = read(root/'lock.json')
        self.assertEqual(sha(root/'lock.json'),'9d5ed8ac7ad30233cc6a75f25f77a3beb5a0683ed7547237ccc247795adc8e79')
        self.assertEqual(raw['combined.lua'],batch['shutter'])
        for file in ('registration.json','outcomes.json'):
            self.assertEqual(sha(root/file),raw[file])
        for name in ('audit','continuation','chain'):
            self.assertEqual(sha(root/name/'start.json'),read(root/name/'lock.json')['start'])
        plan = read(folder/'start.json')
        self.assertEqual(plan['script'],sha(Path(audit.replay.prior.__file__)))
        self.assertEqual(plan['parent'],sha(Path(audit.previous.prior.replay.__file__)))
        self.assertEqual(plan['consensus'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['controller'],sha(Path(live.__file__)))
        self.assertEqual(plan['supplement'],sha(Path(live.supplement.__file__)))
        self.assertEqual(plan['initial'],sha(root/'audit/lock.json'))
        self.assertEqual(plan['optical'],sha(root/'continuation/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(sha(folder/'lock.json'),'654b2caf9682e819ca1ab3a406c230d39b40562b156ce67bd18ce872e60aadb8')
        self.assertEqual(sha(folder/'summary.json'),'2d9b7b6171083990130ace1031c80e17c2950ec2bdf8f3375d4bfb84542b6014')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.previous.__file__))))
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['closures'],[2,2,2,2])
        self.assertEqual(report['exact'],[4,4,0,0])
        self.assertEqual([report[k] for k in ('steps','visits','accepted','verified_hold','verified')],
                         [1491,12,12,81,0])
        self.assertEqual([report[k]['timely_200_ms'] for k in ('processing','roundtrip','work','hold')],[12,0,48,80])
        self.assertEqual([report[k] for k in ('additional','accepted_extra','verified_extra')],[7,7,7])
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        for row in rows.values():
            self.assertEqual(row['damage']['prefix'],5)
            self.assertEqual(row['damage']['lost'],10)
            self.assertTrue(row['visits']['third']['matched'])
            self.assertTrue(all(o['verified'] for o in row['hold'].values()))
        bad = deepcopy(rows)
        bad[SLOTS[0]]['hold']['third_near']['extra']['verified'] = False
        with self.assertRaises(ValueError):
            audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
