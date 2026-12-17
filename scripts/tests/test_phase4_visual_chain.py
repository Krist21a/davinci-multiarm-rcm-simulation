"""A single fresh optical authorization per simulated stroke, no extra closure after the endpoint."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_visual_chain as exp
import phase4_chain_audit as audit
from run_phase4_visual_chain import HOME,ROOT,read,sha,SLOTS,live
from phase4_chain_session import chain,paired,World


class VisualChain(unittest.TestCase):
    def test_ticket_bound_to_pose_shutter_and_one_use(self):
        args = (2,*range(6))
        w = SimpleNamespace(bitten=True,position=15,active=None,spent=True,advanced=True,markers=False,
            receiver=SimpleNamespace(sequence=20,count=6,failed=False),truth=SimpleNamespace(strict=True),
            permit=None,adjustment=None,next_permit=None,authorizer=None,authorization=None,armed_verb=None,
            camera_ticket=None,ticket=None,index={'psm2':2},cutter='psm2',sim=SimpleNamespace(getSimulationTime=lambda:24.75))
        with patch.object(live.sync.monitor.Synchronous,'call',return_value=True) as dispatch:
            for method,values in (('setToolPose',(2,*range(1,7))),('setGrip',(2,.5)),('setRCMTarget',(4,0,0,0))):
                World.issue(w,15,'setToolPose',args)
                with self.assertRaises(ValueError):
                    World.call(w,method,*values)
                self.assertEqual(w.position,15)
                self.assertIsNone(w.ticket)
            for serial,count in ((19,6),(20,5),(28,8)):
                World.issue(w,15,'setToolPose',args)
                w.receiver.sequence,w.receiver.count = serial,count
                with self.assertRaises(ValueError):
                    World.call(w,'setToolPose',*args)
            dispatch.assert_not_called()
            w.receiver.sequence,w.receiver.count = 20,6
            World.issue(w,15,'setToolPose',args)
            self.assertTrue(World.call(w,'setToolPose',*args))
            with self.assertRaises(ValueError):
                World.call(w,'setToolPose',*args)
            dispatch.assert_called_once_with(w,'setToolPose',*args)

    def test_four_cuts_maximum(self):
        self.assertIn(b'{3,3,12,12,20,20,28,28,36,36}',live.script())
        self.assertEqual(live.script().count(b'and seq<=36)'),1)
        self.assertEqual(len(set(chain.tags(2)+chain.tags(3))),16)
        self.assertEqual(chain.adjacent(2,0),'staged_confirm')
        self.assertEqual(chain.adjacent(3,0),chain.tags(2)[3])
        for n in (1,4,5):
            with self.assertRaises(ValueError):
                chain.tags(n)
        for seq,tick in ((7,20),(8,36),(10,28),(11,44)):
            with self.assertRaises(ValueError):
                live.receipt(dict(work=tick,serial=seq),211,24.75,seq)
        with self.assertRaises(ValueError):
            chain.withdrawal(None,dict(fifth=dict(accepted=False)))

    def test_live_results(self):
        root = HOME/exp.ID
        folder = root/'chain'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['chain_protocol'],read(exp.SPEC))
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'4e1084695258c869682048d524d6af81b96030ee2f4046cfa3f682adbbb4728a')
        self.assertEqual(read(proof)['start'],sha(root/'registration.json'))
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        raw = read(root/'lock.json')
        self.assertEqual(sha(root/'lock.json'),'2ad29cb5d696b7f68d77faa016ecea56a2a47a7c0193ee75a77edb1d518010af')
        self.assertEqual(raw['combined.lua'],batch['shutter'])
        for file in ('registration.json','outcomes.json'):
            self.assertEqual(sha(root/file),raw[file])
        for name in ('audit','continuation','chain'):
            self.assertEqual(sha(root/name/'start.json'),read(root/name/'lock.json')['start'])
        plan = read(folder/'start.json')
        self.assertEqual(plan['script'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['parent'],sha(Path(audit.prior.replay.__file__)))
        self.assertEqual(plan['initial'],sha(root/'audit/lock.json'))
        self.assertEqual(plan['optical'],sha(root/'continuation/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(sha(folder/'lock.json'),'d722ae0296a4b98f15224187aa749450c5350aefb4de12d9c81d6a3b4297a234')
        self.assertEqual(sha(folder/'summary.json'),'2370fb1a9e26308f44d627d79d6f1566d1823eb008177615985071d0e83fc96b')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.mechanical.__file__))))
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['closures'],[2,1,2,2])
        self.assertEqual(report['exact'],[4,2,0,0])
        self.assertEqual([report[k] for k in ('steps','visits','accepted','verified_hold','verified')],
                         [1354,11,10,66,0])
        self.assertEqual([report[k]['timely_200_ms'] for k in ('processing','roundtrip','work')],[11,0,48])
        self.assertEqual(sum(x['timely_200_ms'] for r in rows.values() for x in r['entry'].values()),31)
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        self.assertEqual([r['damage']['prefix'] for r in rows.values()],[5,3,4,5])
        self.assertEqual(rows[SLOTS[2]]['damage']['partial'],5)
        self.assertFalse(rows[SLOTS[2]]['visits']['third']['accepted'])
        for name in (SLOTS[0],SLOTS[3]):
            self.assertTrue(rows[name]['visits']['third']['matched'])
            self.assertFalse(rows[name]['hold']['third_near']['functional'])
            self.assertEqual(rows[name]['hold']['third_near']['action'],'missing')
        for key,value in [('verified',True),('closures',4)]:
            bad = deepcopy(rows)
            bad[SLOTS[0]][key] = value
            with self.assertRaises(ValueError):
                audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
