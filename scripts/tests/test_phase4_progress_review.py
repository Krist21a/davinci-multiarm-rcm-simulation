"""Camera visits after two real closures and cross-checks on each progress reading."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_progress_review as exp
import phase4_progress_audit as audit
from run_phase4_progress_review import HOME,ROOT,read,sha,SLOTS,live
from phase4_progress_session import progress,paired,World


class ProgressReview(unittest.TestCase):
    def test_camera_only_permission(self):
        cam = (4,0.,4.5,.088)
        w = SimpleNamespace(bitten=True,position=13,active=None,spent=True,advanced=True,markers=False,
            receiver=SimpleNamespace(sequence=20,count=4,failed=False),truth=SimpleNamespace(strict=True),
            permit=None,adjustment=None,next_permit=None,authorizer=None,authorization=None,armed_verb=None,
            index={'ecm':4},view='ecm',sim=SimpleNamespace(getSimulationTime=lambda:24.75))
        with patch.object(live.sync.monitor.Synchronous,'call',return_value=True) as dispatch:
            for name,args,stamp in (('setGrip',(3,0.),24.75),('setToolPose',(3,*range(6)),24.75),
                                    ('setRCMTarget',(3,*cam[1:]),24.75),('setRCMTarget',cam,24.70)):
                w.camera_ticket = (13,cam,stamp)
                with self.assertRaises(ValueError):
                    World.call(w,name,*args)
                self.assertEqual(w.position,13)
                self.assertIsNone(w.camera_ticket)
            dispatch.assert_not_called()
            w.camera_ticket = (13,cam,24.75)
            self.assertTrue(World.call(w,'setRCMTarget',*cam))
            self.assertEqual(w.position,14)
            with self.assertRaises(ValueError):
                World.call(w,'setRCMTarget',*cam)
            dispatch.assert_called_once_with(w,'setRCMTarget',*cam)

    def test_no_resurrection(self):
        for phase in ('review','stopped','withdraw'):
            veto = SimpleNamespace(phase=phase,last=None)
            with self.assertRaises(ValueError):
                progress.reserve(veto,None,None,None,None,None)
            self.assertEqual(veto.phase,'stopped')

    def test_camera_sequence(self):
        self.assertIn(b'local required = {3,3,12,12,20,20}',live.script())
        self.assertIn(b'local required = {3,3,12,12}',live.tracked.script())
        self.assertEqual(live.script().count(b'and seq<=20)'),1)
        self.assertEqual(read(exp.SPEC)['seed_base'],read(exp.previous.SPEC)['seed_base']+4)
        for seq,tick in ((5,12),(4,20),(7,20)):
            with self.assertRaises(ValueError):
                live.receipt(dict(work=tick,serial=seq),211,24.75,seq)

    def test_three_visits(self):
        root = HOME/exp.ID
        folder = root/'progress'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['progress_protocol'],read(exp.SPEC))
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'4b076b43509f4f224c80823bcc68a23ba133d63f503707598c5b5eb670de6a87')
        self.assertEqual(read(proof)['start'],sha(root/'registration.json'))
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        raw = read(root/'lock.json')
        self.assertEqual(sha(root/'lock.json'),'52e90407f1cb0039222fe244a398f11b4f93a6ca3509ef279c389e0bd0b82a4c')
        self.assertEqual(raw['combined.lua'],batch['shutter'])
        for file in ('registration.json','outcomes.json'):
            self.assertEqual(sha(root/file),raw[file])
        for name in ('audit','continuation','progress'):
            self.assertEqual(sha(root/name/'start.json'),read(root/name/'lock.json')['start'])
        plan = read(folder/'start.json')
        self.assertEqual(plan['script'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['parent'],sha(Path(audit.prior.replay.__file__)))
        self.assertEqual(plan['initial'],sha(root/'audit/lock.json'))
        self.assertEqual(plan['optical'],sha(root/'continuation/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(sha(folder/'lock.json'),'48d2aedb3faab08b15ea43c3abdf9e17a2e849633787f7a66337837c14c269b6')
        self.assertEqual(sha(folder/'summary.json'),'76206274ae2e8d3f5f9bc72ab653c648d0d2431d300b5358a0324367eaaa2f82')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            tracking=sha(Path(audit.prior.__file__)),base_scorer=sha(Path(audit.prior.original.__file__))))
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual([report[k] for k in ('slots','steps','verified_hold','observed_pairs','processing_200_ms',
            'second_bites','exact_second','third_reviews','accepted_third','two_bite_verified','functional_progress',
            'verified','third_bites','withdrawals')],[4,834,25,6,6,1,1,1,1,1,1,0,0,0])
        self.assertFalse(report['passed'] or report['authority'] or report['qualification'])
        self.assertEqual(report['stops'],{n:'late or missing observation' for n in SLOTS[1:]})
        item = rows[SLOTS[0]]
        self.assertEqual(item['second_cut']['lost'],10)
        self.assertEqual(item['second_cut']['off_centre'],[])
        observed = item['progress']['third']
        self.assertLess(observed['interval_mm'][1],5.)
        self.assertEqual(observed['prefix'],5)
        self.assertFalse(observed['elapsed']['strict'])
        self.assertEqual(len(observed['checks']),18)
        for field,value in [('prefix',7),('checks',[1]*17),('narrow_mm',6.1)]:
            bad = deepcopy(rows)
            bad[SLOTS[0]]['progress']['third'][field] = value
            with self.assertRaises(ValueError):
                audit.summarize(bad)


if __name__=='__main__':
    unittest.main()
