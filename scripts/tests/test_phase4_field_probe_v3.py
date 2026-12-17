"""Full-field observation is separate from the review, recovery and withdrawal decisions."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_field_probe_v3 as exp
import phase4_field_return_audit as audit
from run_phase4_field_probe_v3 import ROOT,HOME,live,sha,read


class NativeFieldProbe(unittest.TestCase):
    def test_registration(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        spec = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],spec)
        self.assertEqual(spec['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(live.script(),exp.previous.live.script())
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        self.assertEqual(batch['closed_stage']['seed_base'],4241116)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'2636b1d27c773f8d15e6a1077c7a4188c611bdd2f6f997293aff1d7496a838ed')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['script'],batch['shutter'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'ca1b4f1690f265092673cb6f34ec6fa7fe30b04ce6285dcdee0efcd1c8baefc2')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        self.assertEqual(raw['combined.lua'],batch['shutter'])
        for name in ('audit','continuation','chain','field'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(root/'field/start.json')
        self.assertEqual(plan['reader'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['camera'],sha(Path(live.camera.__file__)))
        self.assertEqual(plan['parent'],sha(Path(audit.replay.previous.__file__)))
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)

    def test_evidence(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        folder = root/'field'
        self.assertEqual(sha(folder/'lock.json'),'81255883b038e8e8b6f9323d78ea66ea833fcfce862a55f0017024e0d9b09c17')
        self.assertEqual(sha(folder/'summary.json'),'a72be21d780e7ad19ee75703ded22b2ab0e15e6a8d100f6f715f1c71c8558acf')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows,batch)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.chain.__file__))))
        self.assertEqual(report['closures'],[2,2,2,2])
        self.assertEqual(report['verified'],4)
        self.assertEqual(report['observations'],12)
        self.assertEqual(report['timely_200_ms'],12)
        self.assertEqual(report['confirmed'],["occlusion_fixed","occlusion_moving","view_bias","nominal"])
        self.assertEqual(report['off_axis'],0)
        self.assertEqual(report['refused'],{})
        self.assertFalse(report['complete_cuts'] or report['active_recovery'] or report['authority']
                         or report['qualification'])
        self.assertEqual(report['passed'],report['verified']==4)
        self.assertEqual([r['outcome'] for r in rows.values()],list(read(root/'outcomes.json').values()))
        for field in ('verified','scenario','closures'):
            copy = deepcopy(rows)
            row = next(iter(copy.values()))
            if field=='scenario':
                row['field']['scenario'] = 'view_bias'
            elif field=='verified':
                row['verified'] = not row['verified']
            else:
                row['closures'] = 3
            with self.assertRaises(ValueError):
                audit.summarize(copy,batch)
