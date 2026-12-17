"""Full-field observation is separate from the review, recovery and withdrawal decisions."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_field_probe_v2 as exp
import phase4_full_field_audit as audit
from run_phase4_field_probe_v2 import ROOT,HOME,live,sha,read


class FullFieldProbe(unittest.TestCase):
    def test_registration(self):
        root = HOME/exp.ID
        batch = read(root/'registration.json')
        spec = read(exp.SPEC)
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['field_protocol'],spec)
        self.assertEqual(spec['previous'],sha(HOME/exp.previous.ID/'field/summary.json'))
        self.assertEqual(live.script(),exp.previous.live.script())
        self.assertEqual(sha256(live.script()).hexdigest(),batch['shutter'])
        self.assertEqual(batch['closed_stage']['seed_base'],4241112)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'c472178e96acf94baa8dcd0fcca84f3a45655bfc5d22ecbf91c18edf7c0db82a')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['script'],batch['shutter'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'fae1970599350ef0ffb6db2dc10285e98fa0f8c0569112ea8ace2ed6db868078')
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
        self.assertEqual(sha(folder/'lock.json'),'c879293f1bccb067b2f3e2e6ef0662612d20f0a68b5d589e5b063af46bb85a40')
        self.assertEqual(sha(folder/'summary.json'),'0e765b363f8f71ae7753ee541587a75b5e3533b859c1e9d1a4f28ae46e0e345e')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows,batch)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.chain.__file__))))
        self.assertEqual(report['closures'],[2,2,2,2])
        self.assertEqual(report['verified'],0)
        self.assertEqual(report['observations'],0)
        self.assertEqual(report['timely_200_ms'],0)
        self.assertEqual(report['confirmed'],[])
        self.assertEqual(report['off_axis'],0)
        self.assertEqual(report['refused'],{"probe_0_0":"wrong full field or noise model","probe_1_0":"wrong full field or noise model","probe_2_0":"wrong full field or noise model","probe_3_0":"modified narrow verdict"})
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
