"""Keep every declared slot, camera command, failure and performance comparison reproducible."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_visual_resume_v5 as exp
import phase4_resume_audit as audit
from run_phase4_visual_resume_v5 import ROOT,HOME,read,sha


class OpticalRecoveryEvidence(unittest.TestCase):
    def test_registration_and_scores(self):
        root = HOME/exp.ID
        folder = root/'resume'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['resume_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241144)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'12bad51e8950d58e3d2ff6ab2f7654a722d9e16322250a54983c4ce8cd8b3cfe')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'1c9cb79e0d757b7630f812b394ac3c133cadb01e22d4d3bbaab8d68f382d4937')
        raw = read(root/'lock.json')
        for key in ('registration.json','outcomes.json'):
            self.assertEqual(raw[key],sha(root/key))
        for name in ('audit','continuation','chain','resume'):
            self.assertEqual(read(root/name/'lock.json')['start'],sha(root/name/'start.json'))
        plan = read(folder/'start.json')
        self.assertEqual(plan['chain'],sha(root/'chain/lock.json'))
        self.assertEqual(plan['physical'],sha(root/'lock.json'))
        self.assertEqual(plan['spec'],exp.PIN)
        self.assertEqual(plan['replay'],sha(Path(audit.replay.__file__)))
        self.assertEqual(sha(folder/'lock.json'),'fcdf0c9380ff8d579ff1b6abdea78a41dfeda7ddc12d4f8c1c2b9bef62dc1726')
        self.assertEqual(sha(folder/'summary.json'),'90934119b5a093660df3db25870673dc2d2a92abb65503024e3d5842bd83b22e')
        rows = read(folder/'scores.json')
        report = audit.summarize(rows,batch)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.parent.__file__)),evidence=sha(Path(audit.evidence.__file__)),
            timing=sha(Path(audit.timing.__file__))))
        self.assertFalse(report['authority'] or report['qualification'])
        self.assertEqual(report['passed'],report['verified']==4)
        self.assertEqual([r['outcome'] for r in rows.values()],list(read(root/'outcomes.json').values()))
        self.assertEqual(report['active_recovery'],sum(r['verified'] and
            r['recovery']['scenario']=='view_bias' for r in rows.values()))
        for row in rows.values():
            rec = row['recovery']
            if row['verified']:
                self.assertTrue(rec['confirmed'] and row['withdrawn'] and row['released'])
                self.assertEqual(row['support']['steps'],582)
                self.assertEqual(row['damage']['lost'],18)
                self.assertEqual([e['target'] for e in row['damage']['events']],[3,5,7,9])
            if rec['wide_verified'] and rec['moves']:
                bad = deepcopy(rec)
                bad['moves'][-1]['after'][0] += 1.
                with self.assertRaises(ValueError):
                    audit.evidence.confirm(bad)
            if rec['confirmed']:
                bad = deepcopy(rec)
                bad['work'][1]['digest'] = bad['work'][0]['digest']
                with self.assertRaises(ValueError):
                    audit.evidence.confirm(bad)
        bad = deepcopy(rows)
        first = next(v for r in bad.values() for v in r['visits'].values())
        first['performance']['individual_200_ms'] = not first['performance']['individual_200_ms']
        with self.assertRaises(ValueError):
            audit.summarize(bad,batch)
