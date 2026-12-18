"""Keep every declared slot, camera command, failure and performance comparison reproducible."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_visual_resume_v6 as exp
import phase4_resume_audit as audit
from run_phase4_visual_resume_v6 import ROOT,HOME,read,sha


class OpticalRecoveryEvidence(unittest.TestCase):
    def test_registration_and_scores(self):
        root = HOME/exp.ID
        folder = root/'resume'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['resume_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241148)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'155f4c6abca296386da92f31265b58eb66f15000d55660c4a5cb270a4f9b4f47')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'5ee0eb008defdb779751a4b40923736990231a0b4c185f69c2f6795bacb0919e')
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
        self.assertEqual(sha(folder/'lock.json'),'b1de92dac95aab0bd5ff8ca618ea22bdf1b98600ea9279560f14b5b810b627d3')
        self.assertEqual(sha(folder/'summary.json'),'b475b758515ce45376f1d3273ff8466355a3c54bceaf91aa8bdd940382d73afc')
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
