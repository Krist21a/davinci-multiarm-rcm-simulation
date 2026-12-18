"""Keep every declared slot, camera command, failure and performance comparison reproducible."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_visual_resume_v16 as exp
import phase4_resume_audit as audit
import phase4_bank_control as alloc
from run_phase4_visual_resume_v16 import ROOT,HOME,read,sha


class OpticalRecoveryEvidence(unittest.TestCase):
    def test_registration_and_scores(self):
        root = HOME/exp.ID
        folder = root/'resume'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['resume_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241188)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'e2893e9cb7439264aa218544ed3c90ebc2920358cf74e870d7e0acda5f4a4e80')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'293d23bdd418691822045e41b5ee1e09b38b07bb785d09696b6412b30cfe3fa0')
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
        self.assertEqual(sha(folder/'lock.json'),'27148e0b540f74c1cd2fae90033261c94b159853f625e464464f0d27b1365658')
        self.assertEqual(sha(folder/'summary.json'),'51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818')
        rows = read(folder/'scores.json')
        report = alloc.summarize(rows,batch)
        self.assertEqual(read(folder/'summary.json'),dict(report,lock=sha(folder/'lock.json'),
            scores=sha(folder/'scores.json'),physical=sha(root/'lock.json'),scorer=sha(Path(audit.__file__)),
            parent=sha(Path(audit.parent.__file__)),evidence=sha(Path(audit.evidence.__file__)),
            timing=sha(Path(audit.timing.__file__))))
        self.assertFalse(report['authority'] or report['qualification'])
        self.assertTrue(report['passed'])
        self.assertEqual(report['exact'],[4,4,4,4])
        self.assertEqual((report['verified'],report['active_references'],report['fitted']),(4,4,4))
        self.assertEqual((report['terminal_exposures'],report['terminal_projections'],
                          report['terminal_overlap'],report['terminal_gained'],report['terminal_lost']),
                         (4,4,4,0,0))
        self.assertEqual((report['steps'],report['off_axis'],report['verified_hold']),(2328,0,136))
        self.assertEqual((report['processing_200_ms'],report['roundtrip_200_ms']),(20,0))
        self.assertEqual(report['reference_process'],sha(alloc.WORKER))
        for key,value in [('delta_px',2.),('accepted',False)]:
            altered = deepcopy(rows)
            altered['probe_1_0']['visits']['fifth']['distal'][key] = value
            with self.assertRaises(ValueError):
                alloc.summarize(altered,batch)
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
            alloc.summarize(bad,batch)
