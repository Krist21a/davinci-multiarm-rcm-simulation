"""Keep every declared slot, camera command, failure and performance comparison reproducible."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn')]
import run_phase4_visual_resume_v4 as exp
import phase4_resume_audit as audit
from run_phase4_visual_resume_v4 import ROOT,HOME,read,sha


class OpticalRecoveryEvidence(unittest.TestCase):
    def test_current_image_authority(self):
        import phase4_resume_position_check as position
        output = HOME/exp.ID/'position.json'
        report = read(output)
        self.assertEqual(sha(output),'d981eab1dd74d0784eabb2f1be92dd8ee505effd8db82cab66a8449a70537ac0')
        self.assertEqual(report['scored'],sha(position.SUMMARY))
        self.assertEqual(report['source'],sha(Path(position.__file__)))
        self.assertEqual(report,dict(position.summarize(report['rows']),source=report['source'],
                         scored=report['scored'],rows=report['rows']))
        self.assertFalse(report['authority'] or report['qualification'])
        summary = read(position.SUMMARY)
        self.assertEqual(sum(v['verified'] for v in report['rows'].values()),summary['verified'])
        altered = deepcopy(report['rows'])
        slot = next(v for v in altered.values() if v['opened'])
        slot['accepted'] = False
        with self.assertRaises(ValueError):
            position.summarize(altered)
        slot['accepted'] = True
        slot['readings'][0]['digest'] = slot['readings'][1]['digest']
        with self.assertRaises(ValueError):
            position.summarize(altered)

    def test_registration_and_scores(self):
        root = HOME/exp.ID
        folder = root/'resume'
        batch = read(root/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['resume_protocol'],read(exp.SPEC))
        self.assertEqual(batch['closed_stage']['seed_base'],4241140)
        for name,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        check = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(check),'dc5a803d6d7c2d086cadc1becf974b38001bb49aafbcd5a8eba7d8ae5edc35dd')
        self.assertTrue(read(check)['exited'])
        self.assertEqual(read(check)['start'],sha(root/'registration.json'))
        self.assertEqual(sha(root/'lock.json'),'a0808fccf31efd7a2b9f27f8f7e1f7c5ec13bb1e8f47a46ff6866d333debf471')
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
        self.assertEqual(sha(folder/'lock.json'),'25ab7189ee31dd70a133aed329c4d8c29e404551c0e2716f08a5bdb76f5fb847')
        self.assertEqual(sha(folder/'summary.json'),'3247893cfa81a5305928b91e2387da205aa3e54cbe89ff8adff454b0b1782c57')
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
