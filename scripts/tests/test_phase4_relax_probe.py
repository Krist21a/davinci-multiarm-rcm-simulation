"""Reproduce the locked simulation findings and reject incomplete support receipts."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_relax_probe as exp
import phase4_relax_audit as audit
from run_phase4_relax_probe import ROOT,HOME,SLOTS,read,sha,live

ROOT_DIR = HOME/exp.ID
STUDY = ROOT_DIR/'recovery'


class ClosedRehearsal(unittest.TestCase):
    def test_acquisition(self):
        batch = read(ROOT_DIR/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['relax_protocol'],read(exp.SPEC))
        self.assertEqual(batch['shutter'],sha256(live.script()).hexdigest())
        self.assertEqual(live.script(),exp.previous.live.script())
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'6d66f1c8d99d6963539a8cdadc60d77be00bf4f332cd51ae10fb27156df4b837')
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertEqual(read(proof)['start'],sha(ROOT_DIR/'registration.json'))
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        self.assertEqual(sha(ROOT_DIR/'lock.json'),'4fc9bf049013a9e8237294a7f701841dc67e25f01374723fe237b91f4f064a64')
        raw = read(ROOT_DIR/'lock.json')
        self.assertEqual(raw['combined.lua'],batch['shutter'])
        for name in ('registration.json','outcomes.json'):
            self.assertEqual(sha(ROOT_DIR/name),raw[name])
        for name in ('audit','continuation','chain','recovery'):
            self.assertEqual(sha(ROOT_DIR/name/'start.json'),read(ROOT_DIR/name/'lock.json')['start'])
        plan = read(STUDY/'start.json')
        self.assertEqual(plan['physical'],sha(ROOT_DIR/'lock.json'))
        self.assertEqual(plan['chain'],sha(ROOT_DIR/'chain/lock.json'))
        self.assertEqual(plan['reader'],sha(Path(audit.replay.__file__)))
        self.assertEqual(plan['support'],sha(Path(live.optical.__file__)))
        self.assertEqual(plan['spec'],sha(exp.SPEC))
        self.assertEqual(sha(STUDY/'lock.json'),'edb397d7f60a76dc6ad0dcaeb64bcefe215725f22201fa03f046b46671d07098')

    def test_all_observations(self):
        rows = read(STUDY/'scores.json')
        self.assertEqual(list(rows),list(SLOTS))
        self.assertEqual(sha(STUDY/'summary.json'),'a28ffbcbfe7ef8fdf97218f865c791463e0e45aed770a97382540d2807890134')
        result = audit.summarize(rows,read(ROOT_DIR/'registration.json'))
        self.assertEqual(read(STUDY/'summary.json'),dict(result,lock=sha(STUDY/'lock.json'),
            scores=sha(STUDY/'scores.json'),physical=sha(ROOT_DIR/'lock.json'),
            scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertEqual([result[k] for k in ('attempts','exact_five','safe','injected','active_requests',
                                            'confirmed_active','confirmed_controls','observations')],
                         [4,4,2,0,0,0,2,4])
        self.assertFalse(result['qualification'] or result['complete_cuts'])
        self.assertEqual(result['passed'],False)
        for row in rows.values():
            self.assertEqual(row['verified'],audit.verified(row))
            if row['verified']:
                self.assertEqual([event['target'] for event in row['damage']['events']],[3,5])
                self.assertTrue(row['recovery']['confirmed'])
                self.assertTrue(row['support']['safe'])
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(ROOT_DIR/'outcomes.json').values()))

    def test_invalid_summary(self):
        batch = read(ROOT_DIR/'registration.json')
        for field in ('completion','slot','missing','physical','grasp','freshness'):
            rows = read(STUDY/'scores.json')
            key = next(k for k,x in rows.items() if x['verified'])
            rec = rows[key]['recovery']
            if field=='slot':
                rec['slot']='ep7'
            elif field=='completion':
                rows[key]['verified'] = False
            elif field=='missing':
                del rows[key]
            elif field=='physical':
                rec['shots'][-1]['physical']['outer_stable'] = False
            elif field=='grasp':
                rows[key]['support']['psm3']['retained'] = 2
            else:
                rec['shots'][-2]['consumed'] = False
            with self.assertRaises(ValueError):
                audit.summarize(rows,batch)


if __name__=='__main__':
    unittest.main()
