"""Reproduce the locked simulation findings and reject incomplete support receipts."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_relax_probe_v2 as exp
import phase4_relax_interpolated_audit as audit
from run_phase4_relax_probe_v2 import ROOT,HOME,SLOTS,read,sha,live

ROOT_DIR = HOME/exp.ID
STUDY = ROOT_DIR/'recovery'


class InterpolatedRehearsal(unittest.TestCase):
    def test_acquisition(self):
        batch = read(ROOT_DIR/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        self.assertEqual(batch['binding']['relax_protocol'],read(exp.SPEC))
        self.assertEqual(batch['shutter'],sha256(live.script()).hexdigest())
        self.assertEqual(live.script(),exp.previous.live.script())
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'d83d251d70ccb7f44178b4b4f1c0b31e5bd5a33c466f0d34e5229e3b02524b0f')
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertEqual(read(proof)['start'],sha(ROOT_DIR/'registration.json'))
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        self.assertEqual(sha(ROOT_DIR/'lock.json'),'65ccc5969afe4b969c4a116b1ecc6d93062583a39f39c1bc69562dc43174fbb7')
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
        self.assertEqual(sha(STUDY/'lock.json'),'dacba0d0aa8bffdf6b12a896863b8ad23c3d16d28ecbc4f1c776c62ae93e9668')

    def test_all_observations(self):
        rows = read(STUDY/'scores.json')
        self.assertEqual(list(rows),list(SLOTS))
        self.assertEqual(sha(STUDY/'summary.json'),'ec9fade10d534e9b48b40b565349ff5413ba413d0f87d716867d48e5729f49e5')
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

    def test_incomplete_motor_steps_do_not_count(self):
        batch = read(ROOT_DIR/'registration.json')
        for key,n in zip(SLOTS[1::2],(16,11),strict=True):
            rows = read(STUDY/'scores.json')
            trial = rows[key]
            rec = trial['recovery']
            self.assertEqual(trial['error'],'lost second deep contact')
            self.assertEqual(trial['support']['last_deep']['psm1'],[171])
            self.assertGreaterEqual(len(trial['support']['last_deep']['psm3']),2)
            self.assertFalse(rec['confirmed'] or rec['injected'] or rec['shots'])
            self.assertEqual(rec['movement']['physical_pairs'],n)
            self.assertEqual(rec['movement']['verified_pairs'],n//6)
            self.assertAlmostEqual(rec['movement']['net_mm'],-.05*n)
            for x in rec['movement']['actual_mm']:
                self.assertAlmostEqual(x,-.05*(n+1),places=3)
            rec['movement']['physical_pairs'] += 1
            with self.assertRaises(ValueError):
                audit.summarize(rows,batch)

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
