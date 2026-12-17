"""Reproduce the locked simulation findings and reject incomplete support receipts."""
from hashlib import sha256
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_relax_probe_v4 as exp
import phase4_relax_interpolated_audit as audit
from run_phase4_relax_probe_v4 import ROOT,HOME,SLOTS,read,sha,live

ROOT_DIR = HOME/exp.ID
STUDY = ROOT_DIR/'recovery'


class ContourRehearsal(unittest.TestCase):
    def test_acquisition(self):
        batch = read(ROOT_DIR/'registration.json')
        self.assertEqual(sha(exp.SPEC),exp.PIN)
        folder = HOME/exp.support.ID
        self.assertEqual(sha(folder/'summary.json'),read(exp.SPEC)['preload'])
        hold = read(folder/'summary.json')
        self.assertTrue(hold['passed'])
        self.assertEqual(batch['joint']['preload_sha256'],hold['preload'])
        self.assertEqual(batch['cases'],read(folder/'registration.json')['cases'])
        self.assertNotEqual(batch['joint']['preload_sha256'],
                            read(HOME/exp.previous.ID/'registration.json')['joint']['preload_sha256'])
        self.assertEqual(batch['binding']['relax_protocol'],read(exp.SPEC))
        self.assertEqual(batch['shutter'],sha256(live.script()).hexdigest())
        self.assertEqual(live.script(),exp.previous.live.script())
        proof = HOME/(exp.ID+'_install')/'check.json'
        self.assertEqual(sha(proof),'5a375f372591568549490d78c6b1c12570fe47416818ec0a70f7c4b0259b24a9')
        self.assertEqual(read(proof)['script'],batch['shutter'])
        self.assertEqual(read(proof)['start'],sha(ROOT_DIR/'registration.json'))
        self.assertTrue(read(proof)['exited'])
        for file,pin in batch['acquisition_sources'].items():
            self.assertEqual(sha(ROOT/file),pin,file)
        self.assertEqual(sha(ROOT_DIR/'lock.json'),'02f316c07b1e3fc9f350e1b493e288443338bd8de6a9c48a973d59d959aa8c87')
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
        self.assertEqual(sha(STUDY/'lock.json'),'a120e11b681dcca42cb878ae4a611375d406dae481ac736f32574398fdb00d86')

    def test_all_observations(self):
        rows = read(STUDY/'scores.json')
        self.assertEqual(list(rows),list(SLOTS))
        self.assertEqual(sha(STUDY/'summary.json'),'b059f652d1b75e6561bda412c6df64c89ebbc2a7fb977c0a1a305386dfc87fb1')
        result = audit.summarize(rows,read(ROOT_DIR/'registration.json'))
        self.assertEqual(read(STUDY/'summary.json'),dict(result,lock=sha(STUDY/'lock.json'),
            scores=sha(STUDY/'scores.json'),physical=sha(ROOT_DIR/'lock.json'),
            scorer=sha(Path(audit.__file__)),parent=sha(Path(audit.chain.__file__))))
        self.assertEqual([result[k] for k in ('attempts','exact_five','safe','injected','active_requests',
                                            'confirmed_active','confirmed_controls','observations')],
                         [4,1,3,0,0,0,0,0])
        self.assertFalse(result['qualification'] or result['complete_cuts'])
        self.assertEqual(result['passed'],False)
        for row in rows.values():
            self.assertEqual(row['verified'],audit.verified(row))
            if row['verified']:
                self.assertEqual([event['target'] for event in row['damage']['events']],[3,5])
                self.assertTrue(row['recovery']['confirmed'])
                self.assertTrue(row['support']['safe'])
        self.assertEqual([v['outcome'] for v in rows.values()],list(read(ROOT_DIR/'outcomes.json').values()))

    def test_no_recovery_and_no_replacement_of_baseline(self):
        rows = read(STUDY/'scores.json')
        self.assertEqual([row['closures'] for row in rows.values()],[0,2,0,0])
        self.assertEqual([row['error'] for row in rows.values()],['unavailable closed view',
            'support alarm','paired reference refused','paired reference refused'])
        self.assertFalse(any(r['verified'] for r in rows.values()))
        self.assertEqual(read(STUDY/'summary.json')['verified_motor_pairs'],[24])
        active = rows[SLOTS[1]]
        self.assertEqual(active['damage']['lost'],10)
        self.assertTrue(active['damage']['exact'])
        self.assertEqual(active['support']['last_health']['psm3']['state'],'slip')
        self.assertEqual(active['support']['last_health']['psm1']['state'],'stable')
        for arm in ('psm1','psm3'):
            self.assertEqual(len(active['support']['last_deep'][arm]),3)
        rec = active['recovery']
        self.assertEqual(rec['movement']['verified_pairs'],4)
        self.assertAlmostEqual(rec['movement']['net_mm'],-1.2)
        for x in rec['movement']['actual_mm']:
            self.assertAlmostEqual(x,-1.25,places=3)
        self.assertFalse(rec['injected'] or rec['confirmed'] or rec['shots'])

    def test_invalid_summary(self):
        batch = read(ROOT_DIR/'registration.json')
        for field in ('completion','slot','missing','readback','injection'):
            rows = read(STUDY/'scores.json')
            key = SLOTS[1]
            rec = rows[key]['recovery']
            if field=='slot':
                rec['slot']='ep7'
            elif field=='completion':
                rows[key]['verified'] = True
            elif field=='missing':
                del rows[key]
            elif field=='readback':
                rec['movement']['physical_pairs'] += 1
            else:
                rec['injected'] = True
            with self.assertRaises(ValueError):
                audit.summarize(rows,batch)


if __name__=='__main__':
    unittest.main()
