"""Keep every integrated refusal and the raw, optical and geometry evidence bound."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_calibrated_resume_audit as audit
import run_phase4_support_resume_v3 as exp
from run_phase4_support_resume_v3 import read,sha,independent

PIN = '9e042c667a5be5c4a5fd27fb14e58f3b77e2af0e1ffb661645bfdbe0b5b69a37'


class CalibratedOutcome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = exp.HOME/exp.ID
        cls.q = cls.p/'recovery'
        cls.batch = read(cls.p/'registration.json')
        cls.rows = read(cls.q/'scores.json')

    def test_complete_integrity(self):
        self.assertEqual(self.batch,exp.inputs())
        self.assertEqual(sha(self.p/'lock.json'),'8bed89f5fffe8d1c2bd2313d80f08e32a7ba1c9fbd06300b8f42c530b9c7fc49')
        self.assertEqual(sha(self.p/'registration.json'),read(self.p/'lock.json')['registration.json'])
        for part in ('audit','continuation','chain','recovery'):
            folder = self.p/part
            self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
        self.assertEqual(sha(self.q/'lock.json'),'d01adca15cece0ff1b38bf9b724347fecb59130dbfa7f2367e8bf845af1a8ea5')
        self.assertEqual(sha(self.q/'summary.json'),PIN)
        self.assertEqual(read(self.q/'summary.json'),dict(audit.summarize(self.rows,self.batch),
            physical=sha(self.p/'lock.json'),lock=sha(self.q/'lock.json'),scores=sha(self.q/'scores.json'),
            scorer=sha(Path(independent.__file__)),timing=sha(Path(independent.timing.__file__))))

    def test_measured_recovery_does_not_imply_full_success(self):
        rows = list(self.rows.values())
        s = audit.summarize(self.rows,self.batch)
        self.assertEqual([r['support']['steps'] for r in rows],[458,483,458,500])
        self.assertEqual([r['closures'] for r in rows],[3,2,3,2])
        self.assertEqual([r['damage']['lost'] for r in rows],[14,10,14,10])
        self.assertEqual([r['recovery']['restarted'] for r in rows],[True,False,True,True])
        self.assertEqual((s['primary_readings'],s['calibrated_pairs'],s['wall_candidates']),(101,97,8))
        self.assertEqual((s['injected'],s['active_requests'],s['incorrect_requests']),(2,6,0))
        self.assertFalse(s['passed'] or s['qualification'] or s['new_requests'] or s['verified'])
        for i in (0,2):
            spot = rows[i]['hold']['third_post']
            self.assertEqual(spot['action'],'overstretch_veto')
            self.assertEqual(spot['physical']['action'],'in_band')
        for i in (1,3):
            a = rows[i]['recovery']
            self.assertEqual(a['movement']['physical_pairs'],63)
            self.assertEqual(a['requested_mm'],1.5)
            self.assertEqual(a['updates'],3)
        self.assertFalse(rows[1]['recovery']['shots'][-1]['physical']['span']['agrees'])
        self.assertEqual(rows[3]['hold']['third_confirm']['action'],'missing')
        self.assertTrue(audit.independent.successful_hold(rows[3]['recovery']))

    def test_missing_or_changed_live_receipt_is_not_verified(self):
        for op in ('missing','altered'):
            altered = deepcopy(self.rows)
            flow = altered[exp.SLOTS[3]]['flow']
            if op=='missing':
                del flow['third_confirm']
            else:
                flow['recovery_1']['corrected_pairs'] = 0
            with self.assertRaises(ValueError):
                audit.summarize(altered,self.batch)
