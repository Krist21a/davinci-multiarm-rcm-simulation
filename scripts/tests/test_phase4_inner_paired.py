"""Keep every integrated refusal and the raw, optical and geometry evidence bound."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_inner_paired_audit as audit
import run_phase4_inner_paired_v1 as exp
from run_phase4_inner_paired_v1 import read,sha,independent

PIN = '47dcd334387dad51ebfd1ca5cb0de9a416ffe26385101e865e95ad0048725443'


class PairedOutcome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = exp.HOME/exp.ID
        cls.q = cls.p/'recovery'
        cls.batch = read(cls.p/'registration.json')
        cls.rows = read(cls.q/'scores.json')

    def test_complete_integrity(self):
        self.assertEqual(self.batch,exp.inputs())
        self.assertEqual(sha(self.p/'lock.json'),'14f3e8d83a3146462134ca65ff486591cd3c69a2bccc5d1489d05f7121712602')
        self.assertEqual(sha(self.p/'registration.json'),read(self.p/'lock.json')['registration.json'])
        for part in ('audit','continuation','chain','recovery'):
            folder = self.p/part
            self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
        self.assertEqual(sha(self.q/'lock.json'),'10b2c24e44e5a6b41d967fe91f20716c16d2d0bb6c5f1c84962962e6809debb2')
        self.assertEqual(sha(self.q/'summary.json'),PIN)
        self.assertEqual(read(self.q/'summary.json'),dict(audit.summarize(self.rows,self.batch),
            physical=sha(self.p/'lock.json'),lock=sha(self.q/'lock.json'),scores=sha(self.q/'scores.json'),
            scorer=sha(Path(independent.__file__)),timing=sha(Path(independent.timing.__file__))))

    def test_same_four_conditions_then_correct_motion(self):
        rows = list(self.rows.values())
        s = audit.summarize(self.rows,self.batch)
        self.assertEqual((s['matched'],s['original_steps'],s['original_images']),(4,1338,94))
        self.assertEqual(s['independent_trials'],0)
        self.assertTrue(s['paired_effect'])
        self.assertFalse(s['passed'])
        self.assertEqual(s['new_requests'],[[exp.SLOTS[3],439]])
        self.assertEqual([r['prefix']['additional_steps'] for r in rows],[0,0,0,44])
        self.assertTrue(all(r['prefix']['matched'] and not r['prefix']['mismatched'] for r in rows))
        actual = rows[-1]['recovery']
        self.assertEqual([s['mode'] for s in actual['shots']],
                         ['transverse','native_inner','transverse','baseline'])
        self.assertEqual(actual['movement']['physical_pairs'],63)
        self.assertEqual(actual['requested_mm'],1.5)
        self.assertFalse(actual['confirmed'] or actual['restarted'])
        last = actual['shots'][-1]
        self.assertEqual(last['measured']['action'],'overstretch_veto')
        self.assertEqual(last['physical']['span']['action'],'in_band')
        self.assertEqual([r['closures'] for r in rows],[1,0,3,2])

    def test_no_credit_for_unmatched_or_unexecuted_branch(self):
        for key in ('correct','executed','requested'):
            altered = deepcopy(self.rows)
            altered[exp.SLOTS[3]]['prefix'][key] = False
            self.assertFalse(audit.summarize(altered,self.batch)['paired_effect'])
        altered = deepcopy(self.rows)
        row = altered[exp.SLOTS[0]]['prefix']
        row['flags']['nodes'] = row['matched'] = False
        self.assertFalse(audit.summarize(altered,self.batch)['paired_effect'])
