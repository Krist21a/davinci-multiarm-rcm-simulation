"""Keep every integrated refusal and the raw, optical and geometry evidence bound."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_support_resume_stopped as audit
from phase4_support_resume_stopped import exp,read,sha,independent

PIN = 'd5ca3d1c9d865d677321c8e8fe922f11283da8b7e27836a7a85af7f0fe30d397'


class IntegratedOutcome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = exp.HOME/exp.ID
        cls.q = cls.p/'recovery'
        cls.batch = read(cls.p/'registration.json')
        cls.rows = read(cls.q/'scores.json')

    def test_complete_integrity(self):
        self.assertEqual(self.batch,exp.inputs())
        self.assertEqual(sha(self.p/'lock.json'),audit.RAW)
        self.assertEqual(sha(self.p/'registration.json'),read(self.p/'lock.json')['registration.json'])
        for part in ('audit','continuation','chain','recovery'):
            folder = self.p/part
            self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
        self.assertEqual(sha(self.q/'lock.json'),audit.VISION)
        self.assertEqual(sha(self.q/'summary.json'),PIN)
        self.assertEqual(read(self.q/'summary.json'),dict(audit.summarize(self.rows,self.batch),
            physical=audit.RAW,lock=audit.VISION,scores=sha(self.q/'scores.json'),
            scorer=sha(Path(independent.__file__)),timing=sha(Path(independent.timing.__file__))))

    def test_no_credit_for_partial_cut_or_lost_views(self):
        rows = list(self.rows.values())
        self.assertEqual([r['closures'] for r in rows],[1,0,3,2])
        self.assertEqual([r['support']['steps'] for r in rows],[281,160,458,439])
        self.assertEqual([r['damage']['lost'] for r in rows],[6,0,14,10])
        self.assertTrue(all(not r['verified'] and not r['released'] and not r['withdrawn']
                            and not r['damage']['off_centre'] for r in rows))
        self.assertFalse(rows[1]['entry']['near']['pose_measured'])
        self.assertTrue(rows[2]['recovery']['restarted'])
        self.assertEqual(rows[2]['hold']['third_post']['action'],'overstretch_veto')
        self.assertEqual(rows[2]['hold']['third_post']['physical']['action'],'in_band')
        a = rows[3]['recovery']
        self.assertTrue(a['injected'] and not a['restarted'] and not a['confirmed'])
        self.assertEqual(a['requested_mm'],.6)
        self.assertEqual(a['movement']['physical_pairs'],42)
        self.assertEqual([s['consumed'] for s in a['shots']],[True,False])
        self.assertTrue(a['shots'][0]['physical']['span']['agrees'])
        self.assertEqual(a['shots'][1]['measured']['action'],'missing')

    def test_unmeasured_tip_cannot_be_credited(self):
        changed = deepcopy(self.rows)
        for key in ('accurate','pose_measured'):
            tip = changed[exp.SLOTS[1]]['entry']['near']
            tip[key] = True
            with self.assertRaises(ValueError):
                audit.summarize(changed,self.batch)
            tip[key] = False
        del changed[exp.SLOTS[1]]
        with self.assertRaises(ValueError):
            audit.summarize(changed,self.batch)
