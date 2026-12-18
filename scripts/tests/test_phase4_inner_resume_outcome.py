"""Keep every integrated refusal and the raw, optical and geometry evidence bound."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_inner_resume_stopped as audit
from phase4_inner_resume_stopped import exp,read,sha,independent

PIN = '456bdc10682496bb4c2c39139abea3950640ecad311ac9d8ab41473aa8a62293'


class InnerResumeOutcome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = exp.HOME/exp.ID
        cls.q = cls.p/'recovery'
        cls.batch = read(cls.p/'registration.json')
        cls.rows = read(cls.q/'scores.json')

    def test_complete_integrity(self):
        self.assertEqual(self.batch,exp.inputs())
        self.assertEqual(sha(self.p/'lock.json'),audit.replay.RAW)
        self.assertEqual(sha(self.p/'registration.json'),read(self.p/'lock.json')['registration.json'])
        for part in ('audit','continuation','chain','recovery'):
            folder = self.p/part
            self.assertEqual(sha(folder/'start.json'),read(folder/'lock.json')['start'])
        self.assertEqual(sha(self.q/'lock.json'),audit.VISION)
        self.assertEqual(sha(self.q/'summary.json'),PIN)
        self.assertEqual(read(self.q/'summary.json'),dict(audit.summarize(self.rows,self.batch),
            physical=audit.replay.RAW,lock=audit.VISION,scores=sha(self.q/'scores.json'),
            scorer=sha(Path(independent.__file__)),timing=sha(Path(independent.timing.__file__))))

    def test_no_recovery_trials_or_pose_credit(self):
        rows = list(self.rows.values())
        self.assertEqual([r['closures'] for r in rows],[2,0,0,0])
        self.assertEqual([r['support']['steps'] for r in rows],[352,145,176,161])
        self.assertTrue(all(not r['verified'] and not r['recovery']['shots']
                            and not r['recovery']['injected'] for r in rows))
        self.assertFalse(rows[0]['hold']['second_post']['physical']['agrees'])
        self.assertTrue(rows[2]['entry']['near']['accurate'])
        for r,tag in zip(rows[1:],('confirm','adjusted','verify'),strict=True):
            self.assertFalse(r['entry'][tag]['pose_measured'])
            self.assertFalse(r['entry'][tag]['accurate'])
            self.assertEqual(r['hold'][tag]['action'],'missing')

    def test_changed_adjusted_score_is_rejected(self):
        modified = deepcopy(self.rows)
        modified[exp.SLOTS[2]]['entry']['adjusted']['accurate'] = True
        with self.assertRaises(ValueError):
            audit.summarize(modified,self.batch)
