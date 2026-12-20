"""No future observations or materials in the warning response forecast."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_warning_response_audit as study
from phase4_warning_response_audit import HOME,ROOT,read,sha,eye,fixed


class WarningResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = HOME/study.ID
        cls.rows = read(cls.p/'scores.json')
        cls.both = cls.rows['phase4_bank_stress_v1/probe_2_0']

    def test_discordant_or_missing_receipt(self):
        seq = self.both['samples']
        self.assertEqual(eye.forecast(seq+[None],fixed.RADII,fixed.LIMITS),self.both['pred'])
        self.assertIsNone(eye.forecast(seq[:-1],fixed.RADII,fixed.LIMITS))
        for sides,reason in [([None,-.1],'discordant'),([0.,0.],'discordant'),([.1,-.2],'unsupported')]:
            q = deepcopy(seq)
            x = q[-1]['channels']['wide_outline']
            x.update(sides=sides,mm=None if None in sides else sum(sides))
            pred = eye.forecast(q,fixed.RADII,fixed.LIMITS)
            self.assertEqual(pred['reason'],reason)
            self.assertNotIn('steps',pred)
            self.assertFalse(pred['authority'])

    def test_travel_limits_and_fixed_sides(self):
        for mm in ([.14,0.],[.25,.05],[0.,.24],[0.,0.],[.15,.15]):
            d = np.array(eye.schedule(mm))
            self.assertEqual(d.shape,(8,2))
            self.assertTrue(np.all((d>0.).sum(axis=1)<=1))
            self.assertLessEqual(d.max(),.05)
            np.testing.assert_allclose(d.sum(0),mm,atol=1.e-12)
        for x in ([-.01,.12],[0.,.26],[.23,.15],[.13,float('nan')]):
            with self.subTest(x=x),self.assertRaises(ValueError):
                eye.schedule(x)
        for mode in eye.MODES:
            d = study.perturb(self.both['pred'],mode,'10_-10')
            self.assertEqual(d.shape,(17,2))
            np.testing.assert_allclose(d[:16:2],d[1:16:2])
            np.testing.assert_allclose(d[-1],d[-2])
            self.assertTrue((np.diff(d[:16],axis=0)>=0.).all())
            if mode=='flagged':
                self.assertFalse(d[:,1].any())

    def test_forecast_and_sealed_evidence(self):
        p = self.p
        cfg = read(p/'start.json')
        s = read(p/'summary.json')
        self.assertEqual(sha(p/'summary.json'),'d54429928e8cdba6cbea4f2a8dbe9a43fc30430ef900de94bba1199005ff3045')
        self.assertEqual(sha(p/'scores.json'),s['scores'])
        self.assertEqual(sha(p/'lock.json'),s['lock'])
        self.assertEqual(sha(p/'start.json'),read(p/'lock.json')['start'])
        self.assertEqual(sha(HOME/study.parent.ID/'summary.json'),cfg['parent'])
        for k,h in cfg['inputs'].items():
            self.assertEqual(sha(ROOT/k),h)
        archived = read(HOME/study.parent.ID/'scores.json')['records']
        for name,r in self.rows.items():
            old = [x['sample'] for x in archived if name==x['group']+'/'+x['slot']]
            self.assertEqual(old[:len(r['samples'])],r['samples'])
            self.assertEqual(eye.forecast(old,fixed.RADII,fixed.LIMITS),r['pred'])
        report = study.summarize(self.rows)
        self.assertEqual(report,{k:s[k] for k in report})
        self.assertEqual([s[k] for k in ('sequences','alerted','origins','states','comparisons',
                                          'unique_paths')],[48,10,3,8,200,93])
        self.assertFalse(s['eligible'] or s['authority'] or s['qualification'] or s['independent_trials'])
        for mode,expected in zip(eye.MODES,(0,10,9,10),strict=True):
            entry = s['results'][mode]
            self.assertEqual((entry['nominal'],entry['corners'],entry['alarms']),(expected,expected*4,0))

    def test_invalid_counterfactual(self):
        for change in ('unplanned','alert','loss','width','end'):
            rows = deepcopy(self.rows)
            z = rows['phase4_bank_stress_v1/probe_2_0']
            profile = z['profiles']['independent']['nominal']
            if change=='unplanned':
                z['pred']['mm']['equal'][1] += .01
            elif change=='alert':
                z['pred']['authority'] = True
            elif change=='loss':
                profile['min_deep'] = 1
            elif change=='width':
                profile['widths']['382']['left']['mm'] = 1.
            else:
                profile['end'] = 382
            with self.subTest(change=change),self.assertRaises(Exception):
                study.summarize(rows)


if __name__=='__main__':
    unittest.main()
