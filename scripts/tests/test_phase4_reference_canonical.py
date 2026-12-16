"""Keep the global failure, local development subset and physical counts distinct."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_reference_canonical as local
from phase4_reference_canonical import HOME,read,sha,prior,rounding,SLOTS


class ReferenceCalibration(unittest.TestCase):
    def test_seals(self):
        for study,pin in ((prior,'697ce5735149f3c97522603c07f4979114e83e16eab96959bb7ff9f00aee067d'),
                          (local,'10472dcca7275449806033dd6b7f96e1b777edfaa08773f8bcc42a9aafb979c9')):
            folder = HOME/study.ID
            plan,lock,rows,report = (read(folder/(k+'.json')) for k in ('start','lock','scores','summary'))
            self.assertEqual(sha(folder/'summary.json'),pin)
            self.assertEqual(sha(folder/'scores.json'),report['scores'])
            self.assertEqual(sha(folder/'lock.json'),report['lock'])
            self.assertEqual(sha(folder/'start.json'),lock['start'])
            for key,value in plan['sources'].items():
                self.assertEqual(sha(ROOT/key),value,key)
            expected = prior.summary(rows) if study is prior else local.describe(rows)
            self.assertEqual(report,dict(expected,scores=report['scores'],lock=report['lock']))
            self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
            self.assertEqual(len(plan['names']),32)
            self.assertEqual(plan['missing'],[list(p) for p in prior.MISSING])
            for (k,n),(other,slot) in zip(plan['names'],plan['controls'],strict=True):
                self.assertNotEqual(k,other)
                self.assertEqual(n,slot)
            self.assertEqual(report['recovered'],2)
            self.assertEqual(report['late'],0)
            if study is prior:
                self.assertFalse(report['passed'])
                self.assertEqual(report['accepted'],52)
                self.assertEqual(len(report['refused']),6)
                for key in report['refused']:
                    self.assertTrue(key.endswith('/probe_1_0'))
                    self.assertEqual(rows[key]['observed'][0]['reason'],'no_aperture')
            else:
                self.assertTrue(report['passed'])
                self.assertEqual(report['accepted'],64)
                self.assertEqual(report['joint'],30)
                self.assertEqual(report['earlier']['joint'],23)
                self.assertEqual(report['calibration']['joint'],7)
                self.assertEqual(report['controls'],dict(UNKNOWN=27,UNCUT=5))

    def test_geometry(self):
        data = read(HOME/rounding.ID/'observations.json')
        points = [data[n][k]['offset'] for n in SLOTS for k in ('old_old','new_new')]
        pairs = local.calibrate(points)
        self.assertEqual(local.calibrate(points[::-1]),pairs)
        self.assertEqual([list(p) for p in pairs],read(HOME/local.ID/'start.json')['anchors'])
        for bad in (points[1:],points[1:]+[[185,192]],points[1:]+[[-1,0]]):
            with self.assertRaises(ValueError):
                local.calibrate(bad)

        # Exercise the actual operators on the CPU without importing the GPU-only adapter.
        with patch.dict(sys.modules,phase4_wide_confirm_worker=SimpleNamespace(Candidate=object,transport=None)):
            from phase4_reference_horizontal_worker import horizontal
            from phase4_reference_canonical_worker import canonical,PAIRS
        self.assertEqual(PAIRS,pairs)
        for x,y in [(x,y) for y in (186,191,192,193) for x in range(173,189)]:
            value = np.array([[x,y]]*2)
            target = x-int((x-1,y) in pairs)
            np.testing.assert_array_equal(canonical(value),[[target,y]]*2)
            np.testing.assert_array_equal(value,[[x,y]]*2)
            np.testing.assert_array_equal(horizontal(value),[[x+(3-x+2)%4-2,y]]*2)
        for op in (horizontal,canonical):
            for invalid in ([[0,1],[1,1]],[[1,1]],[[1,385],[1,385]]):
                with self.assertRaises(ValueError):
                    op(np.array(invalid))

    def test_no_omission_or_false_progress(self):
        rows = read(HOME/local.ID/'scores.json')
        complete = next(k for k,v in rows.items() if len(v['observed'])==2)
        bad = deepcopy(rows)
        del bad[complete]
        with self.assertRaises(ValueError):
            local.describe(bad)
        bad = deepcopy(rows)
        bad['/'.join(prior.REJECTED)]['observed'].append(rows[complete]['observed'][1])
        with self.assertRaises(ValueError):
            local.describe(bad)
        for role,index,field,value in (('uncut',1,'raw','BELOW_CERT'),('observed',1,'mm',3.81),
                                       ('observed',0,'ms',200.001),('observed',1,'accepted',False)):
            bad = deepcopy(rows)
            bad[complete][role][index][field] = value
            self.assertFalse(local.describe(bad)['passed'])


if __name__=='__main__':
    unittest.main()
