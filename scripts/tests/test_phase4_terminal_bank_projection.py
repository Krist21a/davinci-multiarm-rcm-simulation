from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('analysis','task','tests','vision','learn')]
import phase4_terminal_bank_projection as study
from phase4_terminal_bank_projection import projection,read,sha


class BankProjection(unittest.TestCase):
    def test_inverse_perspective_reconstructs_station(self):
        p = np.array([0.,2.])
        uv = np.array([[0.,0.],[0.,4.]])
        z = np.array([.126,.132])
        delta,offset = projection.displacement(p,uv,z,0.,8.9)
        self.assertAlmostEqual(offset[0],0.)
        self.assertAlmostEqual(offset[1],-delta)
        f = (p+offset)[1]/4.
        self.assertAlmostEqual(8.+2.*(f/z[1])/((1.-f)/z[0]+f/z[1]),8.9)
        for x in (8.,8.05,9.95,10.,np.nan):
            with self.assertRaises(ValueError):
                projection.displacement(p,uv,z,0.,x)

    def test_original_target_and_new_interval_required(self):
        rows = read(study.HOME/study.ID/'scores.json')
        old = next(v['proof'] for v in rows.values() if v['proof']['accepted'])
        self.assertTrue(study.inside(old))
        for path,val in [('original','BELOW_CERT'),('revised','UNKNOWN')]:
            p = deepcopy(old)
            p[path]['status'] = val
            with self.assertRaisesRegex(ValueError,'invalid projection'):
                study.inside(p)
        p = deepcopy(old)
        p['revised']['interval'][0] -= .0001
        with self.assertRaisesRegex(ValueError,'invalid projection'):
            study.inside(p)
        p = dict(old,delta_px=1.1)
        with self.assertRaisesRegex(ValueError,'unsupported correction'):
            study.inside(p)

    def test_cannot_delete_a_refusal(self):
        rows = read(study.HOME/study.ID/'scores.json')
        del rows[next(k for k,x in rows.items() if not x['proof']['accepted'])]
        with self.assertRaisesRegex(ValueError,'missing exposure'):
            study.summarize(rows)

    def test_locked_comparison(self):
        root = study.HOME/study.ID
        self.assertEqual(sha(root/'summary.json'),'692ba2d773f2552ae693721d013751bdb35d8ebc62b29398c1b32e4ebc78b9ad')
        self.assertEqual(sha(root/'lock.json'),'1eabd5324fa8acc31ad6fa86dbbec82bcd6428e707ff1c8347f47518448cca37')
        self.assertEqual(read(root/'lock.json')['start'],sha(root/'start.json'))
        # The full acquisition registration also checks external raw predictions on F.
        # The portable receipt verifies the archived parent and all repository sources.
        plan = read(root/'start.json')
        self.assertEqual(plan['parent'],sha(study.SOURCE/'summary.json'))
        self.assertEqual(plan['mode'],'span')
        self.assertEqual(projection.CAL,study.prior.calibrate()['span'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(study.ROOT/path),pin)
        rows = read(root/'scores.json')
        report = study.summarize(rows)
        self.assertEqual(read(root/'summary.json'),dict(report,lock=sha(root/'lock.json'),
                                                     scores=sha(root/'scores.json')))
        self.assertTrue(report['eligible'])
        self.assertEqual((report['shots'],report['covered'],report['overlap']),(75,34,28))
        self.assertEqual(report['partial_false']+report['earlier_false']+report['lost'],0)
        self.assertEqual(report['recovered'],2)
        self.assertLess(report['maximum_width_mm'],.50)
