"""RGB response experiments preserve the optical geometry and fail on a missing control."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_wide_detail as study
from phase4_wide_detail import read,sha


class DetailResponse(unittest.TestCase):
    def test_exact_control_and_flat_fields(self):
        x = np.resize(np.arange(256,dtype=np.uint8),(960,1280,3))
        self.assertTrue(np.array_equal(study.response(x,1.,0),study.bind.response.mapped(x)))
        before = np.full_like(x,128)
        for setting in ((1.,-2),(.75,-1),(1.25,2),(1.50,4)):
            result = study.response(before,*setting)
            self.assertFalse(result.flags.writeable)
            self.assertTrue(np.all(result==77))
        self.assertTrue(np.all(before==128))
        with self.assertRaises(ValueError):
            study.response(before,1.,5)
        with self.assertRaises(ValueError):
            study.response(before[:,1:],1.,0)

    def test_symmetric_filter_no_channel_leakage(self):
        image = np.zeros((960,1280,3),np.uint8)
        image[420,520,1] = 255
        soft = study.response(image,1.,-2)
        self.assertFalse(soft[:,:,[0,2]].any())
        self.assertEqual(np.count_nonzero(soft),9)
        self.assertEqual(soft[419:422,519:522,1].tolist(),[[10,19,10],[19,38,19],[10,19,10]])
        sharp = study.response(image,1.,4)
        self.assertEqual(np.count_nonzero(sharp),1)
        self.assertEqual(sharp[420,520,1],255)

    def test_archived_grid(self):
        root = study.HOME/study.ID
        plan,lock,report,rows = (read(root/(k+'.json')) for k in ('start','lock','summary','scores'))
        self.assertEqual(sha(root/'start.json'),lock['start'])
        self.assertEqual(sha(root/'lock.json'),report['lock'])
        self.assertEqual(sha(root/'scores.json'),report['scores'])
        self.assertEqual(sha(study.BASE/'summary.json'),plan['control'])
        self.assertEqual(plan['settings'],[list(s) for s in study.SETTINGS])
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        for k,v in study.summarize(rows).items():
            self.assertEqual(v,report[k],k)
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        self.assertEqual(report['matched'],8)
        for row in rows:
            self.assertEqual(list(row['slots']),study.SLOTS)
            for sequence in row['slots'].values():
                first = sequence['pair']
                self.assertEqual('second' in sequence,first['accepted'] and first['ms']<=200.)
        with self.assertRaises(ValueError):
            study.summarize(rows[:-1])
        self.assertEqual(sha(root/'summary.json'),
                         '9454b99e4ff2e9037d0a64852aa456c9e65f99b5948ab9acf5dfbb3faa892ca4')
        self.assertEqual(report['calls'],121)
        self.assertEqual(report['post_attempts'],25)
        self.assertEqual(report['post_accepted'],0)
        self.assertEqual(sum(report['post_refusals'].values()),25)
        self.assertEqual(report['late'],0)
        self.assertEqual(report['qualified_settings'],[])
        # Even a seemingly perfect candidate is invalid with an incomplete control.
        rows[-1].update(refs=4,accepted=4,accurate=4,late=0)
        self.assertEqual(study.summarize(rows)['qualified_settings'],[rows[-1]['setting']])
        rows[0]['matched'] -= 1
        self.assertEqual(study.summarize(rows)['qualified_settings'],[])


if __name__=='__main__':
    unittest.main()
