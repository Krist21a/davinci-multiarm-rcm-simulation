"""Pooled contour coverage, disjoint inputs, unchanged arrival observations and hard failures."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_open_pool as study
import score_phase4_open_pool as scoring
from phase4_open_pool import fit,source,HOME,ID,sha,read,worker

PROOF = HOME/ID/'transfer'


class OpenPool(unittest.TestCase):
    def test_training(self):
        interrupted = HOME/source.ID/'calibration/start.json'
        self.assertEqual(sha(interrupted),fit.FIRST)
        path = study.CAL
        plan = read(path/'start.json')
        self.assertEqual(read(interrupted)['frames'],plan['frames'])
        record = read(path/'summary.json')
        self.assertEqual(sha(path/'summary.json'),study.PIN)
        self.assertEqual(record['start'],sha(path/'start.json'))
        self.assertEqual(record['profile'],sha(worker.PROFILE))
        self.assertEqual(record['coverage'],[11]+22*[12])
        self.assertEqual(record['rows'],1428)
        self.assertEqual(len(set(plan['frames'].values())),105)
        self.assertFalse(set(plan['training']) & set(plan['testing']))
        self.assertEqual(plan['missing'],list(source.MISSING))
        self.assertEqual(list(source.PINS),plan['training']+plan['testing'])
        for family,pin in source.PINS.items():
            folder = HOME/family
            self.assertEqual(sha(folder/'audit/summary.json'),pin)
            self.assertEqual(sha(folder/'lock.json'),read(folder/'audit/summary.json')['physical'])
            lock = read(folder/'lock.json')
            for key,digest in plan['frames'].items():
                g,slot,role = key.split('/')
                if g==family:
                    self.assertEqual(digest,lock[slot+'/'+role+'.npz'])
        original = worker.station.PROFILE,worker.station.PIN
        pooled = worker.calibration()
        self.assertFalse(pooled.flags.writeable)
        self.assertEqual(original,(worker.station.PROFILE,worker.station.PIN))
        self.assertFalse(np.array_equal(pooled,worker.station.calibration()))

    def test_joint_fit(self):
        rows = np.zeros((12,119,5))
        rows[:,:,0:2] = [940.,960.]
        rows[:,:,2] = 719.5-fit.eye.blade.FOCAL*np.linspace(-4.4,.15,119)/140.
        rows[:,:,3:] = [140.,20.]
        points = np.tile([0.,0.,140.],(12,1))
        model,counts,_ = fit.joint(rows,points)
        self.assertEqual(counts,[12]*23)
        np.testing.assert_allclose(np.array(model)[:,3],0.,atol=1.e-10)
        with self.assertRaises(ValueError):
            fit.joint(rows[:-1],points[:-1])
        rows[:2,:,2] = 719.5-fit.eye.blade.FOCAL*np.linspace(-4.2,.15,119)/140.
        with self.assertRaisesRegex(ValueError,'coverage'):
            fit.joint(rows,points)

    def test_route(self):
        example = dict(observed=True,profiles={'station':{'valid':True}},edge_m=[0.,0.,0.],tip_m=[0.,0.,.012])
        self.assertTrue(worker.distant(example))
        for x in (.009,.010):
            self.assertFalse(worker.distant(dict(example,tip_m=[0.,0.,x])))
        self.assertFalse(worker.distant(dict(observed=False)))
        self.assertFalse(worker.distant(dict(example,profiles={'station':{'valid':False}})))

    def test_transfer(self):
        plan,lock,rows,report = (read(PROOF/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(PROOF/'summary.json'),'ee5ef5683195b56583d156830a32f2971a2cefa95f63bef75b8d27bfb199aafd')
        self.assertEqual(sha(PROOF/'start.json'),lock['start'])
        self.assertEqual(lock['start'],scoring.START)
        self.assertEqual(sha(PROOF/'lock.json'),scoring.LOCK)
        self.assertEqual(report['lock'],scoring.LOCK)
        self.assertEqual(sha(PROOF/'scores.json'),report['scores'])
        self.assertEqual(sha(Path(scoring.__file__)),report['scorer'])
        for path,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/path),pin,path)
        self.assertEqual(plan['calibration'],study.PIN)
        fit_plan = read(study.CAL/'start.json')
        expected = {k:v for k,v in fit_plan['frames'].items() if k.split('/')[0] in fit.TEST}
        self.assertEqual(plan['frames'],expected)
        self.assertEqual(list(rows),list(expected))
        for k,v in scoring.summary(rows).items():
            self.assertEqual(report[k],v,k)
        self.assertTrue(report['passed'] and report['retained_refusal'])
        self.assertFalse(report['qualification'] or report['authority'] or report['new_families'])
        self.assertEqual([report[k] for k in ('calls','original','station','arrival','closed','improved')],
                         [93,30,31,31,31,26])
        for key,row in rows.items():
            if not key.endswith('/settled'):
                for field,vector in (('original_mm','original_xyz_mm'),('tip_mm','xyz_mm')):
                    self.assertAlmostEqual(row[field],np.linalg.norm(row[vector]))
        self.assertAlmostEqual(report['max_mm'],.035847755)
        self.assertAlmostEqual(report['max_original_mm'],.056145673)

    def test_no_replacement_or_credit_after_refusal(self):
        rows = read(PROOF/'scores.json')
        before,opened,arrival = list(rows)[:3]
        for key,field,value in ((before,'withheld',False),(opened,'tip_mm',.05),(opened,'route',False),
                                (opened,'ms',200.001),(arrival,'identical',False),
                                (scoring.STOP,'retained_refusal',False)):
            altered = deepcopy(rows)
            altered[key][field] = value
            with self.subTest(field=field):
                self.assertFalse(scoring.summary(altered)['passed'])
        altered = deepcopy(rows)
        altered[before] = altered[opened]
        with self.assertRaisesRegex(ValueError,'lost image'):
            scoring.summary(altered)
        del altered[before]
        with self.assertRaisesRegex(ValueError,'lost image'):
            scoring.summary(altered)


if __name__=='__main__':
    unittest.main()
