"""The concurrent edge fit can only read the immutable frame until the worker replies."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
from threading import Event,get_ident
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_narrow_overlap as worker
import phase4_narrow_overlap_replay as study
from phase4_narrow_overlap_replay import read,sha


def page():
    shape = worker.SHAPE
    planes = np.zeros((*shape,3),np.uint8),np.zeros(shape,np.float32),np.zeros(shape,bool)
    for a in planes:
        a.flags.writeable = False
    return planes


class NarrowOverlap(unittest.TestCase):
    def test_immutable_only(self):
        planes = page()
        observer = worker.optics.Observer()
        with ThreadPoolExecutor(1) as pool,patch.object(worker,'fit') as fit:
            for a in planes:
                a.flags.writeable = True
                with self.assertRaises(worker.shared.Unreadable):
                    worker.evaluate(observer,planes,pool)
                a.flags.writeable = False
            fit.assert_not_called()
            self.assertFalse(observer.seen or observer.failed)

    def test_no_background_work_after_duplicate_or_fault(self):
        planes = page()
        observer = worker.optics.Observer()
        observer.seen.add('x')
        owner = get_ident()
        for fail in (False,True):
            started,release,finished = Event(),Event(),Event()
            def calculate(inputs):
                started.set()
                self.assertTrue(release.wait(4))
                finished.set()
                return get_ident(),inputs
            def digest(inputs):
                self.assertIs(inputs,planes)
                self.assertEqual(owner,get_ident())
                self.assertTrue(started.wait(4))
                release.set()
                if fail:
                    raise RuntimeError('bad hash')
                return 'x'
            with (ThreadPoolExecutor(1) as pool,patch.object(worker,'fit',side_effect=calculate),
                  patch.object(worker.optics,'fingerprint',side_effect=digest)):
                observer.failed = False
                if fail:
                    with self.assertRaisesRegex(RuntimeError,'bad hash'):
                        worker.evaluate(observer,planes,pool)
                else:
                    row = worker.evaluate(observer,planes,pool)
                    self.assertEqual((row['decision'],row['bound']),('UNKNOWN',False))
                    self.assertTrue(observer.failed)
                self.assertTrue(finished.is_set())
                self.assertEqual(observer.seen,{'x'})

    def test_failed_fit_and_page_reuse(self):
        planes = page()
        observer = worker.optics.Observer()
        results = []
        def unreadable(a,b,c,angle):
            results.append((get_ident(),a.data[0,0,0],angle))
            raise worker.shared.Unreadable
        with (ThreadPoolExecutor(1) as pool,patch.object(worker.optics.wall,'datum',unreadable),
              patch.object(worker.shared.projected.pixels,'datum',unreadable)):
            for i in (3,41):
                observer.reset()
                planes[0].flags.writeable = True
                planes[0][0,0,0] = i
                planes[0].flags.writeable = False
                row = worker.evaluate(observer,planes,pool)
                self.assertTrue(observer.failed)
                self.assertEqual((row['decision'],row['bound']),('UNKNOWN',False))
                self.assertEqual(row['digest'],worker.optics.fingerprint(planes))
        self.assertEqual([(value,angle) for _,value,angle in results],[(3,20),(41,20)])
        self.assertTrue(all(t!=get_ident() for t,_,_ in results))

    def test_complete_comparison(self):
        base = study.HOME/study.ID
        plan,lock,data,report = [read(base/(k+'.json')) for k in ('start','lock','scores','summary')]
        self.assertEqual(sha(base/'summary.json'),'c33964933ca62a8d26d7ea0bff4c1bed4c6994ff6c82601879b6a227b0fd5f82')
        self.assertEqual(plan['names'],[list(k) for k in study.expected()])
        self.assertEqual(plan['baseline'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['review'],sha(study.REVIEW/'summary.json'))
        self.assertEqual(plan['methods'],list(study.LABELS))
        self.assertEqual(sha(base/'start.json'),lock['start'])
        for name,pin in plan['sources'].items():
            self.assertEqual(sha(ROOT/name),pin,name)
        self.assertEqual(report,dict(study.summary(data),lock=sha(base/'lock.json'),scores=sha(base/'scores.json')))
        self.assertFalse(report['authority'] or report['qualification'] or report['new_families'])
        self.assertEqual([report[k]['n'] for k in ('overall','serial_first','overlap_first','added')],
                         [241,121,120,46])
        for k,v in (('reset',False),('index',2),('ms',[0.,4.]),('late',[True,True])):
            changed = deepcopy(data)
            next(iter(changed['rows'].values()))[k] = v
            with self.assertRaises(ValueError):
                study.summary(changed)
        changed = deepcopy(data)
        changed['rows'].popitem()
        with self.assertRaises(ValueError):
            study.summary(changed)
        for k in ('archived','equal','bound'):
            changed = deepcopy(data)
            next(iter(changed['rows'].values()))[k] = False
            self.assertFalse(study.summary(changed)['passed'])
        changed = deepcopy(data)
        next(iter(changed['rows'].values())).update(ms=[201.,200.],late=[True,False])
        self.assertFalse(study.summary(changed)['passed'])
        changed = deepcopy(data)
        for row in list(changed['rows'].values())[195:]:
            row.update(ms=[50.,51.],late=[False,False])
        self.assertFalse(study.summary(changed)['added']['improved'])
        self.assertFalse(study.summary(changed)['passed'])
        self.assertTrue(report['passed'] and report['controls'])
        self.assertEqual((report['exact'],report['late'],report['overall']['faster']),(241,0,241))


if __name__=='__main__':
    unittest.main()
