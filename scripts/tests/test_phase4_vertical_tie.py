"""The only legal change is an equidistant vertical phase in the post-bite read."""
from copy import deepcopy
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests','task','analysis','vision','learn')]
import phase4_vertical_tie as study
import phase4_wide_stride_worker as stride
from phase4_vertical_tie import read,sha


def implementation():
    handler = SimpleNamespace(aligned=stride.aligned)
    class Base:
        def _slit_forward_only(self,rc,zc,k,obj,state):
            return handler.aligned
    api = SimpleNamespace(Surface=Base,transport=None)
    spec = spec_from_file_location('vertical_worker_under_test',study.WORKER)
    module = module_from_spec(spec)
    with patch.dict(sys.modules,phase4_wide_confirm_worker=handler,phase4_surface_reference_worker=api):
        spec.loader.exec_module(module)
    return module


class VerticalTie(unittest.TestCase):
    def test_all_positions(self):
        worker = implementation()
        for y in range(383):
            tile = np.array([[25,30],[187,y]])
            before = tile.copy()
            old = stride.aligned(tile,'p11')
            candidate = worker.aligned(tile,'p11')
            self.assertTrue(np.array_equal(tile,before))
            self.assertTrue(np.array_equal(candidate[0],candidate[1]))
            self.assertEqual(int(candidate[1,0]),int(old[1,0]))
            self.assertEqual(abs(y-candidate[1,1]),abs(y-old[1,1]))
            self.assertEqual(study.lattice(dict(raw=tile[1].tolist(),chosen=candidate[1].tolist())),y%4==3)
        with self.assertRaises(ValueError):
            worker.aligned(np.array([[25,30],[187,383]]),'p11')
        for chosen in ([189,197],[185,193],[185,201]):
            with self.assertRaises(ValueError):
                study.lattice(dict(raw=[185,195],chosen=chosen))

    def test_scope(self):
        worker = implementation()
        run = worker.Vertical()._slit_forward_only
        for state,ref,far in (('WORK',False,.20),('READ',True,.20),('READ',False,.30),('READ',False,.20)):
            expected = worker.aligned if (state,ref,far)==('READ',False,.20) else stride.aligned
            self.assertIs(run(None,None,None,dict(reference=ref,K=[0,0,0,far]),state),expected)
            self.assertIs(worker.current.aligned,stride.aligned)

    def test_all_archive_rows(self):
        base = study.HOME/study.ID
        plan,lock,rows,report = (read(base/(k+'.json')) for k in ('start','lock','scores','summary'))
        self.assertEqual(sha(base/'summary.json'),'ab4d02f839ac163936c4da76a3ae5c20ce0652eefac607ff11a14626745f6475')
        self.assertEqual(plan['source'],sha(study.BASE/'summary.json'))
        self.assertEqual(plan['names'],[list(p) for p in study.NAMES])
        self.assertEqual(plan['missing'],[list(p) for p in study.MISSING])
        self.assertEqual(plan['controls'],[list(study.control(*p)) for p in study.NAMES])
        self.assertEqual(lock['start'],sha(base/'start.json'))
        for f,digest in plan['sources'].items():
            self.assertEqual(sha(ROOT/f),digest,f)
        self.assertEqual(report,dict(study.summary(rows),scores=sha(base/'scores.json'),lock=sha(base/'lock.json')))
        self.assertFalse(report['qualification'] or report['authority'] or report['new_families'])
        self.assertTrue(report['passed'])
        for key,count in dict(accepted=88,posts=41,joint=41,missing=3,controls=44,false_progress=0,drift=0,
                              errors=0,calls=173,late=0).items():
            self.assertEqual(report[key],count,key)
        slot = study.live.ID+'/probe_1_0'
        self.assertEqual(report['post_ties'],[slot])
        self.assertEqual(len(report['control_ties']),15)
        record = rows[slot]['observed'][1]
        self.assertEqual(record['lattice'],dict(raw=[185,195],chosen=[185,197]))
        self.assertTrue(record['interval'][0]<=3.<=record['interval'][1]<record['original_interval'][0])
        for k,v in (('ms',201.),('accepted',False),('accurate',False),('interval',[3.1,3.2])):
            broken = deepcopy(rows)
            broken[slot]['observed'][1][k] = v
            self.assertFalse(study.summary(broken)['passed'])
        broken = deepcopy(rows)
        next(iter(broken.values()))['observed'][1]['mm'] += .001
        self.assertFalse(study.summary(broken)['passed'])
        rows[slot]['uncut'][1]['raw'] = 'BELOW_CERT'
        self.assertFalse(study.summary(rows)['passed'])


if __name__=='__main__':
    unittest.main()
