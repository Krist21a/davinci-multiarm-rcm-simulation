"""Attest the frozen alternative development evaluation and first-fit lineage."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_narrow_evaluation as run


class Evaluation(unittest.TestCase):
    def test_sealed_model_and_new_cases(self):
        self.assertEqual(run.sha(run.PLAN),'68e196e49ce27a19db0b6166e8bfd486f8d5c1bf1fd3b1d3679c8b9501463bb9')
        run.proof()
        plan = run.read(run.PLAN)
        self.assertEqual(run.roster()['jobs'],plan['jobs'])
        self.assertEqual(plan['guide_order'],[.0005,.0001,.0015,None])
        self.assertEqual(run.read(run.MODEL)['selection']['variant'],'previous_current')
        self.assertFalse(run.read(run.live.STOP)['scoring'])
        for field in ('acquisition_sources','mechanical_sources'):
            for path,h in plan[field].items():
                self.assertEqual(run.sha(ROOT/path),h,path)
        jobs = plan['jobs']
        self.assertEqual({r['seed'] for r in jobs},set(range(4180000,4180256)))
        self.assertEqual({r['family'] for r in jobs},set(range(100,132)))
        self.assertEqual({r['split'] for r in jobs},{'evaluation'})
        self.assertEqual(len({tuple(r['preload_um']) for r in jobs}),32)
        for number in range(100,132):
            rows = [r for r in jobs if r['family']==number]
            self.assertEqual(len({tuple(r['preload_um']) for r in rows}),1)
            self.assertEqual({(r['band_m'],r['offset_mm']) for r in rows},
                             {(b,s) for b in plan['guide_order'] for s in (.50,.36)})
        for p in (run.old.PLAN,run.old.second.PLAN,run.old.second.PARENT):
            self.assertFalse({tuple(r['preload_um']) for r in jobs}&
                             {tuple(r['preload_um']) for r in run.read(p)['jobs']})

    def test_bound_only_in_own_context(self):
        pin = run.sha(run.PLAN)
        observed = run.blind.exposure
        plans = run.audit.PLAN,run.acquisition.REGISTER
        with self.assertRaises(ValueError):
            with run.bound(run.sha(run.old.PLAN)):
                self.fail('accepted old cohort')
        with run.bound(pin):
            self.assertEqual(run.blind.cohorts(),dict(train=[],calibration=[],evaluation=list(range(100,132))))
            self.assertIs(run.blind.exposure,run.codec.exposure)
            self.assertEqual(run.audit.PLAN,run.PLAN)
            self.assertEqual(run.acquisition.REGISTER,run.PLAN)
            self.assertEqual(run.models.PIN,pin)
            self.assertIs(run.acquisition.live,run.live)
        self.assertIs(run.blind.exposure,observed)
        self.assertEqual((run.audit.PLAN,run.acquisition.REGISTER),plans)


if __name__=='__main__':
    unittest.main()
