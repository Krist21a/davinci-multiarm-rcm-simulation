"""Attest the frozen alternative development evaluation and first-fit lineage."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_narrow_evaluation as run


class Evaluation(unittest.TestCase):
    def test_terminal_evidence_from_the_reserved_fixture(self):
        root = run.HOME
        self.assertEqual(run.sha(root/'summary.json'),'815ec984645ba2a057924598b73f4d118141edd39e81be34cbb4da74b8076204')
        doc = run.read(root/'summary.json')
        self.assertEqual(doc['model'],run.sha(run.MODEL))
        self.assertEqual(doc['selection'],run.read(run.MODEL)['selection'])
        self.assertEqual(doc['source'],run.sha(Path(run.__file__)))
        self.assertEqual(doc['schedule'],run.sha(run.PLAN))
        self.assertEqual(doc['scoring'],run.sha(root/'audit.json'))
        self.assertEqual(doc['predictions'],run.sha(root/'lock.json'))
        self.assertEqual(run.read(root/'audit.json')['lock'],doc['predictions'])
        self.assertEqual(run.read(root/'finish.json'),dict(start=run.sha(root/'start.json'),chain=doc['acquisition']))
        self.assertEqual(run.read(root/'start.json')['model'],doc['model'])
        self.assertTrue(doc['passed'] and doc['physical_coverage'] and doc['optical_criteria'])
        self.assertFalse(doc['qualification'] or doc['online'])
        self.assertEqual(doc['mechanical']['support_steps'],256*672)
        self.assertEqual(len(doc['cases']),256)
        self.assertEqual(len({r['key'] for r in doc['cases']}),256)
        for j,band in enumerate(doc['bands']):
            cases = [r for r in doc['cases'] if r['band']==j]
            self.assertEqual(band['all'],run.models.totals(cases))
            self.assertEqual(band['matched'],run.models.totals([r for r in cases if r['matched']]))
            self.assertEqual(len(cases),64)
            self.assertEqual(band['all']['worst_ms'],max(r['worst_ms'] for r in cases))
            self.assertLessEqual(band['all']['worst_ms'],200)
            self.assertEqual(band['all']['confusion']['PARTIAL']['head']['partial'],32)
            self.assertEqual(band['all']['confusion']['PARTIAL']['target'],0)
            self.assertEqual(band['all']['confusion']['FULL']['target'],32)
            self.assertTrue(all(t['matched'] and t['history'] for t in cases))
            for row in cases:
                if row['candidate']:
                    lo,hi = row['bounds_mm']
                    self.assertTrue(8.5<lo<=9<=hi<10.5 and hi-lo<=.50)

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
