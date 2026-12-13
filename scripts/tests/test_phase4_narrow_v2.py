"""Preflight review, sealed split and observer binding for the revised fixture."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/task'))
import phase4_narrow_v2 as second


class Revision(unittest.TestCase):
    def test_training_stop_retains_entire_incomplete_family(self):
        path = second.HOME/'stop.json'
        self.assertEqual(second.sha(path),'6da2cb20a7d530910503141e0c59655ffcdd52dfe346c7e64e8d36e39ddb23c3')
        doc = second.read(path)
        self.assertEqual(doc['schedule'],second.sha(second.PLAN))
        for field,name in [('source','phase4_narrow_v2_stop.py'),('verifier','phase4_narrow_receipt.py')]:
            self.assertEqual(doc[field],second.sha(ROOT/'scripts/analysis'/name))
        self.assertFalse(any(doc[k] for k in ('complete','fit','calibration','evaluation','qualified','online')))
        self.assertEqual(list(doc['earlier']),[f'family_{i:03d}' for i in range(0,18,2)])
        self.assertEqual(doc['interrupted'],18)
        self.assertEqual(doc['mechanical']['episodes'],72)
        self.assertEqual(list(doc['cases']),second.blind.NAMES)
        self.assertFalse(any(c['eligible'] for c in doc['cases'].values()))
        issues = [c['motion'] for c in doc['cases'].values() if c['status']=='rejected']
        self.assertEqual(len(issues),4)
        for m in issues:
            self.assertLess(m['opening_um'],50.)
            self.assertLessEqual(m['adjust_um'],12.5+1e-6)
            self.assertGreaterEqual(m['residual_um'],50.)
            self.assertEqual(len(m['displacement_uvn_um']),16)

    def test_measured_fixture_evidence(self):
        proof = second.PROOF
        self.assertEqual(second.sha(proof/'refresh.json'),second.read(second.SPEC)['preflight'])
        r = second.read(proof/'refresh.json')
        self.assertTrue(r['passed'])
        self.assertEqual(len(r['checks']),8)
        self.assertEqual(second.sha(proof/'summary.json'),r['summary'])
        doc = second.read(proof/'summary.json')
        self.assertTrue(doc['passed'])
        self.assertEqual(doc['lock_sha256'],second.sha(proof/'lock.json'))
        for file,h in second.read(proof/'lock.json').items():
            self.assertEqual(h,second.sha(proof/file))
        self.assertTrue(all(t['matched'] for t in doc['pairs']))
        for m in r['checks'].values():
            self.assertLess(m['pre_um'],50.)
            self.assertLess(m['residual_um'],50.)
            self.assertLess(m['measured_tip_um'],50.)
            self.assertLessEqual(m['step_mm'],2.+1e-9)
            self.assertLessEqual(m['adjust_um'],12.5+1e-6)

    def test_distinct_rosters_and_immutable_code(self):
        old = second.read(second.PARENT)
        new = second.read(second.PLAN)
        current = second.roster()
        for k in ('jobs','families','inherited','protocol'):
            self.assertEqual(new[k],current[k])
        for field in ('seed','preload_um'):
            def values(plan):
                return {tuple(j[field]) if isinstance(j[field],list) else j[field] for j in plan['jobs']}
            self.assertFalse(values(new)&values(old))
        for section in ('mechanical_sources','acquisition_sources'):
            for path,h in new[section].items():
                self.assertEqual(second.sha(ROOT/path),h,path)
        for group,count in (('train',48),('calibration',16),('evaluation',32)):
            ids = second.acquisition.cohort(new,group)
            self.assertEqual(len(ids),count)
            for i in ids:
                cases = [j for j in new['jobs'] if j['family']==i]
                self.assertEqual(len(cases),8)
                self.assertEqual({x['split'] for x in cases},{group})
                self.assertEqual({(j['band_m'],j['offset_mm']) for j in cases},
                                 {(b,s) for s in (.36,.50) for b in second.dev.BANDS})

    def test_versions_do_not_overwrite_each_other(self):
        pin = second.sha(second.PLAN)
        before = second.blind.PIN
        self.assertNotEqual(pin,before)
        with self.assertRaises(ValueError):
            with second.revision(before):
                self.fail('accepted predecessor')
        with second.revision(pin):
            self.assertEqual(second.audit.PIN,pin)
            self.assertEqual(second.models.PIN,pin)
            self.assertEqual(second.blind.PIN,pin)
            self.assertEqual(second.blind.PLAN,second.PLAN)
            self.assertEqual(second.read(second.FIT)['schedule'],pin)
            self.assertEqual(second.models.SPEC,second.FIT)
            self.assertEqual(len(second.blind.cohorts()['evaluation']),32)
            self.assertIs(second.audit.inspect,second.inspect)
        self.assertEqual(second.blind.PIN,before)
        self.assertEqual(second.blind.PLAN,second.PARENT)
        self.assertIs(second.audit.inspect,second.INSPECT)


if __name__=='__main__':
    unittest.main()
