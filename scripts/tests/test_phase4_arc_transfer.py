"""The supported observer must not recurse, change apertures or erase refused reads."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/analysis'))
import phase4_arc_recovery as recovery
from phase4_arc_recovery import trial, camera, baseline, HOME, read, sha


class Dispatcher(unittest.TestCase):
    def test_replacement_does_not_replace_its_own_dependency(self):
        manager = camera.both.sequence
        original = manager.closed
        estimator = original.tool
        before = camera.work.observe
        self.assertIs(manager.closed,camera.closed.sensor.original)
        with camera.install():
            self.assertIsNot(manager.closed,original)
            self.assertIs(manager.closed.tool.func,camera.closed.sensor.tool)
            self.assertIs(camera.closed.sensor.original.tool,estimator)
            self.assertIs(camera.closed.sensor.boundary,camera.closed.arc.boundary)
            self.assertIsNot(camera.work.observe,before)
        self.assertIs(manager.closed,original)
        self.assertIs(camera.work.observe,before)
        self.assertIs(manager.closed.tool,estimator)

    def test_failure_exits_without_substituting_a_different_aperture(self):
        with camera.install(),patch.object(camera.both.sequence,'BASE',side_effect=ValueError), \
                patch.object(camera.both.geometry,'observe',side_effect=AssertionError), \
                self.assertRaises(ValueError):
            camera.work.observe(None,None)

    def test_disagreement_and_inadequate_coverage_are_counted(self):
        expected = dict(tip_mm=.01,target_mm=.02,vector_mm=.03)
        for n,change,passed in [(19,0.,True),(18,0.,False),(19,.000001,False)]:
            profile = dict(cap=dict(columns=n,rms_px=.35,iterations=3))
            calls = {'a':dict(result=dict(profile=profile))}
            row = dict(role='closed',key='a',ok=True,errors_mm=dict(tip=.01+change,target=.02,vector=.03))
            trial.compare([row],calls,expected,[dict(role='closed',key='a')])
            self.assertEqual(row['ok'],passed)

    def test_previous_block_is_never_promoted(self):
        blocked = dict(role='open',key='k',ok=False,issue='blocked')
        result = trial.compare([blocked],{},None,[dict(key='k',role='open')])
        self.assertFalse(result[0]['ok'])
        self.assertNotIn('change_mm',result[0])
        with self.assertRaises(ValueError):
            trial.compare([blocked],{},None,[dict(key='other',role='open')])

    def test_changed_open_errors_do_not_count_as_agreement(self):
        previous = dict(key='a',role='open',errors_mm=dict(axial=.004))
        current = dict(key='a',role='open',ok=True,errors_mm=dict(axial=.005))
        trial.compare([current],{},None,[previous])
        self.assertFalse(current['ok'])
        self.assertAlmostEqual(current['change_mm'],.001)


class JointHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = HOME/'replay'
        cls.scores = read(cls.folder/'scores.json')
        cls.summary = read(cls.folder/'summary.json')
        cls.rows = [x for records in cls.scores.values() for items in records.values() for x in items]

    def test_recovery_and_sealed_sources(self):
        self.assertEqual(sha(self.folder/'summary.json'),'bd7cd78aeca9c92fb4f10f7efbbf3daec8cdb6b8bc3c65d48113b469e01e6e47')
        for name in ('lock','scores'):
            self.assertEqual(sha(self.folder/(name+'.json')),self.summary[name])
        start = read(self.folder/'start.json')
        self.assertEqual(sha(self.folder/'start.json'),read(self.folder/'lock.json')['start'])
        self.assertEqual(start['recovery'],read(recovery.RECORD))
        self.assertEqual(start['previous']['protocol'],read(trial.SPEC))
        self.assertEqual(start['previous']['previous'],read(baseline.HOME/'start.json'))
        self.assertEqual(start['previous']['groups'],start['groups'])
        for info in (start,start['previous']):
            for key,pin in info['sources'].items():
                self.assertEqual(sha(ROOT/key),pin)

    def test_all_calls_and_actual_aperture_switches(self):
        self.assertEqual(len(self.rows),960)
        self.assertTrue(self.summary['passed'] and self.summary['posthoc'])
        self.assertEqual(self.summary['digests'],960)
        self.assertFalse(any(self.summary[k] for k in ('qualification','new_families','online','closure_authority')))
        for name,items in self.scores.items():
            self.assertEqual(self.summary['archives'][name],baseline.summarize(items))
            for seq in items.values():
                self.assertEqual([r['role'] for r in seq],['closed','review']+['open','review']*4)
                self.assertTrue(all(r['issue'] is None and r['ok'] and r['ms']<=200. for r in seq))
                self.assertEqual(seq[0]['cap']['columns'],19)
                self.assertLess(seq[0]['cap']['rms_px'],.60)
                self.assertTrue(seq[-2]['swap_ok'])

    def test_match_single_aperture_errors_and_keep_near_threshold_failures(self):
        old = read(baseline.HOME/'scores.json')
        closed = read(trial.CLOSED/'scores.json')
        for name,g in self.scores.items():
            entries = {x['slot']:x for x in closed[name]}
            for key,seq in g.items():
                for x,y in zip(seq,old[name][key],strict=True):
                    self.assertEqual(x['key'],y['key'])
                    if x['role']=='review':
                        continue
                    self.assertEqual(x['change_mm'],0.)
                    if x['role']=='open':
                        self.assertEqual(x['errors_mm'],y['errors_mm'])
                    else:
                        self.assertEqual(x['errors_mm'],{k:entries[key][k+'_mm'] for k in ('tip','target','vector')})
        measured = [x for x in self.rows if x['role']=='open']
        self.assertEqual(baseline.sensitivity(measured),self.summary['sensitivity'])
        self.assertEqual(self.summary['sensitivity'],read(baseline.HOME/'summary.json')['sensitivity'])
        self.assertEqual(self.summary['sensitivity']['0.05']['false_match'],632)


if __name__=='__main__':
    unittest.main()
