"""Rebuild the Phase 2.16–2.18 development and independent counts from Git."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('analysis', 'task', 'data')]
import phase2_evidence as evidence
import verify_phase2_optics as optical
import verify_bilateral_holdout_v1 as mechanical


class Phase2Receipts(unittest.TestCase):
    def test_marked_exposures_and_declared_decisions(self):
        archive = evidence.read(evidence.INDEX)
        panels = archive['panels']
        self.assertEqual(archive['unique_streams'], len({h for group in panels.values() for h in group.values()}))
        expected = {'phase2_optics_v1': (6, 4, True), 'phase2_visual_control_v1': (6, 6, True),
                    'phase2_visual_holdout_v1': (4, 3, False)}
        self.assertEqual(set(panels), set(expected))
        for study, outcome in expected.items():
            path = ROOT/'config/task'/(study+'.json')
            spec = evidence.read(path)
            stored = evidence.read(ROOT/'validation/task'/study/'summary.json')
            report = optical.summarize(stored['cases'], spec)
            for k, v in report.items():
                self.assertEqual(v, stored[k])
            self.assertEqual(tuple(report[k] for k in ('scheduled', 'verified', 'qualified')), outcome)
            if 'previous' in spec:
                prior = ROOT/'validation/task'/spec['previous']/'summary.json'
                self.assertEqual(evidence.sha(prior), spec['previous_sha256'])
            self.assertEqual(stored['batch_sha256'], panels[study]['registration.json'])
            for p in (path, Path(optical.__file__), Path(optical.run.__file__), Path(optical.run.optics.__file__)):
                self.assertEqual(stored['sources'][p.name], evidence.sha(p))
            for trial in stored['cases']:
                name = trial['name']
                self.assertEqual(trial['run_sha256'], panels[study][name+'/run.json'])
                for f in trial['late']:
                    self.assertEqual(f['sha256'], panels[study][name+'/'+f['image']+'.npz'])
                    self.assertEqual(f['side_sha256'], panels[study][name+'/scoring/'+f['image']+'.npz'])
                    total = f['raw_mm'] if spec['mode'] == 'observe' else f['candidate_mm']
                    self.assertAlmostEqual(total, f['active_mm'], places=9)
                if spec['phase'] == '2.17':
                    self.assertTrue(trial['identical_moves'])
                    self.assertGreaterEqual(trial['feedback_checks'], 2)
                if name == 'low_2':
                    self.assertEqual((trial['final_rows'], trial['closures'], trial['unknown_reviews']), (8, 5, 2))
                    self.assertFalse(trial['gates']['withdrawal'])
                    self.assertFalse(trial['verified'])

    def test_bilateral_rejections_remain_in_denominator(self):
        run = mechanical.run
        result = evidence.read(run.RESULT)
        batch = run.manifest()
        self.assertEqual(result['reference_sha256'], mechanical.ENTRY)
        self.assertEqual(result['batch_sha256'], run.parent.digest(batch))
        self.assertEqual(result['verifier_sha256'], evidence.sha(Path(mechanical.__file__)))
        for name, pin in mechanical.ENTRY.items():
            self.assertEqual(pin, evidence.sha(run.RESULT.parent/'reference'/name))
        rows = result['cases']
        self.assertEqual(run.summarize(rows, batch), dict(scheduled=4, qualified=2, target_met=False,
                         by_pair=dict(holdout_j=0, holdout_k=2)))
        changed = evidence.read(run.RESULT.with_name('public.json'))['results']
        self.assertEqual(set(changed), {r['name'] for r in rows if not r['released']})
        for row in rows:
            if row['name'] in changed:
                self.assertEqual(row['result_sha256'], changed[row['name']]['original'])
                self.assertEqual((row['phase'], row['closures']), ('preload', 0))
                self.assertLess(row['initial']['psm3']['transport_mm'], .160)
        with self.assertRaises(ValueError):
            run.summarize(rows[2:], batch)


if __name__ == '__main__':
    unittest.main()
