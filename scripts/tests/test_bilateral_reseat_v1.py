"""Budget, perception, reclosure and approach tests for the pre-probe reseat."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis')]
import bilateral_reseat_policy as policy
import run_bilateral_reseat_v1 as run
import verify_bilateral_reseat_v1 as audit
import verify_bilateral_reseat_transfer_v1 as transfer


class Decision(unittest.TestCase):
    def test_two_distinct_opposing_points_on_both_sides(self):
        both = dict(psm1=[147, 171], psm3=[187, 211])
        self.assertFalse(policy.needs_reseat(both, False))
        self.assertFalse(policy.needs_reseat(both, True))
        self.assertTrue(policy.needs_reseat(dict(both, psm1=[171]), False))
        for changed, used in [(dict(psm1=[171]), True), (dict(psm3=[187]), False),
                              (dict(psm1=[171], psm3=[187]), False), (dict(psm1=[171, 171]), False)]:
            with self.assertRaises(ValueError):
                policy.needs_reseat(dict(both, **changed), used)

    def test_depth_alone_does_not_establish_a_grasp(self):
        nodes = np.zeros((14, 24, 3))
        nodes[:, :, 0] = np.arange(24)*.001
        nodes[:, :, 1] = np.arange(14)[:, None]*.001
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'closure.npz'
            np.savez(path, nodes=nodes.reshape(-1, 3), u=np.eye(3)[0], v=np.eye(3)[1])
            def point(i):
                return dict(node=i, lower=-.0002, upper=.0002, local_xyz=[0., 0., 0.])
            contacts = dict(psm1=[point(i) for i in (24, 25, 27)],
                            psm3=[point(i) for i in (43, 44, 45)])
            ids = policy.deep_ids(path, contacts, .0006)
            self.assertTrue(policy.needs_reseat(ids, False))
            contacts['psm1'].append(point(28))
            self.assertFalse(policy.needs_reseat(policy.deep_ids(path, contacts, .0006), True))
            contacts['psm1'][-1]['upper'] = 0.
            with self.assertRaises(ValueError):
                policy.deep_ids(path, contacts, .0006)

    def test_translation_projection_and_missing_face(self):
        nodes = np.zeros((14, 24, 3))
        nodes[:, :, 0] = np.arange(24)*.001
        nodes[:, :, 1] = np.arange(14)[:, None]*.001
        mesh = dict(nodes=nodes.reshape(-1, 3), u=np.eye(3)[0], v=np.eye(3)[1],
                    tcp=np.column_stack((np.eye(3)[:, [0, 2, 1]]*[1., 1., -1.], np.zeros(3))))
        for side, key in zip((1, -1), policy.geometry.FACES):
            mesh[key] = np.array([[x, y, side*.20] for x, y in
                                  [(3.15, 1.5), (3.45, 1.5), (3.45, 3.5), (3.15, 3.5)]])*.001
            mesh[key+'_faces'] = np.array([[0, 1, 2], [0, 2, 3]])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'entry.npz'
            np.savez(path, **mesh)
            cfg = dict(depth_mm=3.5, shift_mm=1.275)
            plan = policy.correction(path, cfg, .000625, .70)
            self.assertAlmostEqual(np.linalg.norm(plan['delta_mm']), .325)
            self.assertEqual(plan['projected_ids'], [51, 75])
            ids = audit.project(path, np.asarray(plan['delta_mm']), .000625)
            self.assertEqual(ids, plan['projected_ids'])
            with self.assertRaises(ValueError):
                policy.correction(path, cfg, .000625, .31)
            with self.assertRaises(ValueError):
                policy.correction(path, dict(depth_mm=3.2, shift_mm=1.4), .000625, .70)
            self.assertFalse(policy.correction(path, cfg, .00035, .70)['projected_ids'])
            mesh[policy.geometry.FACES[1]][:, 0] += .002
            np.savez(path, **mesh)
            self.assertFalse(policy.correction(path, cfg, .000625, .70)['projected_ids'])

    def test_previous_registration_and_denominators(self):
        batch = run.manifest()
        self.assertEqual(len(batch['cases']), 32)
        earlier = run.previous.manifest()
        for name, slot in earlier['cases'].items():
            self.assertEqual(slot, batch['cases'][name])
        changed = {name for name, p in earlier['placements'].items() if batch['placements'][name] != p}
        self.assertEqual(changed, {f't50_f{f}_d360_{s}' for f in (40, 90) for s in ('plus', 'minus')})
        for name in batch['cases']:
            grip, _ = run.parent.settings(batch, name)
            audit.check_offset(dict(grip=grip, placement=batch['placements'][name]))
            with self.assertRaises(ValueError):
                audit.check_offset(dict(grip=grip, placement=dict(offset_mm=.4)))

    def test_worker_restores_original_implementations(self):
        from unittest.mock import patch
        cls, fn = run.parent.Trial, run.previous.endpoint
        with patch.object(run.parent, 'worker', side_effect=ValueError('abort')):
            with self.assertRaisesRegex(ValueError, 'abort'):
                run.worker(24780, [])
        self.assertIs(run.parent.Trial, cls)
        self.assertIs(run.previous.endpoint, fn)


class OpeningObservation(unittest.TestCase):
    def setUp(self):
        self.v = np.array([0., 1., 0.])
        self.points = np.zeros((4, 3))
        self.points[:, 0] = np.array([0., -.024, -.018, .056])*.001

    def test_lead_is_bounded_and_recomputed(self):
        p = self.points
        target, item = run.endpoint(*p[:3], self.v, 2.)
        self.assertTrue(item['lead'])
        self.assertLessEqual(np.linalg.norm(target), .0000125+1e-12)
        self.assertLessEqual(np.linalg.norm(target+.002*self.v), .002+1e-12)
        residual = float(np.linalg.norm(target-p[3])*1000)
        item.update(original_drift_mm=.056, tip_m=target.tolist(), residual_mm=residual, tip_error_mm=residual)
        self.assertTrue(np.allclose(audit.check_fourth(p, self.v, 2., item), target))
        for change in (dict(lead=False), dict(target_m=[0., 0., 0.]), dict(forecast_mm=.09),
                       dict(tip_m=[0., 0., 0.], tip_error_mm=.056), dict(original_drift_mm=.04)):
            with self.assertRaises(ValueError):
                audit.check_fourth(p, self.v, 2., dict(item, **change))
        p[3, 0] = .00008
        error = float(np.linalg.norm(target-p[3])*1000)
        with self.assertRaises(ValueError):
            audit.check_fourth(p, self.v, 2., dict(item, original_drift_mm=.08, residual_mm=error, tip_error_mm=error))

    def test_no_lead_on_small_motion_or_parent_decision(self):
        p = self.points
        for before, after in [(.03, .026), (.028, .01), (.012, .026), (.003, .002), (.038, .032)]:
            p[1:3, 0] = np.array([before, after])*.001
            previous = run.old_endpoint(*p[:3], self.v, 2.)
            current = run.endpoint(*p[:3], self.v, 2.)
            self.assertEqual(previous[1], current[1])
            self.assertTrue(np.array_equal(previous[0], current[0]))

    def test_opening_limit_not_relaxed(self):
        self.points[2, 0] = .000050
        with self.assertRaisesRegex(ValueError, 'stale before advance'):
            run.endpoint(*self.points[:3], self.v, 2.)


class Evidence(unittest.TestCase):
    def test_primary_denominators_and_results(self):
        report = audit.read(transfer.MAIN)
        batch = run.manifest()
        self.assertEqual(report['verifier_sha256'], audit.sha(Path(audit.__file__)))
        self.assertEqual(report['batch_sha256'], run.parent.digest(batch))
        rows = report['cases']
        counts = audit.summarize(rows, batch)
        for key, value in counts.items():
            self.assertEqual(report[key], value)
        self.assertEqual(counts['development']['both_pass'], 16)
        self.assertEqual(counts['development']['strict_both'], 12)
        self.assertEqual(counts['history']['reseated'], 2)
        self.assertEqual(counts['holdout']['both_pass'], 2)
        self.assertFalse(counts['targets']['holdout'])
        self.assertEqual(counts['lost_releases'], [])
        with self.assertRaises(ValueError):
            audit.summarize(rows[:-1], batch)
        stops = [r for r in rows if r['phase'] == 'align_9']
        self.assertEqual(len(stops), 2)
        for r in stops:
            self.assertGreaterEqual(r['stop']['after_open_mm'], .050)
            self.assertEqual(r['closures'], 3)
            self.assertFalse(r['released'])
        stops[0]['both_pass'] = True
        with self.assertRaises(ValueError):
            audit.summarize(rows, batch)

    def test_transfer_requires_reposition_and_two_reproductions(self):
        original = {r['name']: r for r in audit.read(transfer.MAIN)['cases']}
        extra = audit.read(transfer.MAIN.with_name('transfer.json'))
        self.assertEqual(extra['batch_sha256'], run.parent.digest(transfer.run.manifest()))
        self.assertEqual(extra['verifier_sha256'], audit.sha(Path(transfer.__file__)))
        self.assertEqual(extra['parent_sha256'], audit.sha(transfer.MAIN))
        rows = extra['cases']
        self.assertTrue(transfer.summarize(rows, original)['target_met'])
        for r in rows:
            if r['group'] == 'transfer':
                sequence = r['setup']
                self.assertEqual([a['kind'] for a in sequence['actions']], ['reseat', 'probe'])
                self.assertLess(sequence['probes'][0]['moved_mm']['psm3'], .04)
                self.assertGreaterEqual(sequence['probes'][1]['moved_mm']['psm3'], .04)
                sequence['reseated'] = False
        self.assertFalse(transfer.summarize(rows, original)['target_met'])
        rows[0]['support_sha256'] = 'altered'
        with self.assertRaises(ValueError):
            transfer.summarize(rows, original)


if __name__ == '__main__':
    unittest.main()
