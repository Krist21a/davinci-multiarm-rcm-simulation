"""Offline regressions for the isolated wall observation experiment."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/sub) for sub in ('analysis', 'task', 'vision')]
import phase3_wall_screen as screen
import phase3_wall_screen_v2 as split
import phase3_wall_diagnosis as diagnostic
from phase3_wall_screen import base, controls, reader

EVIDENCE = ROOT/'validation/task/phase3_wall_screen_v1'


class SupportedGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = {mask: (faces, states) for mask, faces, states in controls.controls()}

    def test_supported_controls_include_under_and_overcut(self):
        self.assertEqual(len(self.table), 49)
        self.assertEqual(self.table[0][1], ['INTACT']*5)
        self.assertEqual(self.table[15][1], ['OPEN']*2+['INTACT']*3)
        self.assertEqual(self.table[31][1], ['OPEN']*2+['PARTIAL']+['INTACT']*2)
        self.assertEqual(self.table[63][1], ['OPEN']*3+['INTACT']*2)
        self.assertEqual(self.table[127][1], ['OPEN']*3+['PARTIAL', 'INTACT'])
        self.assertNotIn(2, self.table)  # first diagonal lost but unsupported leading spring left

    def test_mixed_wall_does_not_cover_a_surviving_triangle(self):
        def walls(mask):
            surface = controls.surface(self.table[mask][0])
            return {tuple(sorted(edge)) for edge in controls.boundaries(list(surface))}
        self.assertNotIn((59, 84), walls(0))
        self.assertIn((59, 84), walls(31))
        self.assertNotIn((59, 84), walls(63))
        self.assertIn((83, 84), walls(63))
        self.assertNotIn((83, 84), walls(127))
        self.assertNotIn((7, 31), walls(63))

    def test_depth_buffer_is_perspective_correct_and_order_independent(self):
        uv = np.array([[0., 0.], [4., 0.], [0., 4.]])
        origin = np.array([1279., 959.])
        def triangle(z):
            xy = (controls.rays.SIZE*.5-.5-origin-uv)*z[:, None]/controls.rays.FOCAL
            return np.column_stack((xy, z))
        front = triangle(np.array([.02, .04, .08]))
        behind = triangle(np.full(3, .2))
        for order in ((front, behind), (behind, front)):
            depth, rgb = np.ones((5, 5)), np.zeros((5, 5, 3), np.uint8)
            for tri in order:
                controls.raster(rgb, depth, tri, reader.RIM if tri is front else reader.SKIN, origin)
            self.assertAlmostEqual(depth[1, 1], 1/(.5/.02+.25/.04+.25/.08))
            np.testing.assert_array_equal(rgb[1, 1], reader.RIM)
            self.assertEqual(depth[4, 4], 1.)


class OpticalControls(unittest.TestCase):
    def test_one_connected_region_must_reach_both_shores(self):
        mask = np.zeros((8, 16), bool)
        mask[1:7, 2:14] = True
        left, right, core = (np.zeros_like(mask) for _ in range(3))
        left[2, 1], right[2, 14], core[3, 5] = True, True, True
        np.testing.assert_array_equal(reader.spanning(mask, core, left, right), mask)
        self.assertFalse(reader.spanning(mask, core & False, left, right).any())
        mask[:, 8] = False
        self.assertFalse(reader.spanning(mask, core, left, right).any())

    def test_plane_requires_independent_pixels(self):
        y, x = np.indices((16, 18))
        z = 1/(12+.02*x-.01*y)
        mask = (x < 3) | (x > 13)
        plane, error = reader.plane(z, mask, ~mask)
        self.assertLess(error, 1e-9)
        np.testing.assert_allclose(plane[~mask], z[~mask], atol=1e-12)
        self.assertEqual(reader.plane(z, y == 1, ~mask), (None, None))

    def test_missing_or_invalid_banks_never_pass(self):
        rgb = np.zeros((32, 32, 3), np.uint8)
        for z in (np.full((32, 32), .1), np.full((32, 32), np.nan)):
            result = reader.measure(rgb, z, .3)
            self.assertFalse(result['candidate'])
            self.assertEqual(result['states'], ['UNKNOWN']*5)
        with self.assertRaises(ValueError):
            reader.measure(rgb.astype(float), z, .3)


class LocalReference(unittest.TestCase):
    def test_fit_rejects_bad_held_out_depth_and_small_samples(self):
        y, x = np.indices((16, 18))
        z = 1/(12+.02*x-.01*y)
        even = (x+y) % 2 == 0
        mask = x < 5
        good, model = diagnostic.fit(z, mask, even, ~mask)
        self.assertTrue(good['passed'])
        np.testing.assert_allclose(model[~mask], z[~mask], atol=1e-12)
        z[~even] += .0002
        bad, model = diagnostic.fit(z, mask, even, ~mask)
        self.assertAlmostEqual(bad['error_p95_mm'], .2)
        self.assertIsNone(model)
        self.assertIsNone(diagnostic.fit(z, x == 0, even, ~mask)[1])

    def test_deeper_reference_requires_both_shores(self):
        _, x = np.indices((16, 20))
        owner = np.zeros(x.shape, int)
        z = np.where(x < 10, .05, .051)
        banks = [[x < 4], [x >= 16]]
        (plane, error), _ = split.local(z, banks, owner, 0)
        self.assertLess(error, 1e-9)
        np.testing.assert_allclose(plane, .051)
        banks[1][0][:] = False
        self.assertEqual(split.local(z, banks, owner, 0)[0], (None, None))

    def test_boundary_is_not_excluded_from_depth_gate(self):
        diff = diagnostic.residuals(np.array([.003]*80+[.18]*20))
        self.assertAlmostEqual(diff['signed_median_mm'], .003)
        self.assertGreater(diff['abs_p95_mm'], .05)
        self.assertIsNone(diagnostic.residuals(np.array([]))['abs_p95_mm'])

    def test_diagnosis_does_not_override_failed_screen(self):
        self.assertEqual(diagnostic.registration(), base.load(split.PRIOR/'registration.json'))
        doc = base.load(split.PRIOR/'summary.json')
        self.assertFalse(doc['controller_authorized'])
        for case in doc['cases']:
            self.assertGreater(case['wall_depth']['all_matched']['abs_p95_mm'], .05)
            self.assertLess(case['wall_depth']['interior']['abs_p95_mm'], .05)
            for stage in ('before', 'after'):
                rows = case[stage]
                self.assertTrue(all(m['passed'] for r in rows for m in r['inward']))
                self.assertFalse(any(r['common']['passed'] for r in rows[:3]))
                self.assertEqual([r['cue']['bilateral'] > 0 for r in rows],
                                 [stage == 'after']*3+[False]*2)


class ScreenEvidence(unittest.TestCase):
    def test_both_runs_keep_every_supported_control_and_failed_fidelity(self):
        expected = {mask: states for mask, _, states in controls.controls()}
        for stage, module in [('phase3_wall_screen_v1', screen), ('phase3_wall_screen_v2', split)]:
            path = EVIDENCE.with_name(stage)
            doc = base.load(path/'summary.json')
            self.assertEqual(module.registration(), base.load(path/'registration.json'))
            self.assertEqual(doc['registration_sha256'], base.sha256(path/'registration.json'))
            self.assertEqual((doc['supported'], doc['excluded']), (49, 79))
            self.assertFalse(doc['passed'] or doc['controller_authorized'])
            self.assertEqual([r['name'] for r in doc['cases']], ['nominal', 'fresh_h_plus'])
            for case in doc['cases']:
                samples = path/(case['name']+'.json')
                self.assertEqual(case['samples_sha256'], base.sha256(samples))
                items = base.load(samples)
                self.assertEqual(len(items), len(expected))
                self.assertEqual({s['mask']: s['expected'] for s in items}, expected)
                self.assertFalse(case['passed'] or case['gates']['fidelity'])
                self.assertFalse(case['fidelity']['wall']['passed'])
                self.assertTrue(case['fidelity']['face']['passed'])
                self.assertEqual(case['original'], [['UNCUT', 0], ['UNKNOWN', None]])
                self.assertEqual([s['mask'] for s in items if s['candidate']], case['accepted_masks'])
                if module is split:
                    self.assertEqual(case['accepted_masks'], [63])
                    self.assertTrue(all(s['expected'] == s['states'] for s in items))
                    self.assertTrue(case['after']['candidate'])
                    self.assertFalse(case['before']['candidate'])
                    self.assertEqual(len(case['ablations']), 3)
                    for row in case['ablations'].values():
                        self.assertFalse(row['candidate'])
                        self.assertEqual(row['states'][2], 'UNKNOWN')
                else:
                    self.assertEqual(case['accepted_masks'], [])
                    self.assertFalse(case['gates']['observed'])


if __name__ == '__main__':
    unittest.main()
