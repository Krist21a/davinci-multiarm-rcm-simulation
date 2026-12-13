"""Controlled entrance observations must not actuate the cutter or hide inadequate coverage."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'analysis', 'vision')]
import run_phase3_entrance_wall as run
import verify_phase3_entrance_wall as audit
import verify_phase3_entrance_partial as partial
import compare_phase3_entrance_pose as comparison
import measure_phase3_entrance_pixels as delta
from run_phase3_entrance_wall import base

PRIMARY = ROOT/'validation/task/phase3_entrance_wall_v1/summary.json'
SUPPLEMENT = ROOT/'validation/task/phase3_entrance_partial_v1/summary.json'


def jaw():
    # Extra rings near the base. The sparse tip must stay at the negative longitudinal end.
    rings = [0, .001, .005, .012, .013, .014, .015]
    return np.array([(x, y, z) for x in rings for y in (-.001, .001) for z in (-.0004, .0004)])


class EntranceBoundary(unittest.TestCase):
    def test_unchanged_one_to_one_alignment_only(self):
        port = object.__new__(run.EntrancePort)
        port.report = dict(moves=[], receipts={})
        port.closed = port.ready = port.stationary = lambda: True
        port.optics = SimpleNamespace(phase='002_review')
        port.alt = False
        port.closures = 0
        with patch.object(run.live.Port, 'move', return_value=True) as command:
            self.assertTrue(port.move([1]))
            port.report['moves'].append(dict(q=[1]))
            with self.assertRaises(ValueError):
                port.move([2])
            command.assert_called_once_with([1])
        for verb in ('open', 'close'):
            with self.assertRaises(ValueError):
                port.verb(verb)
        with self.assertRaises(run.AtEntrance):
            port.log_receipt(None, 'UNCUT', 0)
        with self.assertRaises(ValueError):
            port.log_receipt(None, 'UNKNOWN', None)
        port.alt = True
        with self.assertRaises(ValueError):
            port.log_receipt(None, 'UNCUT', 0)

    def test_mesh_is_rigid_and_tip_ray_registered(self):
        spec = base.load(run.SPEC)
        src = jaw()
        def norm(a):
            return np.linalg.norm(a[:, None, :]-a[None, :, :], axis=-1)

        for name, uv in spec['views'].items():
            placed = run.camera_vertices(src, spec, name)
            np.testing.assert_allclose(norm(placed), norm(src), rtol=0, atol=1e-12)
            anchor = (placed.min(0)+placed.max(0))/2
            if name == 'tip':
                anchor = placed[4:8].mean(axis=0)
                self.assertAlmostEqual(anchor[0]-placed[:, 0].min(), .001)
            pixels = [1279.5, 959.5]-anchor[:2]*(1280/np.tan(np.deg2rad(10)))/anchor[2]
            np.testing.assert_allclose(pixels, uv, rtol=0, atol=1e-8)
            self.assertAlmostEqual(anchor[2], spec['distance_m'])
        with self.assertRaises(ValueError):
            run.camera_vertices(src*2, spec, 'tip')

    def test_replica_removed_even_on_failed_capture(self):
        sim = Mock()
        sim.createMeshShape.return_value = 17
        sim.getObjectInt32Param.side_effect = [1, 0]
        w = SimpleNamespace(sim=sim, camera=lambda: (np.eye(3), np.zeros(3)))
        with self.assertRaisesRegex(RuntimeError, 'sensor'):
            with run.foreground(w, base.load(run.SPEC), 'across', jaw(), [0, 1, 2]):
                raise RuntimeError('sensor')
        sim.removeObjects.assert_called_once_with([17])
        sim.step.assert_not_called()

    def test_coverage_requires_area_and_contiguous_core_on_decisive_strip(self):
        region = np.zeros((24, 22), bool)
        region[:20, :20] = True
        delta = np.ones_like(region)
        delta[:20, :20] = False
        self.assertEqual(audit.visibility(delta, region, 'tip')['covered_px'], 0)
        delta[:4, :10] = True
        self.assertTrue(audit.visibility(delta, region, 'tip')['met'])
        self.assertFalse(audit.visibility(delta, region, 'across')['met'])
        delta[:10, :20] = True
        self.assertTrue(audit.visibility(delta, region, 'across')['met'])
        delta[:20, :20] = np.indices((20, 20)).sum(0) % 2
        result = audit.visibility(delta, region, 'tip')
        self.assertEqual((result['fraction'], result['core_px'], result['met']), (.50, 0, False))

    def test_missing_evidence_and_bad_occlusion_are_counted(self):
        clear = dict(candidate=True, passed=False)
        covered = dict(candidate=True, passed=False, visibility=dict(met=False))
        views = dict(clear=clear, tip=covered, across=covered, away=clear)
        failed = dict(mask=31, acquired=True, uncut=True, restored=False, views=views, passed=False)
        result = audit.totals([failed]+[dict(acquired=False, passed=False)]*14)
        self.assertEqual((result['scheduled'], result['acquired'], result['false_accepts']), (15, 1, 1))
        self.assertEqual((result['covered'], result['accepted_blocked'], result['verified']), (0, 2, 0))
        self.assertFalse(result['passed'])

    def test_uncovered_pixels_must_preserve_both_channels_and_form_a_patch(self):
        original = np.zeros((6, 6, 3), np.uint8)
        depth = np.ones((6, 6))
        region = np.ones((6, 6), bool)
        self.assertEqual(partial.visible_core(original, depth, original, depth, region), 9)
        bad_rgb, bad_z = original.copy(), depth.copy()
        bad_rgb[2, 2, 0] = 1
        bad_z[2, 2] += 1e-8
        for rgb, z in ((bad_rgb, depth), (original, bad_z)):
            self.assertEqual(partial.visible_core(original, depth, rgb, z, region), 0)

    def test_centered_and_shifted_tip_differ_only_in_lateral_position(self):
        plan, parent = base.load(partial.run.SPEC), base.load(run.SPEC)
        new = dict(parent, views=plan['views'])
        before, after = (run.camera_vertices(jaw(), spec, 'tip') for spec in (parent, new))
        np.testing.assert_array_equal(before[:, 1:], after[:, 1:])
        dx = 70*parent['distance_m']*np.tan(np.deg2rad(10))/1280
        np.testing.assert_allclose(after[:, 0]-before[:, 0], dx, atol=1e-12, rtol=0)

    def test_failed_coverage_or_pairing_overrides_tip_refusal(self):
        ref = dict(name='ref', mask=63, source='source', acquired=True)
        for matched, covered in [(True, False), (False, True)]:
            with patch.object(audit, 'score', return_value=dict(ref, passed=True)), \
                    patch.object(partial, 'inspect_pair', return_value=dict(matched=matched, partial=covered)):
                row = partial.score(((Path('.'),), Path('.'), ref, {}))
                self.assertFalse(row['passed'])

    def test_tcp_rotation_is_not_a_translation(self):
        x = np.zeros((294, 2, 3, 4))
        x[..., :3] = np.eye(3)
        y = x.copy()
        y[0, 0, :, :3] = np.diag([-1., -1., 1.])
        y[22, 1, :, 3] = [.003, .004, 0.]
        r = comparison.compare_motion(x, y)
        self.assertFalse(r['equal'])
        self.assertEqual(r['rotation_changed_steps'], 1)
        self.assertEqual(r['first_different_step'], 23)
        self.assertAlmostEqual(r['max_mm'], 5.)
        with self.assertRaises(ValueError):
            comparison.compare_motion(x[:-1], y[:-1])


class ArchivedControls(unittest.TestCase):
    def test_actual_bites_match_the_five_strips_but_not_the_full_frame(self):
        doc = base.load(delta.SUMMARY)
        pixels = base.load(delta.SUMMARY.with_name('pixels.json'))
        self.assertFalse(doc['controller_authorized'] or pixels['controller_authorized'])
        self.assertEqual(pixels['comparison_sha256'], base.sha256(delta.SUMMARY))
        self.assertEqual(pixels['script_sha256'], base.sha256(Path(delta.__file__)))
        plan = delta.SUMMARY.with_name('registration.json')
        self.assertEqual(base.sha256(plan), doc['registration_sha256'])
        registered = base.load(plan)
        self.assertEqual(registered['adapter_sha256'], base.sha256(Path(comparison.__file__)))
        self.assertEqual(registered['script_sha256'], base.sha256(Path(comparison.previous.__file__)))
        self.assertEqual(registered['shadow_sha256'], base.sha256(run.SHADOW))
        self.assertEqual(registered['entrance_sha256'], base.sha256(PRIMARY))
        self.assertEqual([p['control'] for p in registered['pairs']],
                         [r for r in base.load(PRIMARY)['cases'] if r['mask'] == 63])
        self.assertEqual(len(doc['cases']), 5)
        for pose, pixel in zip(doc['cases'], pixels['cases'], strict=True):
            self.assertEqual(pose['source'], pixel['source'])
            self.assertTrue(pose['compared'] and pose['tcp']['equal'])
            self.assertEqual(pose['nodes']['changed_steps'], 0)
            self.assertGreater(pixel['strips']['pixels'], 0)
            for field in ('depth', 'rgb'):
                self.assertEqual(pixel['strips'][field], 0)
                self.assertEqual(pixel['full'][field], pose['changed_'+field+'_px'])
                self.assertGreater(pixel['full'][field], 0)

    def test_paired_provenance_and_complete_schedule(self):
        native = base.load(run.fixture.SPEC)
        primary, supplement = base.load(PRIMARY), base.load(SUPPLEMENT)
        self.assertEqual(supplement['parent_sha256'], base.sha256(PRIMARY))
        self.assertEqual(supplement['protocol']['parent_registration_sha256'], primary['registration_sha256'])
        self.assertEqual(primary['protocol']['shadow_sha256'], base.sha256(run.SHADOW))
        expected = [(source, mask) for source in native['preloads'] for mask in (31, 63, 127)]
        for doc, spec, total in ((primary, run.SPEC, audit.totals), (supplement, partial.run.SPEC, partial.totals)):
            self.assertFalse(doc['controller_authorized'])
            self.assertEqual(doc['protocol'], base.load(spec))
            self.assertEqual([(row['source'], row['mask']) for row in doc['cases']], expected)
            for path, digest in doc['sources'].items():
                self.assertEqual(base.sha256(ROOT/path), digest)
            for field, value in total(doc['cases']).items():
                self.assertEqual(value, doc[field])

    def test_clean_grasp_and_structural_labels(self):
        for row in base.load(PRIMARY)['cases']:
            expected = ['OPEN']*(row['mask'].bit_count()//2)
            if row['mask'] != 63:
                expected.append('PARTIAL')
            expected.extend(['INTACT']*(5-len(expected)))
            self.assertEqual(row['expected'], expected)
            self.assertEqual(row['support']['steps'], 294)
            self.assertGreaterEqual(min(row['support']['min_deep_nodes'].values()), 2)
            self.assertGreaterEqual(min(row['support']['retained'].values()), 3)
            self.assertTrue(row['restored'] and row['uncut'])
            for key in ('clear', 'away'):
                view = row['views'][key]
                self.assertEqual(view['states'], expected)
                self.assertEqual(view['candidate'], row['mask'] == 63)
            self.assertTrue(row['views']['away']['unchanged'])

    def test_centered_and_partial_coverage_are_distinct(self):
        primary = base.load(PRIMARY)
        supplement = base.load(SUPPLEMENT)
        for row, extra in zip(primary['cases'], supplement['cases'], strict=True):
            self.assertEqual(row['result_sha256'], extra['parent_result_sha256'])
            self.assertEqual(row['views']['clear']['sha256'], extra['views']['clear']['sha256'])
            for view in (row['views']['tip'], row['views']['across'], extra['views']['tip']):
                self.assertFalse(view['candidate'])
                self.assertTrue(view['visibility']['met'])
                self.assertGreater(view['visibility']['core_px'], 0)
            self.assertTrue(extra['matched'] and extra['partial'] and extra['restored'])
            self.assertGreater(extra['visible_core_px'], 0)
            self.assertTrue(.10 <= extra['views']['tip']['visibility']['fraction'] <= .90)


if __name__ == '__main__':
    unittest.main()
