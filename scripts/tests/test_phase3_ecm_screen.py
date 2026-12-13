"""Git-only regression for passive observation, camera limits and the marker calibration."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'vision', 'analysis')]
import run_phase3_ecm_screen as run
import verify_phase3_ecm_screen as screen
import phase3_marker_layout as layout
import run_phase3_marker_preview as preview
import run_phase3_marker_first_cut as cut
import verify_phase3_marker_first_cut as check_cut
import phase3_first_review as diagnosis
import phase3_review_rays as rays
from run_phase3_ecm_screen import base, live


class CameraScreen(unittest.TestCase):
    def test_rcm_geometry_and_limits(self):
        rig = run.rig()
        home = np.asarray(base.load(run.PLAN)['camera_frame_world'])
        self.assertEqual(base.sha256(run.RIG), base.load(run.SPEC)['rig_sha256'])
        for target in base.load(layout.SCREEN)['targets']:
            m = run.pose(target, rig, home)
            np.testing.assert_allclose(m[:, :3].T@m[:, :3], np.eye(3), atol=1e-8)
            self.assertAlmostEqual(np.linalg.norm(m[:, 3]-rig['rcm_world']),
                                   abs(rig['rcm_distance_home']-target[2]+rig['insertion_home']))
        for outside in ([6.01, 0, .08], [0, -6.01, .08], [0, 0, .0699], [0, 0, .0901]):
            with self.assertRaises(ValueError):
                run.pose(outside, rig, home)

    def test_screen_records_all_failures(self):
        doc = base.load(layout.SCREEN)
        self.assertEqual(base.sha256(Path(screen.__file__)), doc['verifier_sha256'])
        self.assertEqual(len({tuple(t) for t in doc['targets']}), 28)
        self.assertEqual(screen.choose([dict(target=t) for t in doc['targets']], doc['cases']),
                         dict(visible=[], eligible=[], selected=None))
        for case in doc['cases']:
            self.assertEqual(case['closures'], 0)
            self.assertTrue(case['unchanged_primary'])
            for stage in ('closed', 'open'):
                self.assertEqual(len(case['views'][stage]), 28)
            self.assertFalse(any(m['proximal_px'] or m['passed'] for m in case['views']['open']))
            self.assertFalse(case['obstruction']['consistent'])

    def test_ranking_requires_both_open_guards(self):
        poses = [dict(target=t) for t in ([0, 0, .08], [3, 0, .08], [6, 0, .08])]
        obs = [dict(visible=True, passed=True, room_mm=x) for x in (.1, .1, .2)]
        cases = [dict(name=n, views=dict(closed=deepcopy(obs), open=deepcopy(obs))) for n in
                 ('nominal', 'fresh_h_plus')]
        self.assertEqual(screen.choose(poses, cases)['eligible'], [2, 1, 0])
        cases[1]['views']['open'][2]['passed'] = False
        self.assertEqual(screen.choose(poses, cases)['selected'], 1)
        cases[0]['views']['closed'][1]['visible'] = False
        self.assertEqual(screen.choose(poses, cases)['eligible'], [0])
        with self.assertRaises(ValueError):
            screen.choose(poses, cases[:1])

    def test_ray_is_forward_and_nearest(self):
        vertices = np.array([[-1., -1., 2.], [1., -1., 2.], [0., 1., 2.]])
        xyz = np.vstack((vertices, vertices*2, -vertices))
        faces = np.array([[3, 4, 5], [2, 1, 0], [6, 7, 8]])
        self.assertEqual(screen.first_hit(np.zeros(3), np.array([0, 0, 1]), xyz, faces), 2.)
        self.assertIsNone(screen.first_hit(np.zeros(3), np.array([1, 0, 0]), xyz, faces))

    def test_layout_is_bounded_and_uses_the_whole_set(self):
        doc = base.load(preview.LAYOUT/'summary.json')
        spec = base.load(layout.SPEC)
        self.assertEqual(base.sha256(layout.SCREEN), spec['screen_sha256'])
        self.assertEqual(doc['registration_sha256'], base.sha256(preview.LAYOUT/'registration.json'))
        points = layout.candidates(spec)
        self.assertEqual(len(points), doc['tested'])
        self.assertEqual(len(doc['eligible']), 50)
        row = doc['selected']
        self.assertIn(row['index'], doc['eligible'])
        np.testing.assert_allclose(points[row['index']], row['center_m'], rtol=0, atol=1.e-15)
        self.assertEqual(len(row['samples']), 8)
        self.assertGreaterEqual(row['area_mm2'], layout.area(np.asarray(layout.colors.MARKER_PROX_OFF)))
        self.assertTrue(all(x['pixels'] >= 6 and x['fraction'] >= .5 and x['gap_px'] >= 1
                            for x in row['samples']))
        self.assertIsNone(layout.select([]))

    def test_calibration_restores_original_on_failure(self):
        original = preview.first.visual.reader_for
        world = preview.first.JointWorld
        mount = base.load(preview.LAYOUT/'summary.json')['selected']['center_m']
        with self.assertRaisesRegex(RuntimeError, 'stop'):
            with preview.calibration(mount):
                reader = preview.first.visual.reader_for(screen.camera.model(), 914., .3)
                np.testing.assert_array_equal(reader.marker_offsets[1], mount)
                for i in (0, 2):
                    np.testing.assert_array_equal(reader.marker_offsets[i], layout.colors.MARKER_OFFS[i])
                self.assertEqual(reader.marker_radius, layout.colors.MARKER_RADIUS)
                raise RuntimeError('stop')
        self.assertIs(preview.first.visual.reader_for, original)
        self.assertIs(preview.first.JointWorld, world)
        with self.assertRaises(ValueError):
            with preview.calibration([.007, -.024, 0.]):
                self.fail('out-of-envelope mount accepted')

    def test_both_observation_modes_refuse_closure(self):
        with patch.object(live.Port, 'verb') as send:
            for port in (run.Port, preview.NoClosure):
                with self.assertRaises(ValueError):
                    port.verb(Mock(closures=0), 0.)
            send.assert_not_called()

    def test_mismatched_rehearsal_blocks_command(self):
        data = dict(slot='nominal', moves=[1, 2, 3], captures={k: dict(sha256=k) for k in cut.preview.STEPS},
                    fresh=dict(room_mm=.1, blade_deg=4.9))
        reference = dict(name='nominal', frames={k: k for k in cut.preview.STEPS},
                         moves_sha256=preview.optics.digest(data['moves']))
        cut.match(data, reference)
        for change in (dict(moves=[1, 2, 4]), dict(slot='fresh_h_plus'), dict(captures={}),
                       dict(fresh=dict(room_mm=-.001, blade_deg=4.)), dict(fresh=dict(room_mm=.01, blade_deg=5.1))):
            with self.assertRaises(ValueError):
                cut.match(dict(data, **change), reference)
        for r in cut.references()['cases']:
            self.assertTrue(r['preview_qualified'] and r['stopped'] and not r['closures'])
            self.assertTrue(r['views']['open']['marker'] and r['views']['open']['protected'])

    def test_damaged_neighbors_and_partial_overrun_fail(self):
        table = [[k, k+d, 0] for k in (11, 35, 59) for d in (1, 25)]
        self.assertTrue(check_cut.exact_edges(table))
        self.assertFalse(check_cut.exact_edges(table[:-1]))
        for edge in ([10, 11, 0], [83, 84, 0], [11, 12, 0]):
            self.assertFalse(check_cut.exact_edges(table+[edge]))


class FirstReview(unittest.TestCase):
    def test_only_primary_three_row_receipt_at_entrance_counts(self):
        moves = [dict(q=[q], closed=True) for q in (1, 2, 3, 2, 1)]
        captures = {k: {} for k in cut.preview.STEPS}
        captures['006_review'] = dict(moves=5, closures=1)
        receipt = dict(prior=0, verdict='BELOW', prefix=3, alternate=False)
        sample = dict(moves=moves, captures=captures, closed=True, ready=False, closures=1,
                      state='READ', q=[1], entrance_q=[1], receipts={'006_review': receipt})
        self.assertTrue(check_cut.stopped_at_receipt(sample))
        for change in (dict(alternate=True), dict(verdict='UNKNOWN', prefix=None), dict(prefix=2)):
            self.assertFalse(check_cut.stopped_at_receipt(
                dict(sample, receipts={'006_review': dict(receipt, **change)})))
        for change in (dict(closures=2), dict(q=[2]), dict(ready=True), dict(closed=False)):
            self.assertFalse(check_cut.stopped_at_receipt(dict(sample, **change)))
        moves[3]['q'] = [3]
        self.assertFalse(check_cut.stopped_at_receipt(sample))

    def test_six_exact_edges_do_not_substitute_for_vision(self):
        doc = base.load(diagnosis.PRIOR)
        self.assertEqual((doc['scheduled'], doc['verified'], len(doc['cases'])), (2, 0, 2))
        for case in doc['cases']:
            self.assertEqual(case['gates'], dict(optical=True, matched=True, native_replay=True,
                                                 six_only=True, primary=False, support=True))
            self.assertEqual(case['closures'], 1)
            self.assertEqual(case['progress'], [0, None])
            self.assertEqual(case['final']['prefix_rows'], 3)
            self.assertEqual(case['final']['newly_dead_edges'], 6)
            self.assertEqual(case['support']['steps'], 294)
            self.assertGreaterEqual(min(case['support']['min_deep_nodes'].values()), 2)
            self.assertGreaterEqual(min(case['support']['min_deepest_mm'].values()), 2.5)
            self.assertFalse(case['verified'])

    def test_projection_handles_winding_and_degenerate_faces(self):
        tri = np.array([[0., 0.], [1., 0.], [0., 1.]])
        pixels = np.array([[.25, .25], [.5, .5], [.6, .6], [-.1, .2]])
        for corners in (tri, tri[::-1]):
            np.testing.assert_array_equal(rays.inside(pixels, corners), [True, True, False, False])
        self.assertFalse(rays.inside(pixels, tri[[0, 0, 1]]).any())

    def test_frozen_readers_and_discrete_visibility_screen(self):
        for module in (diagnosis, rays):
            path = ROOT/'validation'/'task'/module.SPEC.stem
            doc = base.load(path/'summary.json')
            self.assertEqual(doc['registration_sha256'], base.sha256(path/'registration.json'))
            registration = base.load(path/'registration.json')
            self.assertEqual(registration['plan'], base.load(module.SPEC))
            source = Path(module.__file__)
            self.assertEqual(registration['sources'][source.name], base.sha256(source))
            self.assertEqual(registration['sources'][module.SPEC.name], base.sha256(module.SPEC))
        # Both inputs are named summary.json. Bind each by its own protocol field.
        self.assertEqual(base.load(rays.SPEC)['review_sha256'], base.sha256(rays.PRIOR))
        self.assertEqual(base.load(diagnosis.SPEC)['first_cut_sha256'], base.sha256(diagnosis.PRIOR))
        self.assertEqual(base.load(diagnosis.PRIOR)['verifier_sha256'], base.sha256(Path(check_cut.__file__)))
        cases = base.load(rays.PRIOR)['cases']
        self.assertEqual(len(cases), 2)
        for case in cases:
            rows = case['rows']
            self.assertEqual([r['status'] for r in rows], ['UNKNOWN']*3+['INTACT']*2)
            self.assertEqual(rows[2]['deep'], 0)
            self.assertFalse(any(r['through'] for r in rows[:3]))
        grid = base.load(ROOT/'validation'/'task'/'phase3_review_rays_v1'/'summary.json')
        self.assertEqual(len({tuple(c['target']) for c in grid['cases']}), 126)
        self.assertEqual((grid['full_bank'], grid['nonempty']), (52, 0))
        self.assertEqual([c['pixels'] for c in grid['cases'] if None not in c['pixels']], [[0, 0]]*52)
        self.assertEqual(grid['reference']['pixels'], [0, 0])
        self.assertIsNone(grid['best'])


if __name__ == '__main__':
    unittest.main()
