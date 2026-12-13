"""Small, Git-only checks for the paired contact and marked-vision investigation."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/d) for d in ('task', 'vision', 'analysis')]
import verify_phase3_bilateral_vision as audit
import verify_phase3_first_closure as pilot
import phase3_guarded_stop as guard
from run_phase3_bilateral_vision import base, digest


def report(name):
    return base.load(ROOT/'validation/task'/name/'summary.json')


class JointScreen(unittest.TestCase):
    def assert_registration(self, doc):
        # The live lock also hashes old M5 sensor archives. This Git-only
        # check binds the source subset recorded at collection without opening
        # the data bundle or changing the live lock.
        index = base.load(ROOT/'validation/task/phase3_first_closure_v1/registrations.json')
        pin = index[doc['id']]
        self.assertEqual(doc['registration_sha256'], pin['registration_sha256'])
        for filename, expected in pin['sources'].items():
            paths = [ROOT/d/filename for d in ('scripts/task', 'config/task', 'src/tissue')]
            self.assertTrue(any(f.is_file() and base.sha256(f) == expected for f in paths), filename)

    def test_registered_versions_and_pair_denominators(self):
        for version in (1, 2, 3):
            doc = report('phase3_bilateral_vision_v'+str(version))
            self.assert_registration(doc)
            self.assertEqual(doc['verifier_sha256'], base.sha256(Path(audit.__file__)))
            self.assertEqual((doc['scheduled'], doc['verified'], doc['integration_verified']), (4, 0, False))
            a, b, c, d = doc['cases']
            self.assertEqual(doc['pairs'], [audit.compare(a, c), audit.compare(b, d)])
            for r in doc['cases']:
                self.assertTrue(r['marker'] and r['gates']['support'] and r['gates']['isolation'])
                self.assertEqual(r['chart'], version == 3)
                self.assertGreaterEqual(min(r['support']['retained'].values()), 3)
                self.assertGreaterEqual(min(r['support']['min_deep_nodes'].values()), 2)
                self.assertGreaterEqual(min(r['support']['min_deepest_mm'].values()), 2.5)
                self.assertEqual(r['closures'], int(version == 3))
                self.assertEqual(len(r['off_centre']), 7 if version == 3 else 0)
                self.assertEqual(r['support']['triggers'], 0)
                self.assertEqual(r['support']['saturated'], 5 if version == 3 else 0)

    def test_unmatched_and_untriggered_pairs_cannot_claim_benefit(self):
        a, _, b, _ = report('phase3_bilateral_vision_v3')['cases']
        self.assertEqual(audit.compare(a, b)['outcome'], 'tie')
        for key in ('preload_sha256', 'through_decision_sha256'):
            changed = deepcopy(b)
            changed['verified'] = True
            changed['support'][key] = '0'*64
            self.assertEqual(audit.compare(a, changed)['outcome'], 'unmatched')
        with self.assertRaises(ValueError):
            audit.compare(b, a)
        a['support']['triggers'] = 1
        with self.assertRaises(ValueError):
            audit.compare(a, b)

    def test_preload_is_bound_to_all_geometry(self):
        x, t, u, v = np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3)[0], np.eye(3)[1]
        original = digest(x, t, u, v, 2)
        x[2, 1] = 1.
        self.assertEqual(original, digest(x, t, u, v, 2))
        for a in (x, t, u, v):
            a.flat[1] += .1
            self.assertNotEqual(original, digest(x, t, u, v, 2))
            a.flat[1] -= .1
        with self.assertRaises(ValueError):
            digest(x, t, u, v, 4)

    def test_only_central_transverse_and_diagonal_are_permitted(self):
        self.assertEqual(audit.off_centre([11, 12, 0, 36, 11, 0, 10, 11, 1]), [])
        self.assertEqual(audit.off_centre([11, 35, 0, 11, 10, 0, 11, 34, 0]), [[11, 35], [10, 11], [11, 34]])

    def test_scoring_cannot_be_used_as_work_pose(self):
        d = dict(truth_at_handoff=dict(retractor_planning=dict(nodes=1), scoring=dict(nodes=8)),
                 truth_at_stop=dict(retractor_planning=dict(nodes=1), scoring=dict(nodes=12, tcp=4)))
        self.assertTrue(audit.isolated(d, 4, 0))
        d['truth_at_stop']['mechanical_cut_planning'] = dict(nodes=1)
        self.assertFalse(audit.isolated(d, 4, 0))

    def test_lua_replay_development_chain(self):
        baseline = report('phase3_bilateral_vision_v3')
        for suffix, key, expected in (('first_sweep', 'exact_three', 2), ('optical_stop', 'exact_three', 4),
                                      ('guarded_stop', 'qualified', 0), ('midpoint', 'qualified', 4)):
            name = 'phase3_'+suffix+'_v1'
            doc = report(name)
            path = ROOT/'validation/task'/name/'registration.json'
            self.assertEqual(base.sha256(path), doc['registration_sha256'])
            self.assertEqual(base.load(path)['plan'], base.load(ROOT/'config/task'/(name+'.json')))
            for filename, pin in base.load(path)['sources'].items():
                paths = [ROOT/d/filename for d in ('scripts/analysis', 'scripts/vision', 'scripts/tests',
                                                    'config/task', 'src/tissue')]
                self.assertTrue(any(f.is_file() and base.sha256(f) == pin for f in paths), filename)
            self.assertEqual([r['run_sha256'] for r in doc['cases']], [r['run_sha256'] for r in baseline['cases']])
            self.assertEqual(doc[key], expected)
            if suffix == 'guarded_stop':
                self.assertTrue(all(not r['full']['admissible'] and r['bisector']['admissible']
                                    and r['off_centre'] == 3 for r in doc['cases']))
            if suffix == 'midpoint':
                self.assertEqual(doc['distinct_images'], 2)
                self.assertTrue(all(r['bisector']['admissible'] and r['advance_mm'] <= 3.
                                    and r['exact_three'] and r['qualified'] for r in doc['cases']))

    def test_angular_guard_rejects_a_shaft_that_only_aligns_the_blade(self):
        g = Mock(direction=np.eye(3)[2], opening=np.eye(3)[0], front=np.zeros(3))
        pivot = np.array([.001585, .0000415, -.010602])
        for angle, expected in ((0., False), (4.25, True), (8.5, False)):
            c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
            pose = np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0]])
            self.assertEqual(guard.alignment(pose, pivot, g, np.eye(3), np.zeros(3))['admissible'], expected)

    def test_open_confirmation_is_mandatory(self):
        doc = report('phase3_first_closure_v1')
        self.assert_registration(doc)
        self.assertEqual(doc['verifier_sha256'], base.sha256(Path(pilot.__file__)))
        self.assertEqual((doc['scheduled'], doc['verified']), (2, 0))
        for r in doc['cases']:
            self.assertTrue(r['first_only'] and r['closed_view']['marker'] and r['open_view']['chart'])
            self.assertFalse(r['open_view']['marker'] or r['gates']['fresh_open'] or r['verified'])
            self.assertEqual(r['open_view']['nearer_pixels'], r['open_view']['projected_pixels'])
            self.assertGreater(r['open_view']['projected_pixels'], 400)
            self.assertEqual((r['closures'], r['final']['newly_dead_edges']), (0, 0))

    def test_second_closure_forbidden(self):
        port = Mock(closures=1)
        with patch.object(pilot.live.first.JointPort, 'verb') as send:
            with self.assertRaisesRegex(ValueError, 'single closure budget'):
                pilot.live.Port.verb(port, .5)
            send.assert_not_called()


if __name__ == '__main__':
    unittest.main()
