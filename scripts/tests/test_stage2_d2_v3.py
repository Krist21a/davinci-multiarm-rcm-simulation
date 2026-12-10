"""Data-free tests for the registered stage-2 D2 v3 plan."""
from collections import Counter
import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts/learn'), str(ROOT/'scripts/task'), str(ROOT/'scripts/tests')]

import stage2_d2_protocol_v3 as proto
import stage2_world_b_protocol_v1 as parent
from seam_damage_v2 import within_envelope


MAIN_SPLITS = ('D2_train', 'D2_cal', 'D2_val')
ALL_SPLITS = (*MAIN_SPLITS, 'D2_preflight')


def registered():
    return json.loads(proto.PROTO.read_text(encoding='ascii'))


def rows_by_split(p):
    return p['d2']['plan']


class RegistrationTests(unittest.TestCase):
    def test_registered_status_active_and_parent_hashes_without_optimizer(self):
        p = registered()
        self.assertEqual(p['status'], 'REGISTERED_BY_USER')
        self.assertIs(p['d2']['active'], True)
        self.assertEqual(proto.sha(parent.PROTO), proto.DRAFT)
        self.assertEqual(proto.sha(proto.PARENT), proto.SIGNED)
        delivery = proto.read(proto.PARENT)
        for relative, digest in delivery['sha256'].items():
            self.assertEqual(p['parent_sha256'].get(relative), digest, relative)

    def test_signed_revision_and_evidence_pins(self):
        p = registered()
        self.assertEqual(set(p['signed_parent_sha256']), set(proto.SIGNED_PINS))
        for n, h in proto.SIGNED_PINS.items():
            self.assertEqual((proto.sha(ROOT/n), p['signed_parent_sha256'][n]), (h, h))
        self.assertEqual(p['camera']['work_envelope']['yaw_deg'], [-2., 4.5])
        self.assertEqual(p['relax_injection']['mode'], 'ramped_1p5')
        self.assertEqual(proto.pull_steps(-.0015, initial=True), 5)
        for delta in (.0006, .0003, .00001):
            self.assertLessEqual(delta / proto.pull_steps(delta, initial=False), .00015)
        with self.assertRaises(ValueError):
            proto.pull_steps(-.0012, initial=True)

    def test_locked_audit_events_without_real_access(self):
        for k in ('H1_holdout', 'H2_confirm'):
            with self.assertRaises(PermissionError):
                proto.audit_event('stage2.resolve_split', (k,))
            with self.assertRaises(PermissionError):
                proto.audit_event('open', ('virtual/'+k+'/sentinel', 'r', 0))


class GuardAndEnvelopeTests(unittest.TestCase):
    def test_closed_splits_raise_before_paths_or_rng(self):
        with mock.patch.object(Path, 'open', side_effect=AssertionError('path touched')), \
             mock.patch.object(np.random, 'default_rng', side_effect=AssertionError('rng touched')):
            for split in ('H1_holdout', 'H2_confirm'):
                with self.subTest(split=split), self.assertRaises(PermissionError):
                    proto.split_ok(split)
            with self.assertRaises(PermissionError):
                proto.plan('H2_confirm')

    def test_envelope_goal_dispatch_is_exact_and_type_strict(self):
        for target in (7, 8, 9):
            self.assertEqual(proto.envelope_goal(target), 9)
        self.assertEqual(proto.envelope_goal(10), 10)
        for bad in (10., 9., True, 11, 6, '10', None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                proto.envelope_goal(bad)

    def test_frozen_envelope_accepts_row_end_10_and_rejects_11(self):
        keys = ('farthest_row_end', 'farthest_partial_row_end')
        for goal in (9, 10):
            state = dict.fromkeys(keys, 10)
            self.assertTrue(within_envelope(state, goal))
            for key in keys:
                state = dict.fromkeys(keys, 10)
                state[key] = 11
                with self.subTest(goal=goal, key=key):
                    self.assertFalse(within_envelope(state, goal))


class PersistedPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = registered()
        cls.table = rows_by_split(cls.protocol)

    def test_main_split_lengths_cells_classic_targets_and_sigmas(self):
        for split in MAIN_SPLITS:
            n, base = proto.SIZES[split]
            rows = self.table[split]
            self.assertEqual(len(rows), n)
            self.assertEqual([row['seed'] for row in rows], list(range(base, base+n)))
            cells = Counter((row['guide_band_m'], row['scenario']) for row in rows)
            self.assertEqual(len(cells), 20)
            self.assertTrue(all(count == n//20 for count in cells.values()), split)
            targets = Counter(row['terminal_target_mm'] for row in rows)
            self.assertEqual(targets, Counter(proto.CYCLE*(n//10)), split)
            self.assertEqual(sum(row['classic_work'] for row in rows), n//4, split)
            sigmas = Counter(row['sigma_m'] for row in rows)
            self.assertEqual(sigmas, Counter({0.: n//4, .00025: n//4, .0005: n//4, .001: n//4}), split)

    def test_all_split_seeds_appearance_seeds_and_frame_seed_domains(self):
        seen = set()
        appearances = []
        frame_values = []
        for split in ALL_SPLITS:
            n, base = proto.SIZES[split]
            rows = self.table[split]
            self.assertEqual(len(rows), n)
            self.assertEqual([row['seed'] for row in rows], list(range(base, base+n)))
            seeds = {row['seed'] for row in rows}
            self.assertTrue(seen.isdisjoint(seeds), split)
            seen.update(seeds)
            appearances.extend(row['appearance_seed'] for row in rows)
            for row in rows:
                for serial in (0, 127):
                    got = proto.frame_seeds(row['seed'], serial)
                    self.assertEqual(got['rgbd_seed'], 512*row['seed']+serial)
                    self.assertEqual(got['fk_seed'], 512*row['seed']+256+serial)
                    frame_values.extend(got.values())
        self.assertEqual(len(seen), 310)
        self.assertEqual(len(appearances), 310)
        self.assertEqual(len(set(appearances)), 310)
        self.assertEqual(len(frame_values), len(set(frame_values)))

    def test_preflight_seeds_corners_and_scenarios(self):
        rows = self.table['D2_preflight']
        self.assertEqual(len(rows), 10)
        self.assertEqual([row['seed'] for row in rows], list(range(243000, 243010)))
        corners = {tuple(row['ecm_work_ep']) for row in rows[:8]}
        expected = {(float(x), float(y), float(z))
                    for x in (proto.LOW[0], proto.HIGH[0])
                    for y in (proto.LOW[1], proto.HIGH[1])
                    for z in (proto.LOW[2], proto.HIGH[2])}
        self.assertEqual(corners, expected)
        self.assertEqual([row['extreme_corner'] for row in rows[:8]], list(range(8)))
        self.assertTrue(all(row['extreme_corner'] is None for row in rows[8:]))
        scenarios = Counter(row['scenario'] for row in rows)
        self.assertEqual(set(scenarios), set(proto.CASES))
        self.assertEqual(scenarios, Counter({case: 2 for case in proto.CASES}))
        self.assertEqual(Counter(row['terminal_target_mm'] for row in rows), Counter(proto.CYCLE))
        self.assertEqual(sum(row['classic_work'] for row in rows), 2)
        self.assertEqual(Counter(row['sigma_m'] for row in rows),
                         Counter({0.: 3, .00025: 3, .0005: 2, .001: 2}))


if __name__ == '__main__':
    unittest.main()
