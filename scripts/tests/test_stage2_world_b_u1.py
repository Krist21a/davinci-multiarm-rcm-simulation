"""Data-free tests for stage-2 world B U1 staging and split assignment."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts/learn'), str(ROOT/'scripts/tests')]

from stage2_world_b_staging import BANDS, HINGE, PROTO, assignments, sheet, stage
from test_lua_safety import FIXTURE, SOURCES, LuaRuntime


ORIGINAL_HINGE = ROOT/'src/tissue/m5_v4_transverse_hinge_v1.lua'
OLD_PREDICATE = b'and guideBand==0.0001)'
NEW_PREDICATE = b'and (guideBand==nil or guideBand==0.0001 or guideBand==0.0005 or guideBand==0.0015))'


def canonical_source():
    return '\n'.join(p.read_text(encoding='utf8') for p in (FIXTURE, *SOURCES))


class ProtocolTests(unittest.TestCase):
    def test_status_and_parent_sha256_are_exactly_bound_to_existing_files(self):
        data = json.loads(PROTO.read_text(encoding='ascii'))
        self.assertEqual(data.get('status'), 'DRAFT_PENDING_USER_SIGNATURE')
        parent = data.get('parent_sha256')
        self.assertIsInstance(parent, dict)
        self.assertGreaterEqual(len(parent), 17)
        for relative, expected in parent.items():
            self.assertIsInstance(relative, str)
            self.assertFalse(relative.startswith(('/', '\\')), relative)
            self.assertIsNone(re.match(r'^[A-Za-z]:', relative), relative)
            parts = Path(relative).parts
            self.assertNotIn('..', parts, relative)
            self.assertRegex(expected, r'^[0-9a-f]{64}$')
            path = ROOT/relative
            self.assertTrue(path.is_file(), relative)
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(actual, expected, relative)


class SheetAndAssignmentTests(unittest.TestCase):
    def test_sheet_accepts_only_registered_float_bands_and_omits_null_key(self):
        base = sheet(None)
        self.assertEqual(base, dict(seam_mode='surface', ruler_print=False, indexed_print=False))
        self.assertNotIn('guide_band_m', base)
        for band in BANDS:
            out = sheet(band)
            if band is None:
                self.assertNotIn('guide_band_m', out)
            else:
                self.assertEqual(out['guide_band_m'], band)
        for bad in (.0002, 0.0, float('nan'), float('inf'), 1, '.0001'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sheet(bad)

    def test_locked_and_unrecognised_splits_reject_before_any_file_access(self):
        with mock.patch.object(Path, 'read_text', side_effect=AssertionError('file access')), \
             mock.patch('builtins.open', side_effect=AssertionError('file access')):
            for split in ('H2_confirm', 'H1_holdout', 'D2_test', '', None):
                with self.subTest(split=split), self.assertRaises(PermissionError):
                    assignments(split)

    def test_exact_split_counts_cycles_and_nonoverlapping_seeds(self):
        expected = {'D2_train': (160, 210000), 'D2_cal': (80, 220000), 'D2_val': (60, 230000)}
        all_seeds = set()
        for split, (n, base) in expected.items():
            rows = assignments(split)
            self.assertEqual(len(rows), n)
            self.assertEqual([row['index'] for row in rows], list(range(n)))
            self.assertEqual([row['seed'] for row in rows], list(range(base, base+n)))
            self.assertTrue(all(row['guide_band_m'] in BANDS for row in rows))
            for i, row in enumerate(rows):
                self.assertEqual(row['guide_band_m'], BANDS[i%4])
                self.assertEqual(row['scenario'],
                                 ('nominal', 'relax_large', 'view_bias', 'occlusion_fixed', 'occlusion_moving')[(i//4)%5])
            self.assertEqual(Counter(row['guide_band_m'] for row in rows),
                             Counter({band: n//4 for band in BANDS}))
            self.assertEqual(Counter(row['scenario'] for row in rows),
                             Counter({'nominal': n//5, 'relax_large': n//5, 'view_bias': n//5,
                                      'occlusion_fixed': n//5, 'occlusion_moving': n//5}))
            seeds = {row['seed'] for row in rows}
            self.assertEqual(len(seeds), n)
            self.assertTrue(all_seeds.isdisjoint(seeds))
            all_seeds.update(seeds)
        self.assertEqual(len(all_seeds), sum(n for n, _ in expected.values()))


class StagingSourceTests(unittest.TestCase):
    def test_hinge_is_canonical_except_for_the_one_allowed_predicate(self):
        original = ORIGINAL_HINGE.read_bytes()
        current = HINGE.read_bytes()
        self.assertEqual(original.count(OLD_PREDICATE), 1)
        self.assertEqual(current.count(NEW_PREDICATE), 1)
        self.assertNotIn(OLD_PREDICATE, current)
        self.assertEqual(current.replace(NEW_PREDICATE, OLD_PREDICATE), original)

    def test_stage_insertion_is_single_exactly_reversible_and_rejects_noncanonical_input(self):
        canonical = canonical_source()
        staged = stage(canonical)
        hinge = HINGE.read_text(encoding='ascii')
        self.assertEqual(staged.count('local function bendTransverse()'), 1)
        self.assertEqual(staged.count('        bendTransverse()'), 1)
        reverted = staged.replace(hinge+'\nlocal function tissueStep()', 'local function tissueStep()')
        reverted = reverted.replace('        bendTransverse()\n        if guideKeys then', '        if guideKeys then')
        self.assertEqual(reverted, canonical)

        with self.assertRaises(ValueError):
            stage(canonical+'\n-- drawTemporalMaterial\n')
        with self.assertRaises(ValueError):
            stage(staged)
        with self.assertRaises(ValueError):
            stage(canonical.replace('local function tissueStep()', '', 1))
        with self.assertRaises(ValueError):
            stage(canonical.replace('        if guideKeys then', '', 1))


class LuaMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = LuaRuntime()
        cls.staged = stage(canonical_source())

    def lua_for_band(self, band):
        guide = '' if band is None else f'guide_band_m={band!r},'
        return self.staged + """
sysCall_init(); auto=false
assert(certificate==nil and BANKS==nil)
tissueCreate({origin={0,0,0},u={1,0,0},v={0,1,0},nu=24,nv=14,spacing=.001,
    seam_mode='surface',""" + guide + """pretension=.05})
local k=8*24+12
T.x[k][3]=.0004
local before=T.x[k][3]
bendTransverse()
assert(T.x[k][3]~=before,'registered hinge did not act')
sysCall_actuation()
"""

    def test_setup_step_and_hinge_for_nil_and_each_registered_guide(self):
        for band in (None, .0001, .0005, .0015):
            with self.subTest(band=band):
                self.runtime.run(self.lua_for_band(band))


if __name__ == '__main__':
    unittest.main()
