"""Native wall acquisition checks without a running simulator or raw frame bundle."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/sub) for sub in ('analysis', 'task', 'vision', 'tests')]
import run_phase3_native_wall as native
import verify_phase3_native_wall as audit
from test_lua_safety import LuaRuntime

SUMMARY = ROOT/'validation/task/phase3_native_wall_v1/summary.json'


def table(mask):
    keys = native.split.screen.seam_damage_v2.KEYS
    expected = np.column_stack((keys, np.ones(len(keys), int)))
    for j in range(4):
        k = 24*j+11
        for h, step in enumerate((1, 25)):
            if mask & (1 << (j*2+h)):
                expected[(keys == [k, k+step]).all(axis=1), 2] = 0
    return expected


class NativeWall(unittest.TestCase):
    def test_isolated_defect_controls(self):
        lua = LuaRuntime()
        for mask in (0, 31, 63, 127):
            lua.run("""
                local T={nu=24,nv=14,layer=.0006,seamMode=true,cut=0,torn=0,
                         p={},tri={},springs={}}
                for j=0,3 do
                    local a=24*j+12
                    T.tri[2*(23*j+11)+1]={a,a+1,a+25,2*j+1,9,2*j+2}
                end
                for k=1,9 do T.springs[k]={alive=true} end
            """ + native.FIXTURE.read_text(encoding='ascii') + f"""
                assert(not pcall(prepareWallControl,7))
                assert(prepareWallControl({mask})=={mask.bit_count()})
                assert(not pcall(prepareWallControl,0))
                for k=1,9 do assert(T.springs[k].alive==(k>{mask.bit_count()})) end
                assert(T.cut==0 and T.torn==0)
            """)

    def test_full_topology_not_only_counts(self):
        for mask in (0, 31, 63, 127):
            entries = table(mask)
            self.assertEqual(native.check_table(entries[::-1, [1, 0, 2]], mask), mask.bit_count())
            with self.assertRaises(ValueError):
                native.check_table(entries[:-1], mask)
        corrupt = table(63)
        bits = corrupt[:, 2]
        bits[np.where(bits == 0)[0][0]] = 1
        bits[0] = 0
        with self.assertRaises(ValueError):
            native.check_table(corrupt, 63)
        with self.assertRaises(ValueError):
            native.check_table(table(7), 7)
        with self.assertRaises(ValueError):
            native.check_table(table(127), 63)

    def test_positive_labels_include_fourth_row_guard(self):
        for m, states in ((0, ['INTACT']*5), (31, ['OPEN']*2+['PARTIAL']+['INTACT']*2),
                          (63, ['OPEN']*3+['INTACT']*2), (127, ['OPEN']*3+['PARTIAL', 'INTACT'])):
            baseline = native.split.screen.seam_damage_v2.DamageBaseline(table(0))
            faces = baseline.score(table(m))['faces']
            self.assertEqual([('OPEN', 'PARTIAL', 'INTACT')[sum(f)] for f in faces[:5]], states)

    def test_missing_acquisition_does_not_shrink_scheduled_batch(self):
        failed = dict(acquired=False, verified=False)
        one = dict(acquired=True, verified=False, mask=31, candidate=True,
                   expected=['PARTIAL'], states=['OPEN'])
        report = audit.totals([failed]*19+[one])
        self.assertEqual((report['scheduled'], report['acquired'], report['verified']), (20, 1, 0))
        self.assertEqual(report['false_accepts'], 1)
        self.assertFalse(report['passed'])

    def test_reader_is_restored_on_failure(self):
        reader = audit.split.reader
        original = reader.row_evidence
        with patch.object(audit.screen, 'crop', return_value=(None, None)), \
                patch.object(reader, 'measure', side_effect=ValueError('invalid')):
            with self.assertRaisesRegex(ValueError, 'invalid'):
                audit.classify(None, None, .3, True)
        self.assertIs(reader.row_evidence, original)


class ArchivedEvidence(unittest.TestCase):
    def test_native_schedule_and_provenance(self):
        doc = native.base.load(SUMMARY)
        spec = native.base.load(native.SPEC)
        self.assertEqual(doc['protocol'], spec)
        self.assertEqual(len(set(spec['preloads'].values())), 5)
        old = native.base.load(ROOT/'config/task/phase3_bilateral_vision_v1.json')
        self.assertTrue(set(spec['preloads'].values()).isdisjoint(old['preload_sha256'].values()))
        for path, digest in doc['sources'].items():
            self.assertEqual(native.base.sha256(ROOT/path), digest)
        self.assertEqual(native.base.sha256(native.WALL/'registration.json'),
                         spec['reader_registration_sha256'])
        self.assertEqual(native.base.sha256(native.WALL/'summary.json'), spec['reader_screen_sha256'])
        self.assertFalse(doc['controller_authorized'])
        names = [(s, m) for s in spec['preloads'] for m in (0, 31, 63, 127)]
        self.assertEqual([(c['source'], c['mask']) for c in doc['cases']], names)
        for key, value in audit.totals(doc['cases']).items():
            self.assertEqual(value, doc[key])

    def test_evidence_scored_against_bonds_independently_of_reader(self):
        doc = native.base.load(SUMMARY)
        for case in doc['cases']:
            if not case['acquired']:
                self.assertFalse(case['verified'])
                continue
            mask = case['mask']
            baseline = native.split.screen.seam_damage_v2.DamageBaseline(table(0))
            faces = baseline.score(table(mask))['faces']
            truth = [('OPEN', 'PARTIAL', 'INTACT')[sum(f)] for f in faces[:5]]
            self.assertEqual(truth, case['expected'])
            self.assertEqual(case['states'], [r['status'] for r in case['rows']])
            self.assertEqual(case['gates']['rows'], case['states'] == truth)
            self.assertEqual(case['gates']['decision'], case['candidate'] == (mask == 63))
            self.assertEqual(case['verified'], all(case['gates'].values()))
            self.assertEqual(len(case['ablations']), 3 if mask == 63 else 0)
            self.assertEqual(case['gates']['ablations'],
                             not any(row['candidate'] for row in case['ablations'].values()))
            self.assertEqual(case['support']['steps'], 158)
            self.assertGreaterEqual(min(case['support']['min_deep_nodes'].values()), 2)
            self.assertGreaterEqual(min(case['support']['retained'].values()), 3)

    def test_native_positives_remain_distinct_from_old_unknown_receipts(self):
        doc = native.base.load(SUMMARY)
        self.assertEqual((doc['scheduled'], doc['verified'], doc['accepted'],
                          doc['false_accepts'], doc['refused_ablations']), (20, 20, 5, 0, 15))
        self.assertEqual(len({case['image_sha256'] for case in doc['cases']}), 20)
        self.assertEqual(doc['rows'], {'INTACT_INTACT': 50, 'OPEN_OPEN': 40, 'PARTIAL_PARTIAL': 10})
        for case in doc['cases']:
            self.assertEqual(case['original'], ['UNKNOWN', None] if case['mask'] else ['UNCUT', 0])
            if case['mask'] == 63:
                row = case['rows'][2]
                self.assertEqual(row['deep_px'], 0)
                self.assertGreater(row['core_px'], 0)
                self.assertTrue(case['continuous'] and case['candidate'])
                self.assertTrue(all(m['states'][2] == 'UNKNOWN' for m in case['ablations'].values()))


if __name__ == '__main__':
    unittest.main()
