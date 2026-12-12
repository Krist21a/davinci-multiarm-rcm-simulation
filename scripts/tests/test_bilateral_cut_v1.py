"""Offline tests for the independent mechanical cut integration."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/p) for p in ('tests', 'task')]
from test_lua_safety import FIXTURE, SOURCES, LuaRuntime
import run_bilateral_cut_v1 as cut
import verify_bilateral_cut_v1 as verify
from seam_damage_v2 import DamageBaseline, KEYS


def grid():
    rows, cols = np.indices((14, 24))
    return np.stack([cols, rows, np.zeros_like(rows)], axis=-1)*.001


def contacts():
    def point(i):
        return dict(node=i, local_xyz=[0, 0, 0], upper=.0002, lower=-.0002)
    return {'psm1': [point(i) for i in (0, 1, 3)], 'psm3': [point(i) for i in (23, 22, 20)]}


class BilateralCut(unittest.TestCase):
    def test_live_rim_opens_without_bridging_the_slit(self):
        # One intact quad and then its surviving upper triangle. Three
        # boundary walls on the remaining triangle, including the diagonal.
        source = '\n'.join(p.read_text(encoding='utf8') for p in SOURCES)
        staged = cut.stage(source)
        self.assertNotIn('T.pinned[k]={arm=', staged)
        self.assertEqual(source[source.index('function tissueCut('):source.index('local function jawsClosed')],
                         staged[staged.index('function tissueCut('):staged.index('local function jawsClosed')])
        LuaRuntime().run(FIXTURE.read_text(encoding='utf8')+'\n'+staged+r'''
            sysCall_init(); auto=false
            guideAxis={0,0,1}
            T={nu=2,nv=2,x={{0,0,0},{1,0,0},{0,1,0},{1,1,0}},layer=.0006,offsets={},colors={}}
            local idx={{0,1,3,0,3,2}}
            expandLayer({},idx)
            assert(#idx[2]==24)
            idx={{0,3,2}}
            expandLayer({},idx)
            assert(#idx[2]==18)
            for _,x in ipairs(idx[2]) do assert(x~=1 and x~=5) end
        ''')

    def test_aim_corrects_hinge_offset(self):
        pivot = np.array([.0015854, .0000415, -.010602])
        fk = SimpleNamespace(blade_local=lambda: [(pivot, None)])
        u, v, n = np.eye(3)
        point, z, x = cut.aim(grid(), 9, fk, u, v, .1)
        self.assertAlmostEqual((x*pivot[0]+z*pivot[2])@u, 0., places=10)
        np.testing.assert_allclose(point, [.0115, .0084, 0])
        np.testing.assert_allclose(np.cross(z, x), n)

    def test_replacement_cannot_mask_loss(self):
        u, v = np.eye(3)[:2]
        items = contacts()
        common = {a: {c['node'] for c in cs} for a, cs in items.items()}
        args = (grid(), items, u, v, .0006, 3, 2.5, common)
        self.assertAlmostEqual(cut.observe_support(*args)['psm3']['deepest_mm'], 3.)
        items['psm3'][0]['node'] = 19
        with self.assertRaisesRegex(ValueError, 'continuous support'):
            cut.observe_support(*args)

    def test_shallow_or_unilateral_contact_refused(self):
        u, v = np.eye(3)[:2]
        for key in ('node', 'lower'):
            items = contacts()
            items['psm1'][2][key] = 2 if key == 'node' else .0001
            common = {a: set(range(24)) for a in items}
            with self.subTest(key=key), self.assertRaises(ValueError):
                cut.observe_support(grid(), items, u, v, .0006, 3, 2.5, common)

    def test_exact_seam_and_collateral_damage(self):
        table = np.column_stack([KEYS, np.ones(len(KEYS), dtype=int)])
        baseline = DamageBaseline(table)
        a, b = KEYS.T
        table[(a % 24 == 11) & (a//24 < 9) & np.isin(b-a, [1, 25]), 2] = 0
        event = dict(arm='psm2', constraints=18, from_angle=.5, to_angle=0)
        stats = dict(cut=18, cut_events=[event], torn=0, seam_releases=0)
        self.assertTrue(cut.exact_endpoint(cut.inspect_edges(baseline, table, stats, 1, 9), 9))
        self.assertEqual(verify.check_table(baseline, table, 9), 18)
        for lo in [1, 10*24+1]:
            broken = table.copy()
            broken[(a == lo) & (b-a == 23), 2] = 0
            with self.subTest(node=lo), self.assertRaisesRegex(ValueError, 'off-centre|envelope'):
                cut.inspect_edges(baseline, broken, stats, 1, 9)
            with self.assertRaises(ValueError):
                verify.check_table(baseline, broken, 9)
        for damaged in [dict(stats, torn=1), dict(stats, cut=17),
                        dict(stats, cut_events=[dict(event, arm='psm1')])]:
            with self.assertRaises(ValueError):
                cut.inspect_edges(baseline, table, damaged, 1, 9)

    def test_cut_interlocks_and_single_use_permission(self):
        trial = cut.Trial.__new__(cut.Trial)
        trial.w = SimpleNamespace(armed_verb=None)
        p = trial.port = Mock(closures=0)
        p.safe.return_value = p.closed.return_value = True
        with self.assertRaises(ValueError):
            trial.scissors(False)
        p.cut.assert_not_called()
        p.closed.return_value = False
        p.cut.side_effect = RuntimeError('interrupted')
        with self.assertRaises(RuntimeError):
            trial.scissors(False)
        self.assertIsNone(trial.w.armed_verb)
        p.closures = 4
        with self.assertRaises(ValueError):
            trial.scissors(False)

    def test_trace_rejects_one_bad_step(self):
        schedule = [0]*176 + [1]*71 + [2]*71 + [3]*71 + [4]*53
        tracking = [dict(phase='preload' if k < 128 else 'motion', closures=n, strain=.06,
                         psm1=dict(ids=[0, 1, 3], deepest_mm=3.)) for k, n in enumerate(schedule)]
        trial = dict(tracking=tracking, checkpoints=dict(closed=dict(contacts=contacts())),
                     continuous_ids={'psm1': [0, 1, 3]}, preload_ids={'psm1': [0, 1, 3]})
        self.assertEqual(verify.check_trace(trial, 'psm1')['continuous_nodes'], 3)
        original = tracking[200]
        for change in [dict(strain=.019), dict(strain=.251), dict(closures=3),
                       dict(psm1=dict(ids=[0, 1, 4], deepest_mm=3.))]:
            tracking[200] = dict(original, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify.check_trace(trial, 'psm1')

    def test_release_interlocked_until_ready(self):
        trial = cut.Trial.__new__(cut.Trial)
        trial.w, trial.r, trial.port = Mock(), {}, Mock()
        trial.port.ready.return_value = False
        with self.assertRaisesRegex(ValueError, 'ready'):
            trial.release()
        trial.w.call.assert_not_called()


if __name__ == '__main__':
    unittest.main()
