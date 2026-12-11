"""Synthetic closed-loop adapter tests; no simulator, RPC, or registered exposures."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/name) for name in ('task', 'vision')]

import m7_marked_hinge_v1 as frozen
import phase32_traction_adapter as adapter
from phase32_third_pull import LIMITS


BLOCK = dict(case='relax_large', factor=1.0)


def traction_cfg():
    return dict(station_rows=[7, 8, 9, 10, 11], min_pairs=3, max_mad_m=.00015, **LIMITS)


def command_pairs(count):
    return [{'arm': arm, 'accepted': True}
            for _ in range(count) for arm in ('psm1', 'psm3')]


def prior_batch(tick, step):
    count = math.ceil(step/LIMITS['max_slew_m'])
    return dict(tick=tick, error_m=.0004, step_m=step, microsteps=count,
                commands=command_pairs(count))


def candidate_class():
    return adapter.port('candidate', BLOCK)


def bind_capture(fake, tick, d, travel):
    phase = f'{tick:03d}_work'
    fake.optics.tick = tick
    fake.optics.phase = phase
    fake.report['captures'][phase] = dict(tick=tick, closed=True, sha256=f'exposure-{tick}')
    fake.report['load'].append(dict(tick=tick, deficit_m=d, travel_m=travel, closed=True))


def direct_fake(cls, *, d=.00028, travel=.0012, tick=30, stationary=True):
    fake = object.__new__(cls)
    prior = [prior_batch(10, .0006), prior_batch(20, .0006)]
    fake.report = dict(traction=prior,
                       third_pull_proposals=[dict(ordinal=1), dict(ordinal=2)],
                       load=[], captures={})
    fake.optics = SimpleNamespace(tick=0, phase='')
    bind_capture(fake, tick, d, travel)
    fake.stationary = lambda: stationary
    return fake


class FakeWorld:
    primary = 'psm1'
    assist = 'psm3'

    def __init__(self, fail_at=None):
        self.fail_at = fail_at
        self.moves = []

    def retract(self, arm, step):
        self.moves.append((arm, step))
        return self.fail_at is None or len(self.moves) != self.fail_at


def dispatcher_fake(cls, fail_at=None):
    fake = object.__new__(cls)
    fake.tc = traction_cfg()
    fake.travel = 0.
    fake.error = .0005
    fake.report = dict(traction=[], third_pull_proposals=[], load=[], captures={})
    fake.optics = SimpleNamespace(tick=0, phase='')
    fake.w = FakeWorld(fail_at)
    fake.stationary = lambda: True
    fake.guard = lambda recovering=False: True
    fake.safe = lambda: True
    bind_capture(fake, 1, fake.error, fake.travel)
    remaining_errors = [.0005, .00028, .0001]

    def sample_load():
        error = remaining_errors.pop(0)
        bind_capture(fake, fake.optics.tick+1, error, fake.travel)
        return error

    fake.sample_load = sample_load
    return fake


class DirectProposalBindingTests(unittest.TestCase):
    def test_two_accepted_earlier_batches_produce_reduced_third_and_audit(self):
        cls = candidate_class()
        fake = direct_fake(cls)
        step = cls._proposal(fake, .00028, .0012, traction_cfg())
        self.assertAlmostEqual(step, .00022, delta=1e-12)
        self.assertEqual(len(fake.report['third_pull_proposals']), 3)
        record = fake.report['third_pull_proposals'][-1]
        self.assertEqual(record['ordinal'], 3)
        self.assertEqual(record['tick'], 30)
        self.assertEqual(record['exposure_sha256'], 'exposure-30')
        self.assertEqual(record['deficit_m'], .00028)
        self.assertEqual(record['prior_accepted_travel_m'], .0012)
        self.assertAlmostEqual(record['legacy_m'], .0003, delta=1e-12)
        self.assertAlmostEqual(record['candidate_m'], .00022, delta=1e-12)

    def test_stale_partial_guard_or_wrong_batch_arm_refuses(self):
        cls = candidate_class()
        cases = {}

        stale = direct_fake(cls)
        stale.report['load'][-1]['tick'] = 29
        cases['stale'] = stale

        partial = direct_fake(cls)
        del partial.report['traction'][0]['commands'][-1]
        cases['partial'] = partial

        not_stationary = direct_fake(cls, stationary=False)
        cases['guard'] = not_stationary

        wrong_arm = direct_fake(cls)
        wrong_arm.report['traction'][0]['commands'][0]['arm'] = 'psm3'
        cases['wrong_batch_arm'] = wrong_arm

        open_load = direct_fake(cls)
        open_load.report['load'][-1]['closed'] = False
        cases['open_load'] = open_load

        for name, fake in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                cls._proposal(fake, .00028, .0012, traction_cfg())

    def test_incorrect_registered_arm_refuses(self):
        for arm in ('pull', 'both', 'fixed', 'view'):
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, 'unregistered candidate arm'):
                adapter.port(arm, BLOCK)

    def test_changed_limits_or_unbound_sample_refuse(self):
        cls = candidate_class()
        changed = traction_cfg()
        changed['deadband_m'] += 1e-9
        with self.assertRaises(ValueError):
            cls._proposal(direct_fake(cls), .00028, .0012, changed)
        unbound = direct_fake(cls)
        unbound.report['load'][-1]['travel_m'] = .001199
        with self.assertRaises(ValueError):
            cls._proposal(unbound, .00028, .0012, traction_cfg())
        wrong_phase = direct_fake(cls)
        wrong_phase.optics.phase = '030_review'
        with self.assertRaises(ValueError):
            cls._proposal(wrong_phase, .00028, .0012, traction_cfg())


class FrozenDispatcherTests(unittest.TestCase):
    def test_stubbed_samples_stop_in_band_after_third_with_ordered_bounded_moves(self):
        cls = candidate_class()
        fake = dispatcher_fake(cls)
        self.assertIsNone(cls.recover(fake, 'RECOVER_TENSION'))
        batches = fake.report['traction']
        proposals = fake.report['third_pull_proposals']
        self.assertEqual(len(batches), 3)
        self.assertEqual(len(proposals), 3)
        self.assertAlmostEqual(batches[0]['step_m'], .0006, delta=1e-12)
        self.assertAlmostEqual(batches[1]['step_m'], .0006, delta=1e-12)
        self.assertAlmostEqual(batches[2]['step_m'], .00022, delta=1e-12)
        self.assertAlmostEqual(fake.travel, .00142, delta=1e-12)
        self.assertAlmostEqual(fake.error, .0001, delta=1e-12)
        self.assertEqual(len(fake.w.moves), 20)
        self.assertEqual([arm for arm, _ in fake.w.moves], ['psm1', 'psm3']*10)
        self.assertTrue(all(step <= LIMITS['max_slew_m']+1e-15 for _, step in fake.w.moves))
        self.assertTrue(all(math.isclose(step, .00015, abs_tol=1e-15) for _, step in fake.w.moves[:16]))
        self.assertTrue(all(math.isclose(step, .00011, abs_tol=1e-15) for _, step in fake.w.moves[16:]))
        for batch, expected_count in zip(batches, (4, 4, 2), strict=True):
            self.assertEqual(batch['microsteps'], expected_count)
            self.assertEqual(len(batch['commands']), 2*expected_count)
            self.assertTrue(all(cmd['accepted'] is True for cmd in batch['commands']))
        self.assertEqual(len(fake.report['load']), 4)
        self.assertLessEqual(abs(fake.error), fake.tc['deadband_m'])

    def test_partial_rejection_prevents_next_arm_and_next_batch(self):
        cls = candidate_class()
        fake = dispatcher_fake(cls, fail_at=2)
        with self.assertRaises(ValueError):
            cls.recover(fake, 'RECOVER_TENSION')
        self.assertEqual(fake.w.moves[0][0], 'psm1')
        self.assertEqual(fake.w.moves[1][0], 'psm3')
        self.assertEqual(len(fake.w.moves), 2)
        self.assertEqual(len(fake.report['traction']), 1)
        self.assertEqual(len(fake.report['traction'][0]['commands']), 2)
        self.assertEqual(len(fake.report['third_pull_proposals']), 1)
        self.assertEqual(fake.travel, 0.)
        self.assertEqual(len(fake.report['load']), 1)

    def test_original_dispatch_rejects_wrong_state_before_any_motion(self):
        cls = candidate_class()
        fake = dispatcher_fake(cls)
        with self.assertRaises(ValueError):
            cls.recover(fake, 'READ')
        self.assertEqual(fake.w.moves, [])
        self.assertEqual(fake.report['traction'], [])


if __name__ == '__main__':
    unittest.main()
