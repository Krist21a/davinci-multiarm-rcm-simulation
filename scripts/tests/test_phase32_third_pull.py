"""Synthetic tests for the Phase 3.2 third-pull proposal interface."""
import inspect
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "vision"))
import phase32_third_pull as third_pull


def command_pairs(count, *, reverse_first=False, accepted=True):
    commands = []
    for index in range(count):
        arms = ["psm1", "psm3"]
        if index == 0 and reverse_first:
            arms.reverse()
        commands.extend({"arm": arm, "accepted": accepted} for arm in arms)
    return commands


class TruthCarryingFloat(float):
    truth = 0.0003
    state = "forged"

    def __call__(self):
        return float(self)


class ScalarProposalTests(unittest.TestCase):
    def assertProposalRejected(self, d, travel, completed):
        with self.assertRaises((TypeError, ValueError)):
            third_pull.propose(d, travel, completed)

    def test_scalar_signature_is_exact(self):
        signature = inspect.signature(third_pull.propose)
        self.assertEqual(list(signature.parameters), ["d", "travel", "completed"])

    def test_first_two_ordinary_proposals(self):
        self.assertAlmostEqual(third_pull.propose(0.0003, 0.0, 0), 0.00045, delta=1e-12)
        self.assertAlmostEqual(third_pull.propose(0.0003, 0.0004, 1), 0.00045, delta=1e-12)

    def test_third_proposal_and_old_binding_case(self):
        self.assertAlmostEqual(third_pull.propose(0.00028, 0.0012, 2), 0.00022, delta=1e-12)
        self.assertAlmostEqual(third_pull.propose(0.00055, 0.0012, 2), 0.0015 - 0.0012, delta=1e-12)

    def test_fourth_remaining_and_exhausted_behavior(self):
        self.assertAlmostEqual(third_pull.propose(0.0003, 0.0013, 3), 0.0002, delta=1e-12)
        self.assertProposalRejected(0.0003, 0.0014, 4)
        self.assertEqual(third_pull.propose(0.0, 0.0014, 4), 0)

    def test_third_in_band_zero_and_negative_below_band_rejects(self):
        self.assertEqual(third_pull.propose(0.00012, 0.0012, 2), 0)
        self.assertEqual(third_pull.propose(-0.00012, 0.0012, 2), 0)
        self.assertProposalRejected(-0.000120001, 0.0012, 2)
        self.assertProposalRejected(-0.0002, 0.0012, 2)

    def test_bad_d_and_truth_carrying_objects_rejected(self):
        forged = TruthCarryingFloat(0.0003)
        for bad in (True, math.nan, math.inf, -math.inf, forged, SimpleNamespace(truth=0.0003)):
            with self.subTest(bad=type(bad).__name__):
                self.assertProposalRejected(bad, 0.0, 0)

    def test_bad_travel_rejected(self):
        for travel in (-0.000001, 0.001500001, math.nan, math.inf, -math.inf, True):
            with self.subTest(travel=travel):
                self.assertProposalRejected(0.0003, travel, 3)

    def test_malformed_completed_and_inconsistent_partial_rejected(self):
        for completed in (True, False, -1, 2.5, math.nan, math.inf, 5):
            with self.subTest(completed=completed):
                self.assertProposalRejected(0.0003, 0.0004, completed)
        self.assertProposalRejected(0.0003, 0.00061, 1)
        self.assertProposalRejected(0.0003, 0.0, 1)


class GuardedProposalTests(unittest.TestCase):
    def valid_guard(self):
        return dict(tick=22, expected_tick=22, previous_tick=21, closed=True, guard_ok=True, partial=False)

    def assertGuardRejected(self, **changes):
        guard = self.valid_guard() | changes
        with self.assertRaises((TypeError, ValueError)):
            third_pull.guarded_proposal(0.0003, 0.0013, 3, **guard)

    def test_valid_guard_example(self):
        result = third_pull.guarded_proposal(0.0003, 0.0013, 3, **self.valid_guard())
        self.assertAlmostEqual(result, 0.0002, delta=1e-12)

    def test_stale_or_reused_tick_rejected(self):
        self.assertGuardRejected(tick=21)
        self.assertGuardRejected(expected_tick=21)
        self.assertGuardRejected(expected_tick=20)
        self.assertGuardRejected(previous_tick=22)

    def test_closed_guard_and_partial_rejected(self):
        self.assertGuardRejected(closed=False)
        self.assertGuardRejected(guard_ok=False)
        self.assertGuardRejected(partial=True)


class AcceptedTotalTests(unittest.TestCase):
    def test_correct_pair_counts_and_ceil_microstep_bound(self):
        cases = [(0.00015, 1), (0.0003, 2), (0.0003001, 3)]
        for step, count in cases:
            with self.subTest(step=step, count=count):
                result = third_pull.accepted_total(step, command_pairs(count))
                self.assertAlmostEqual(result, step, delta=1e-15)
        with self.assertRaises(ValueError):
            third_pull.accepted_total(0.0003, command_pairs(1))
        with self.assertRaises(ValueError):
            third_pull.accepted_total(0.0003, command_pairs(3))

    def test_omitted_final_assist_is_partial(self):
        commands = command_pairs(2)[:-1]
        self.assertEqual(len(commands), 3)
        self.assertEqual(commands[-1]["arm"], "psm1")
        with self.assertRaises(ValueError):
            third_pull.accepted_total(0.0003, commands)

    def test_reversed_order_rejected(self):
        with self.assertRaises(ValueError):
            third_pull.accepted_total(0.0003, command_pairs(2, reverse_first=True))

    def test_explicit_rejection_rejected(self):
        commands = command_pairs(2)
        commands[-1]["accepted"] = False
        with self.assertRaises(ValueError):
            third_pull.accepted_total(0.0003, commands)


if __name__ == "__main__":
    unittest.main()
