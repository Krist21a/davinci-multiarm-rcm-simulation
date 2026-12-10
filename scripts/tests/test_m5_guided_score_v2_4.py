"""v2.4 accepts an independently verified endpoint, not a prescribed bite sequence."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'analysis'))
import score_m5_guided_benchmark_v2_4 as scorer


def fixture(endpoint):
    events = [
        *[dict(event='closure', tick=t, scissors_valid=True, direct_front=True, fix_age=0)
          for t in (4, 8, 14)],
        *[dict(event='post_closure_reacquired', tick=t) for t in (5, 9)],
        dict(event='guided_v21_optical', tick=10, verdict='BELOW', prefix_mm=5,
             previous_prefix_mm=None, action='resume'),
        dict(event='guided_v21_optical', tick=16, verdict='TARGET', prefix_mm=endpoint,
             previous_prefix_mm=5, action='withdraw'),
        dict(event='guided_v2_withdrawal', tick=16, accepted=True, ready_before=False,
             ready_after=True, closed_after=True),
    ]
    return dict(events=events, observations=[
        dict(tick=t, cut_length_m=n*.001, faults=[], torn=0)
        for t, n in ((1, 0), (5, 2), (9, 5), (10, 5), (15, endpoint), (16, endpoint), (17, endpoint))
    ], structures={'pre_withdraw': {'tick': 16}}, config={'budgets': {'camera_adjust_attempts': 3}},
        error=None, cleanup_error=None, scoring_errors=[], strict_truth=True, truth_purposes={},
        attempts_camera=1, actual_closed=True, actual_ready=True, final_state='DONE')


class GuidedScoreV24Tests(unittest.TestCase):
    def test_intermediate_lengths_are_logged_but_do_not_gate(self):
        order = scorer.load(scorer.SPEC)['case_order']
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            reg = {'registration_sha256': 'unit', 'scorer_sha256': 'unit'}
            reports = {case: fixture(10) for case in order[:2]}
            cases = dict.fromkeys(order)
            for case, report in reports.items():
                path = out/(case+'.json')
                scorer.write(path, report)
                cases[case] = dict(report_sha256=scorer.digest(path),
                                   optics=[{'same_as_live': True}, {'same_as_live': True}])
            sealed = out/'positive_predictions.json'
            scorer.write(sealed, dict(registration=reg, cases=cases))
            state = dict(prefix_rows=10, farthest_row_end=10)
            grade = scorer.bind(scorer.grade, load_structure=lambda *args: (state, np.zeros(1)))
            with patch.object(scorer, 'registration', return_value=reg), \
                 patch.object(scorer, 'grade', grade), \
                 patch.object(scorer.base, 'source', side_effect=lambda out, case, reg:
                              (reports[case], out/(case+'.json'))):
                scorer.score(out, sealed, True)
            decision = scorer.load(out/'positive_gate.json')
            self.assertTrue(decision['passed'])
            for row in decision['cases'][:2]:
                self.assertEqual(row['structural_prefix_after_closures_m'], [.002, .005, .010])
                self.assertNotIn('first_two_bites_at_registered_prefixes', row['checks'])

    def test_exact_10_rejects_a_nine_mm_endpoint(self):
        report = fixture(9)
        state = dict(prefix_rows=9, farthest_row_end=9)
        grade = scorer.bind(scorer.grade, load_structure=lambda *args: (state, np.zeros(1)))
        pred = dict(optics=[{'same_as_live': True}, {'same_as_live': True}])
        self.assertTrue(grade(None, 'nominal', report, pred)['passed'])
        exact = grade(None, 'exact_10mm', report, pred)
        self.assertFalse(exact['passed'])
        self.assertFalse(exact['checks']['exact_endpoint_and_no_withdrawal_growth'])


if __name__ == '__main__':
    unittest.main()
