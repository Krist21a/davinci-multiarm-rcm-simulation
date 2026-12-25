"""Independent evidence checks and the read-only historical commands."""

import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from davinci_rcm import cli
from davinci_rcm.benchmark import EpisodeScorer
from davinci_rcm.episode import run_episode
from davinci_rcm.perception import PerceptionResult, Status
from davinci_rcm.safety import Action, JawAction, TruthReadInControl, control_context
from davinci_rcm.sim import FakeBackend, FakeSignals
from davinci_rcm.sim.fake import _FakeEngine
from davinci_rcm.sim.offline import _Coupon
from davinci_rcm.tissue.pbd import centre_band, constraint_table


class ScoringTests(unittest.TestCase):
    def test_control_cannot_create_use_or_elevate_a_scorer(self):
        with FakeBackend() as backend:
            scorer = EpisodeScorer(backend)
            channel = backend.scoring_channel()
            with patch.object(_FakeEngine, "score_structure") as source, control_context():
                with self.assertRaises(TruthReadInControl):
                    EpisodeScorer(backend)
                with self.assertRaises(TruthReadInControl):
                    backend.scoring_channel()
                with self.assertRaises(TruthReadInControl):
                    scorer.checkpoint()
                with self.assertRaises(TruthReadInControl):
                    scorer.score(done=True)
                with self.assertRaises(TruthReadInControl), channel.purpose("scorer"):
                    channel.read()
                with self.assertRaises(TruthReadInControl), channel.purpose("safety_monitor"):
                    pass
                source.assert_not_called()

    def test_read_only_snapshot_and_reset_expiry(self):
        with FakeBackend() as backend:
            old = EpisodeScorer(backend)
            channel = backend.scoring_channel()
            with channel.purpose("scorer"):
                snapshot = channel.read()
            with self.assertRaises(TypeError):
                snapshot["constraints"][2] = 0
            backend.reset()
            with self.assertRaises(RuntimeError):
                old.checkpoint()
            current = EpisodeScorer(backend)
            self.assertEqual(current.checkpoint().cut_mm, 0.)
        with self.assertRaises(RuntimeError):
            current.checkpoint()

    def test_material_complete_alone_cannot_certify_done(self):
        with FakeBackend(initial=FakeSignals(cut_m=.009)) as backend:
            result = EpisodeScorer(backend).score(done=True)
        self.assertTrue(result.material_complete)
        self.assertFalse(result.verified_done)
        self.assertEqual(result.failure_reason, "visual_unconfirmed")
        with self.assertRaises(FrozenInstanceError):
            result.verified_done = True
        verified = run_episode().score
        self.assertTrue(verified.verified_done and verified.visual_confirmed and verified.closed_withdrawal)

    def test_optical_success_with_a_gap_still_fails_independent_scoring(self):
        bite = _Coupon._bite

        def miss_one(engine):
            bite(engine)
            engine.sheet.broken -= {centre_band(4)[2]}

        with patch.object(_Coupon, "_bite", miss_one):
            result = run_episode().score
        self.assertTrue(result.visual_confirmed and result.closed_withdrawal)
        self.assertFalse(result.material_complete or result.verified_done)
        self.assertEqual(result.cut_mm, 4.)
        self.assertEqual(result.failure_reason, "incomplete_cut")

    def test_overcut_partial_edge_off_axis_and_tear(self):
        broken = {edge for row in range(9) for edge in centre_band(row)}
        for extra, torn, cause, overshoot in (({centre_band(9)[0]}, 0, "overcut", 1.),
                                              ({(0, 1)}, 0, "off_axis", 0.),
                                              (set(), 1, "tear", 0.)):
            sample = dict(torn=torn, constraints=constraint_table(broken | extra))
            with self.subTest(cause=cause), patch.object(_Coupon, "score_structure", return_value=sample):
                score = run_episode().score
                self.assertTrue(score.material_complete and score.visual_confirmed)
                self.assertEqual(score.cut_mm, 9.)
                self.assertEqual(score.overcut_mm, overshoot)
                self.assertEqual(score.off_axis_edges, int(cause == "off_axis"))
                self.assertEqual(score.failure_reason, cause)
                self.assertFalse(score.verified_done)

    def test_final_encoders_and_vetoes_are_checked_even_if_records_are_omitted(self):
        with FakeBackend(initial=FakeSignals(cut_m=.009)) as backend:
            scorer = EpisodeScorer(backend)
            self.assertTrue(backend.apply_action(JawAction("psm2", .5)))
            before = backend.observe()
            close = JawAction("psm2", 0.)
            decision = backend.apply_action(close)
            self.assertTrue(backend.step())
            scorer.record(PerceptionResult(Status.UNKNOWN), before, close, backend.observe(), decision)
            self.assertFalse(scorer.score(done=True).verified_done)
            before = backend.observe()
            fix = PerceptionResult(Status.VALID, True, True, .009, .009, (1., 0.), .0001)
            retreat = Action("psm2", (0., 0., .031, 0., 0., 0.))
            decision = backend.apply_action(retreat)
            self.assertTrue(backend.step())
            scorer.record(fix, before, retreat, backend.observe(), decision)
            self.assertTrue(scorer.score(done=True).verified_done)
            self.assertFalse(backend.apply_action(JawAction("psm2", 999.)))
            vetoed = scorer.score(done=True)
            self.assertFalse(vetoed.verified_done)
            self.assertEqual(vetoed.safety_vetoes, 1)
            self.assertTrue(backend.apply_action(JawAction("psm2", .5)))
            self.assertFalse(scorer.score(done=True).closed_withdrawal)

    def test_incomplete_snapshot_never_scores(self):
        with FakeBackend() as backend, patch.object(_FakeEngine, "score_structure",
                                                    return_value=dict(torn=0, constraints=())):
            with self.assertRaises(ValueError):
                EpisodeScorer(backend).checkpoint()


class CommandTests(unittest.TestCase):
    def test_report_recomputes_the_archived_contrast(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(cli.main(["bench", "report"]), 0)
        text = output.getvalue()
        self.assertIn("52 sealed receipts", text)
        self.assertIn("0 wins / 11 ties / 1 loss", text)
        self.assertRegex(text, r"total\s+4/13\s+3/13\s+4/13\s+3/13")
        self.assertIn("No raw arrays replayed", text)

    def test_corruption_fails_without_printing_a_partial_report(self):
        read = Path.read_bytes

        def tamper(path):
            data = read(path)
            return data + b" " if path.name == "receipt.json" else data

        with patch.object(Path, "read_bytes", tamper), redirect_stdout(StringIO()) as output, \
                redirect_stderr(StringIO()) as error:
            self.assertEqual(cli.main(["bench", "report"]), 1)
        self.assertIn("SHA-256 mismatch", error.getvalue())
        self.assertEqual(output.getvalue(), "")

    def test_doctor_is_offline_and_missing_required_dependency_fails(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(cli.main(["doctor"]), 0)
        self.assertIn("4 arms, 48 encoders", output.getvalue())
        self.assertIn("No simulator started", output.getvalue())
        with patch.object(cli, "find_spec", return_value=None), redirect_stdout(StringIO()):
            self.assertEqual(cli.main(["doctor"]), 1)
