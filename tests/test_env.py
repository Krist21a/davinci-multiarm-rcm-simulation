"""Policy boundary, irrevocable ticks, demo provenance and public examples."""

import runpy
import sys
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import fields, replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from davinci_rcm import cli
from davinci_rcm.env import Action, JawAction, MultiArmCutEnv
from davinci_rcm.perception import Status
from davinci_rcm.perception.guide import GuideView, PerspectiveCoupon
from davinci_rcm.safety import TruthReadInControl, control_context
from davinci_rcm.scenarios import SCENARIOS
from davinci_rcm.sim import FakeBackend, SensorObservation
from davinci_rcm.sim.fake import _FakeEngine
from davinci_rcm.sim.offline import _Coupon
from davinci_rcm.teleop import load_training, read_episode

PAN = Action("ecm", (1., 0., .08))
INFO_KEYS = {"step", "timing_ms", "action_applied", "safety", "safety_allowed", "safety_code",
             "rolled_back", "reward_mode", "task_scoring"}


def pixels_and_encoders(obs):
    return tuple(getattr(obs, name).tobytes() for name in ("rgb", "depth_m", "joint_positions"))


def complete_trace():
    yield JawAction("psm1", 0.)
    yield JawAction("psm3", 0.)
    for tip in (.037, .040, .043):
        yield JawAction("psm2", .5)
        yield Action("psm2", (0., 0., tip, 0., 0., 0.))
        yield JawAction("psm2", 0.)
        yield Action("psm2", (0., 0., tip - .003, 0., 0., 0.))
    yield Action("psm2", (0., 0., .031, 0., 0., 0.))


class EnvTests(unittest.TestCase):
    def test_lifecycle_budget_reset_and_close(self):
        with MultiArmCutEnv(backend="fake", max_steps=2) as env:
            with self.assertRaises(RuntimeError):
                env.step(PAN)
            with self.assertRaises(RuntimeError):
                env.score_episode()
            initial, info = env.reset(seed=1)
            self.assertEqual(info["step"], 0)
            self.assertEqual(env.step(PAN)[1:4], (0., False, False))
            with self.assertRaises(RuntimeError):
                env.score_episode()
            self.assertEqual(env.step(PAN)[1:4], (0., False, True))
            self.assertFalse(env.score_episode().verified_done)
            with self.assertRaises(RuntimeError):
                env.step(PAN)
            fresh, info = env.reset(seed=2)
            self.assertEqual(info["step"], 0)
            self.assertEqual(pixels_and_encoders(initial), pixels_and_encoders(fresh))
        env.close()
        with self.assertRaises(RuntimeError):
            env.step(PAN)
        with self.assertRaises(RuntimeError):
            env.score_episode()

    def test_immutable_observation_and_action_metadata(self):
        with MultiArmCutEnv() as env:
            obs, info = env.reset()
            self.assertIs(type(obs), SensorObservation)
            self.assertEqual({f.name for f in fields(obs)}, {"rgb", "depth_m", "joint_positions"})
            self.assertEqual(set(env.observation_spec), {"rgb", "depth_m", "joint_positions"})
            self.assertEqual(len(env.encoder_names), 48)
            self.assertEqual(env.observation_spec["rgb"]["shape"], obs.rgb.shape)
            self.assertEqual(env.action_names[-1], "opening_rad")
            self.assertEqual(len(env.action_spec["psm2"]["pose_bounds"]), 6)
            self.assertIsNone(env.action_spec["ecm"]["opening_rad"])
            with self.assertRaises(ValueError):
                obs.rgb.flags.writeable = True
            with self.assertRaises(TypeError):
                env.action_spec["psm1"]["pose_bounds"][0] = (0., 100.)
            with self.assertRaises(TypeError):
                env.observation_spec["rgb"]["shape"] = ()
            with self.assertRaises(AttributeError):
                env.encoder_names = ()
            self.assertFalse(any(hasattr(env, k) for k in ("backend", "scoring_channel", "scorer", "engine")))
            self.assertEqual(set(info), INFO_KEYS)

    def test_same_seed_same_bytes_and_no_global_rng_side_effects(self):
        def trace(env):
            obs, _ = env.reset(seed=808)
            yield pixels_and_encoders(obs)
            for cmd in (PAN, JawAction("psm1", 0.), JawAction("psm3", 0.), JawAction("psm2", .5)):
                obs, reward, _, _, info = env.step(cmd)
                yield pixels_and_encoders(obs), reward, info["safety"]

        for backend in ("offline", "fake"):
            with self.subTest(backend=backend), MultiArmCutEnv(backend) as env, patch("numpy.random.seed") as seed:
                self.assertEqual(list(trace(env)), list(trace(env)))
                seed.assert_not_called()

    def test_unsupported_inputs_and_lazy_live_backend(self):
        for config in (dict(backend="missing"), dict(max_steps=True), dict(max_steps=0),
                       dict(backend="coppeliasim", port=0), dict(backend="fake", scenario="relax")):
            with self.assertRaises(ValueError):
                MultiArmCutEnv(**config)
        with patch("davinci_rcm.sim.coppelia._connect") as connect:
            with MultiArmCutEnv("coppeliasim") as env:
                self.assertEqual(len(env.encoder_names), 48)
            connect.assert_not_called()
        with MultiArmCutEnv() as env:
            for args in (dict(seed=-1), dict(seed=True), dict(options={"truth": True}),
                         dict(options={"scenario": "unsupported"})):
                with self.assertRaises(ValueError):
                    env.reset(**args)
            env.reset(options={"scenario": "relax"})
            env.reset()

    def test_malformed_and_out_of_range_commands_are_guarded_without_ticks(self):
        invalid = (None, [], {}, np.zeros(24), Action("psm1", (0.,)), Action("x", ()),
                   Action("ecm", (7., 0., .08)), JawAction("psm1", True), JawAction("psm2", np.nan),
                   JawAction("psm3", 1.5), JawAction("ecm", .1))
        with MultiArmCutEnv("fake", max_steps=len(invalid)) as env, patch.object(_FakeEngine, "write") as write:
            obs, _ = env.reset()
            for i, cmd in enumerate(invalid, 1):
                after, reward, terminal, truncated, info = env.step(cmd)
                self.assertEqual(pixels_and_encoders(obs), pixels_and_encoders(after))
                self.assertEqual((reward, terminal, truncated), (-1., False, i == len(invalid)))
                self.assertFalse(info["safety"]["allowed"] or any(info["action_applied"]))
                self.assertEqual(info["step"], i)
            write.assert_not_called()
            self.assertEqual(env.score_episode().safety_vetoes, len(invalid))
            env.reset()
            self.assertEqual(env.step(PAN)[4]["step"], 1)

    def test_weak_grasp_recoverable_and_post_write_rollback(self):
        with MultiArmCutEnv() as env:
            before, _ = env.reset()
            after, reward, term, _, info = env.step(JawAction("psm2", .5))
            self.assertEqual((reward, info["safety_code"], term), (-1., "weak_grasp", False))
            self.assertEqual(pixels_and_encoders(before), pixels_and_encoders(after))
            self.assertEqual(env.step(JawAction("psm1", 0.))[1], 0.)
        write = _FakeEngine.write

        def collision(engine, cmd):
            write(engine, cmd)
            engine.signals = replace(engine.signals, collision_free=False)
            return True

        with MultiArmCutEnv("fake") as env:
            before, _ = env.reset()
            with patch.object(_FakeEngine, "write", collision):
                after, reward, term, _, info = env.step(PAN)
            self.assertTrue(info["rolled_back"])
            self.assertFalse(term or any(info["action_applied"]))
            self.assertEqual(info["safety_code"], "collision")
            self.assertEqual(pixels_and_encoders(before), pixels_and_encoders(after))
            self.assertEqual(env.step(PAN)[1], 0.)

    def test_irreversible_tick_or_failed_rollback_terminates_even_at_horizon(self):
        for changes, code in (({"torn": 1}, "tear"), ({"cut_m": .011}, "overcut"),
                              ({"contacts": (1, 4)}, "weak_grasp")):
            def damage(engine):
                engine.signals = replace(engine.signals, **changes)

            with self.subTest(code=code), MultiArmCutEnv("fake", max_steps=1) as env:
                env.reset()
                with patch.object(_FakeEngine, "tick", damage):
                    _, reward, term, trunc, info = env.step(JawAction("psm2", .5))
                self.assertEqual((reward, term, trunc), (-1., True, False))
                self.assertEqual(info["safety_code"], code)
                self.assertEqual(info["action_applied"], (False, True, False, False))
                self.assertEqual(env.score_episode().failure_reason, code)
                with self.assertRaises(RuntimeError):
                    env.step(PAN)
                env.reset()
                self.assertEqual(env.step(PAN)[1:4], (0., False, True))
                self.assertEqual(env.score_episode().safety_vetoes, 0)
        with MultiArmCutEnv("fake") as env, patch.object(_FakeEngine, "write", return_value=False), \
                patch.object(_FakeEngine, "rollback", return_value=False):
            env.reset()
            _, _, term, _, info = env.step(PAN)
            self.assertTrue(term)
            self.assertEqual(info["safety_code"], "rollback_failed")

    def test_no_online_scorer_reads_even_on_last_step_or_nested_control(self):
        with MultiArmCutEnv(max_steps=1) as env:
            with patch.object(_Coupon, "score_structure", side_effect=AssertionError("online truth")) as read:
                with control_context():
                    env.reset()
                    with self.assertRaises(TruthReadInControl):
                        env.score_episode()
                    _, reward, _, truncated, info = env.step(PAN)
                    self.assertEqual((reward, truncated), (0., True))
                    self.assertEqual(set(info), INFO_KEYS)
                    self.assertEqual(set(info["safety"]), {"allowed", "code", "rolled_back"})
                    self.assertEqual(info["reward_mode"], "safety_only")
                    self.assertEqual(info["task_scoring"], "score_episode_after_end")
                    with self.assertRaises(TruthReadInControl):
                        env.score_episode()
                read.assert_not_called()
            self.assertFalse(env.score_episode().verified_done)
            with control_context(), self.assertRaises(TruthReadInControl):
                env.score_episode()

    def test_hidden_damage_changes_only_independent_outcome(self):
        def run():
            with MultiArmCutEnv() as env:
                env.reset()
                stream = []
                for action in complete_trace():
                    obs, reward, term, trunc, info = env.step(action)
                    info.pop("timing_ms")
                    stream.append((pixels_and_encoders(obs), reward, term, trunc, info))
                self.assertTrue(term and not trunc)
                return stream, env.score_episode()

        good, score = run()
        self.assertTrue(score.verified_done)
        bite = _Coupon._bite

        def gap(engine):
            bite(engine)
            engine.sheet.broken = frozenset()

        with patch.object(_Coupon, "_bite", gap):
            same, failed = run()
        self.assertEqual(good, same)
        self.assertEqual(failed.cut_mm, 0.)
        self.assertFalse(failed.verified_done)


class DemoTests(unittest.TestCase):
    def test_all_scenarios_and_recorded_terminal_verdicts(self):
        with TemporaryDirectory(dir=Path.cwd()) as root, redirect_stdout(StringIO()) as out:
            self.assertEqual(cli.main(["demo", "--all-scenarios", "--record", root]), 0)
            self.assertIn("relax_large: FAILED", out.getvalue())
            self.assertIn("nominal: DONE", out.getvalue())
            self.assertEqual(len(list(Path(root).iterdir())), len(SCENARIOS))
            for i, name in enumerate(SCENARIOS):
                folder = Path(root) / f"ep_{i:04d}"
                meta, arrays = read_episode(folder)
                self.assertEqual(meta["source"], "autonomous_simulation")
                self.assertEqual(meta["scenario"], name)
                self.assertEqual(meta["success"], name != "relax_large")
                self.assertEqual(meta["final_cut_mm"], 3. if name == "relax_large" else 9.)
                self.assertFalse(arrays["eval_verified_done"][:-1].any())
                self.assertEqual(arrays["action"].shape, (meta["steps"], 24))
                self.assertTrue(np.all(arrays["action_applied"].sum(axis=1) <= 1))
                self.assertNotIn("eval_cut_mm", load_training(folder))
            self.assertEqual(cli.main(["replay", str(Path(root) / "ep_0000")]), 0)

    def test_perspective_rgbd_requires_a_contiguous_visible_gap_and_tool(self):
        # Calibrated synthetic image for the live estimator, not a simulator result.
        rgb = np.zeros((100, 100, 3), np.uint8)
        depth = np.full((100, 100), .1, np.float32)
        rgb[15:76, 35:66] = (219, 107, 122)
        along = np.array([0., -1., 0.])
        tcp = np.eye(4)
        tcp[:3, 3] = [0., .010, .1]
        tcp[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        view = GuideView(np.eye(4), tcp, np.array([0., .0065, .1]), along,
                         np.array([1., 0., 0.]), 400., .3)
        estimator = PerspectiveCoupon()

        def fix():
            obs = SensorObservation(rgb, depth, np.zeros(48))
            return estimator.estimate(obs, camera_meta=view)

        self.assertEqual(fix().status, Status.VALID)
        self.assertEqual(fix().front_m, 0.)
        rgb[26:37, 50], depth[26:37, 50] = 0, .105
        self.assertAlmostEqual(fix().front_m, .003)
        depth[30, 50] = .3
        self.assertEqual(fix().status, Status.UNKNOWN)
        depth[30, 50] = .105
        rgb[50, 50], depth[50, 50] = 0, .105
        self.assertEqual(fix().status, Status.UNKNOWN)
        depth[:14] = 0
        self.assertEqual(fix().status, Status.OCCLUDED)

    def test_live_missing_optics_never_issues_a_blind_cut(self):
        @contextmanager
        def isolated(*args, **kwargs):
            backend = FakeBackend()
            try:
                yield backend
            finally:
                backend.close()

        arms = []
        write = _FakeEngine.write

        def track(engine, action):
            arms.append(action.arm)
            return write(engine, action)

        with patch("davinci_rcm.teleop.session.dedicated", isolated), patch.object(_FakeEngine, "write", track), \
                redirect_stdout(StringIO()) as out:
            self.assertEqual(cli.main(["demo", "--backend", "coppeliasim"]), 1)
        self.assertEqual(arms, ["ecm"] * 3)
        self.assertIn("camera_exhausted", out.getvalue())

    def test_examples_run_without_simulator(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        scripts = sorted(examples.glob("*.py"))
        self.assertEqual(len(scripts), 5)
        for script in scripts:
            with self.subTest(script=script.name), patch.object(sys, "argv", [str(script)]), \
                    redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()), \
                    patch("davinci_rcm.sim.coppelia._connect") as connect:
                runpy.run_path(str(script), run_name="__main__")
                connect.assert_not_called()
                self.assertTrue(output.getvalue().strip())
