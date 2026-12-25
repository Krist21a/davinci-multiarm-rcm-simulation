"""Key regression, guarded capture, episode integrity and real CLI dispatch."""

import hashlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from davinci_rcm import cli
from davinci_rcm.kinematics import ARMS, Rig, shaft_pose
from davinci_rcm.paths import Assets
from davinci_rcm.teleop.motion import Motion
from davinci_rcm.safety import SafetyDecision
from davinci_rcm.sim import FakeBackend, FakeSignals, OfflineBackend
from davinci_rcm.teleop import (ACTION_NAMES, Evaluation, TrajectoryRecorder, camera_info,
                                export_hdf5, export_lerobot_manifest, load_training, read_episode)
from davinci_rcm.teleop.console import Console, smoke
from davinci_rcm.teleop.controls import Input, Keys, assistance, camera_step, key_name, manual
from davinci_rcm.teleop.session import dedicated


class KeyboardTests(unittest.TestCase):
    def setUp(self):
        self.keys = Keys()
        self.keys.enable()
        self.tap('space')

    def tap(self, key):
        self.keys.press(key)
        self.keys.release(key)

    def test_windows_codes(self):
        self.assertEqual([key_name(i) for i in (87, 73, 16, 27, 9, 116, 38, 50, 0)],
                         ['w', 'i', 'shift', 'escape', 'tab', 'f5', 'up', '2', None])

    def test_two_hands_release_independently(self):
        self.keys.press('w')
        self.keys.press('o')
        self.assertEqual(self.keys.poll().held, {'w', 'o'})
        self.keys.release('w')
        self.assertEqual(self.keys.poll().held, {'o'})
        self.keys.release('o')
        self.assertFalse(self.keys.poll().held)

    def test_short_tap_between_steps(self):
        self.tap('e')
        self.assertEqual(self.keys.poll().held, {'e'})
        self.assertFalse(self.keys.poll().held)

    def test_open_close_never_repeats(self):
        for _ in range(20):
            self.keys.press('h')
        self.assertEqual(self.keys.poll().events, ('h',))
        self.keys.press('h')
        self.assertFalse(self.keys.poll().events)

    def test_stop_cancels_earlier_goal(self):
        for k in '21f0':
            self.tap(k)
        self.assertEqual(self.keys.poll().events, ('f', '0'))

    def test_focus_loss_drops_queue(self):
        self.keys.press('w')
        self.tap('h')
        self.tap('2')
        self.keys.blur()
        self.tap('o')
        self.assertTrue(self.keys.poll().paused)
        self.tap('space')
        cmd = self.keys.poll()
        self.assertFalse(cmd.paused or cmd.held or cmd.events)

    def test_escape_and_reset(self):
        self.tap('f5')
        self.assertFalse(self.keys.poll().reset)
        self.tap('escape')
        self.tap('f5')
        self.assertTrue(self.keys.poll().reset)
        self.assertFalse(self.keys.poll().reset)
        self.tap('space')
        self.assertTrue(self.keys.poll().paused)


class MotionTests(unittest.TestCase):
    def motion(self, k, left=True, wrist=False, holding=False):
        return manual(set(k), left, wrist, holding, np.eye(3), np.eye(3)[:,2], -np.eye(3)[:,0])

    def test_projection_sign_and_opposition(self):
        for k,left,vec in [('d', True, [-1,0,0]), ('w', True, [0,1,0]),
                           ('l', False, [-1,0,0]), ('i', False, [0,1,0]),
                           ('o', False, [0,0,1]), ('u', False, [0,0,-1]),
                           ('ad', True, [0,0,0])]:
            np.testing.assert_allclose(self.motion(k,left)[0], .0004*np.array(vec))

    def test_screen_rotates_with_camera(self):
        rot = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        dp, _ = manual({'w'}, True, False, False, rot, rot[:,2], rot[:,0])
        np.testing.assert_allclose(dp, [-.0004,0,0])

    def test_bounded_diagonal_and_fine_gain(self):
        self.assertAlmostEqual(np.linalg.norm(self.motion('wea')[0]), .0004)
        self.assertAlmostEqual(np.linalg.norm(self.motion(['w','shift'])[0]), .0001)
        self.assertAlmostEqual(np.linalg.norm(self.motion('w',holding=True)[0]), .0001)
        np.testing.assert_allclose(self.motion('r')[0], -self.motion('t')[0])

    def test_roll_and_pitch(self):
        self.assertGreater(self.motion('e',wrist=True)[1][0], 0)
        self.assertLess(self.motion('k',False,True)[1][1], 0)
        np.testing.assert_allclose(self.motion('o',False,True)[0], np.zeros(3))

    def test_ecm_deadband_and_bounds(self):
        q = [0., 5.95, .08]
        limits = np.array([6.,6.])
        self.assertIsNone(camera_step([0,1],q,limits,1600))
        yaw,pitch,z = camera_step([160,-160],q,limits,1600)
        self.assertLess(yaw,0)
        self.assertEqual((pitch,z), (6.,.08))


class PolicyTests(unittest.TestCase):
    def test_goals(self):
        for goal,left,right,expected in [
            ('off',True,False,'hold'), ('grip',False,False,'approach'),
            ('auto',False,True,'wait'), ('auto',True,False,'approach'),
            ('release',True,True,'release'), ('release',False,False,'retreat')]:
            self.assertEqual(assistance(goal,left,right,'ok',4),expected)

    def test_traction_is_bounded(self):
        for strain,budget,expected in [(0.,0,'budget'), (.01,1,'pull'), (.04,4,'hold'),
                                       (.26,4,'stop'), (float('nan'),4,'stop')]:
            with FakeBackend(initial=FakeSignals(median_strain=strain)) as backend:
                condition = backend.support_status(cutting=False).code
            self.assertEqual(assistance("auto", True, True, condition, budget), expected)



class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.backend = OfflineBackend()
        self.obs = self.backend.reset()
        self.addCleanup(self.backend.close)
        self.rec = TrajectoryRecorder(self.root, self.backend.encoder_names,
                                      camera_info(96, 40, metres_per_pixel=.00025), backend="synthetic")
        self.addCleanup(self.rec.abort)

    def append(self, t=0., action=None):
        return self.rec.record(self.obs, np.zeros(24) if action is None else action,
                               SafetyDecision(True, "pass", "ok"), Evaluation(0., .08, 0),
                               timestamp_s=t, applied=[False]*4)

    def episode(self):
        self.append()
        self.append(.05)
        return self.rec.finish()

    def test_automatic_timestamps_preserve_submillisecond_frames(self):
        # Windows Python 3.12's monotonic() can quantize distinct frames to 15.6 ms.
        with patch("davinci_rcm.teleop.recorder.perf_counter", side_effect=[10., 10.00025]):
            self.append(t=None)
            self.append(t=None)
        meta, arrays = read_episode(self.rec.finish())
        np.testing.assert_allclose(arrays["timestamps_s"], [0., .00025])
        self.assertAlmostEqual(meta["duration_s"], .00025)

    def test_empty_invalid_and_interrupted_episodes_are_never_published(self):
        with self.assertRaises(ValueError):
            self.rec.finish()
        for invalid in [np.zeros(23), np.full(24, np.nan), np.ones(24)*99]:
            with self.assertRaises(ValueError):
                self.append(action=invalid)
        self.append()
        with self.assertRaises(ValueError):
            self.append()
        with patch("davinci_rcm.teleop.recorder.os.rename", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.rec.finish()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_spool_truncation_detected_and_previous_episode_untouched(self):
        ep = self.episode()
        self.append()
        self.rec._streams["obs_qpos"].truncate(0)
        with self.assertRaises(OSError):
            self.rec.finish()
        self.assertEqual(list(self.root.iterdir()), [ep])
        self.assertEqual(read_episode(ep)[0]["steps"], 2)

    def test_f9_pause_and_f5_publish_then_start_a_new_episode(self):
        console = Console(self.backend, record=self.root, depth=False)
        keys = Keys()
        keys.enable()
        with redirect_stdout(StringIO()):
            for code in ("space", "f9", "f9", "escape", "f5"):
                keys.press(code)
                keys.release(code)
                console.tick(keys.poll())
            console.tick(Input(held=frozenset("w")))
            console.close()
            console.close()
        self.assertEqual([p.name for p in console.saved], ["ep_0000", "ep_0001"])
        meta, first = read_episode(console.saved[0])
        self.assertEqual(meta["steps"], 2)
        self.assertFalse(meta["depth_recorded"])
        self.assertNotIn("obs_depth_m", first)
        self.assertEqual(first["segment_start"].tolist(), [True, True])
        self.assertEqual(read_episode(console.saved[1])[0]["steps"], 1)

    def test_simultaneous_hands_partial_veto_and_unannotated_pre_observation(self):
        console = Console(self.backend, record=self.root)
        initial = console.obs
        console.tick(Input(events=("f", "h")))
        display = console.display()
        self.assertTrue(display["marks"])
        self.assertFalse(display["rgb"].flags.writeable)
        with redirect_stdout(StringIO()):
            console.close()
        meta, a = read_episode(console.saved[0])
        self.assertEqual(a["action_applied"][0].tolist(), [True, False, False, False])
        self.assertEqual(a["safety_codes"][0], "weak_grasp")
        self.assertTrue(a["safety_vetoed"][0])
        np.testing.assert_array_equal(a["obs_qpos"][0], initial.joint_positions)
        np.testing.assert_array_equal(a["obs_rgb"][0], initial.rgb)
        self.assertEqual(meta["action_names"], list(ACTION_NAMES))
        self.assertEqual(meta["encoder_names"], list(self.backend.encoder_names))
        self.assertNotEqual(initial.joint_positions.tolist(), console.obs.joint_positions.tolist())

    def test_calibrated_control_uses_home_geometry_and_keeps_capture_fov_fixed(self):
        rig = Rig(Assets())
        calib = {"ecm": np.eye(4)}
        for arm in ARMS[:3]:
            c = rig.arms[arm]
            base = shaft_pose(c, (0., 0., c["insertion_home"]))
            tip = base.copy()
            tip[:3, 3] += .43 * base[:3, 2]
            jaw = tip.copy()
            jaw[:3, :3] = tip[:3, [1, 2, 0]]
            calib[arm] = dict(signs=(1, 1, -1), frames=(base, base, tip, jaw))
        with FakeBackend() as fake:
            camera = camera_info(640, 480, fov_deg=21.)
            policy = Motion(rig, fake.observe(), camera, calib)
            status = fake.support_status(cutting=False)
            poses, vector = policy.plan(Input(held=frozenset(("d", "i", "left"))), fake.observe(), status)
            self.assertEqual([a.arm for a in poses], ["psm1", "psm2", "ecm"])
            self.assertAlmostEqual(vector[0], -.0001)
            self.assertAlmostEqual(vector[8], .0004)
            self.assertAlmostEqual(vector[21], .18)
            for pose in poses:
                self.assertTrue(fake.check_command(pose))
            np.testing.assert_allclose(policy.project(np.array([0., 0., 1.])), [320., 240.])
            self.assertIsNone(policy.project(np.array([0., 0., -1.])))

    def test_complete_keyboard_trace_requires_post_cut_closed_retreat(self):
        console = Console(self.backend, record=self.root)
        self.addCleanup(console.recorder.abort)

        def tap(event):
            console.tick(Input(events=(event,)))

        def advance(key, tenths):
            for _ in range(tenths // 4):
                console.tick(Input(held=frozenset([key])))
            for _ in range(tenths % 4):
                console.tick(Input(held=frozenset([key, "shift"])))

        tap("f")
        tap("2")
        for i in range(3):
            tap("h")
            advance("o", 60 if i == 0 else 34)
            tap("h")
            advance("u", 4)
        self.assertTrue(console.score.material_complete)
        self.assertFalse(console.score.verified_done)
        advance("u", 116)
        self.assertTrue(console.score.verified_done)
        with redirect_stdout(StringIO()):
            console.close()
        meta, a = read_episode(console.saved[0])
        self.assertEqual(meta["final_cut_mm"], 9.)
        self.assertEqual(meta["veto_count"], 0)
        self.assertTrue(meta["success"])
        self.assertFalse(a["eval_verified_done"][:-1].any())

    def test_sensor_loader_does_not_even_open_evaluation_arrays(self):
        ep = self.episode()
        opened = []
        original = np.lib.npyio.NpzFile.__getitem__

        def spy(archive, key):
            opened.append(key)
            return original(archive, key)

        with patch.object(np.lib.npyio.NpzFile, "__getitem__", spy):
            arrays = load_training(ep)
        self.assertEqual(set(arrays), {"obs_rgb", "obs_depth_m", "obs_qpos", "action"})
        self.assertCountEqual(opened, arrays.keys())

    def test_reject_semantic_mismatch_even_after_npz_is_rehashed(self):
        ep = self.episode()
        meta, arrays = read_episode(ep)
        for field, bad in (("action", np.zeros((2, 23))), ("obs_depth_m", np.ones((2, 40, 96))),
                           ("eval_torn", np.array([0, 1])), ("timestamps_s", np.zeros(2)),
                           ("safety_codes", np.array(["ok", "collision"], dtype="U64"))):
            with self.subTest(field=field):
                path = ep / "episode.npz"
                np.savez(path, **{**arrays, field: bad})
                meta["episode_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                (ep / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_episode(ep)

    def test_schema_camera_and_encoder_checks(self):
        ep = self.episode()
        meta = read_episode(ep)[0]
        for key, invalid in (("schema_version", 8), ("steps", 1), ("camera", {}),
                             ("encoder_names", ["same"]*48), ("action_names", list(reversed(ACTION_NAMES)))):
            (ep / "meta.json").write_text(json.dumps({**meta, key: invalid}), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_episode(ep)

    def test_cli_smoke_replay_contact_sheet_jsonl_and_tamper(self):
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(cli.main(["teleop", "--offline", "--smoke", "--record", str(self.root)]), 0)
            ep = self.root / "ep_0000"
            sheet, index = self.root / "frames.png", self.root / "index.jsonl"
            self.assertEqual(cli.main(["replay", str(ep), "--contact-sheet", str(sheet),
                                       "--export-jsonl", str(index)]), 0)
        self.assertIn("SHA-256 OK", output.getvalue())
        self.assertIn("Vetoed steps 1", output.getvalue())
        meta, arrays = read_episode(ep)
        self.assertEqual(meta["final_cut_mm"], 3.)
        self.assertFalse(meta["success"])
        self.assertEqual(arrays["obs_qpos"].shape, (29, 48))
        self.assertEqual(arrays["action"].shape, (29, 24))
        self.assertEqual(arrays["obs_rgb"].dtype, np.uint8)
        self.assertEqual(arrays["obs_depth_m"].dtype, np.float32)
        with Image.open(sheet) as image:
            self.assertEqual(image.size, (992, 630))
            image.verify()
        entry = json.loads(index.read_text(encoding="utf-8"))
        self.assertEqual(entry["npz"], "ep_0000/episode.npz")
        self.assertEqual(set(entry["observation_keys"]), {"obs_rgb", "obs_depth_m", "obs_qpos"})
        with (ep / "episode.npz").open("ab") as file:
            file.write(b"truncated or tampered")
        with redirect_stderr(StringIO()) as error:
            self.assertEqual(cli.main(["replay", str(ep)]), 1)
        self.assertIn("SHA-256 mismatch", error.getvalue())

    def test_cross_volume_jsonl_uses_absolute_posix_path(self):
        episode = self.episode()
        target = self.root / "different-volume.jsonl"
        with patch("davinci_rcm.teleop.export.os.path.relpath", side_effect=ValueError("different drives")):
            export_lerobot_manifest([episode], target)
        row = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(row["npz"], (episode / "episode.npz").resolve().as_posix())

    def test_exports_refuse_overwrite_and_incompatible_streams(self):
        ep = self.episode()
        with self.assertRaises(FileExistsError):
            export_lerobot_manifest([ep], ep / "episode.npz")
        with redirect_stdout(StringIO()):
            other = smoke(self.root, depth=False)
        dest = self.root / "bad.jsonl"
        with self.assertRaises(ValueError):
            export_lerobot_manifest([ep, other], dest)
        self.assertFalse(dest.exists())

    def test_optional_hdf5_or_explicit_install_hint(self):
        ep, other = self.episode(), self.episode()
        out = self.root / "demos.h5"
        with patch.dict(sys.modules, {"h5py": None}):
            with self.assertRaisesRegex(RuntimeError, r"pip install davinci-rcm\[export\]"):
                export_hdf5([ep], out)
        try:
            import h5py
        except ImportError:
            with redirect_stderr(StringIO()) as error, redirect_stdout(StringIO()):
                self.assertEqual(cli.main(["replay", str(ep), "--export-hdf5", str(out)]), 1)
            self.assertIn("pip install davinci-rcm[export]", error.getvalue())
            self.assertFalse(out.exists())
        else:
            export_hdf5([ep, other], out)
            with h5py.File(out) as file:
                self.assertEqual(file["data"].attrs["total"], 4)
                for i in range(2):
                    demo = file[f"data/demo_{i}"]
                    self.assertEqual(set(demo["obs"]), {"rgb", "depth_m", "qpos"})
                    self.assertEqual(demo["actions"].shape, (2, 24))
                    self.assertIn("strain", demo["eval"])

    def test_port_conflict_never_launches_or_attaches(self):
        args = SimpleNamespace(exe=sys.executable, port=25670, offline=False)
        with patch("davinci_rcm.teleop.session._listening", side_effect=[False, True]), \
                patch("davinci_rcm.teleop.session.subprocess.Popen") as spawn:
            with self.assertRaises(RuntimeError), dedicated(args, Event()):
                self.fail("port conflict")
            spawn.assert_not_called()

    def test_console_theme_drops_legacy_navy_cyan_and_renders(self):
        from davinci_rcm.teleop.panel import ConsoleWindow, THEME

        legacy = {"#0d1923", "#122634", "#8ee8d2", "#80e7d0", "#122133", "#aef1e3"}
        self.assertTrue(legacy.isdisjoint({v.lower() for v in THEME.values()}))

        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk display unavailable: {exc}")
        root.withdraw()
        try:
            view = ConsoleWindow(root, offline=True)
            sample = dict(
                rgb=np.zeros((40, 96, 3), dtype=np.uint8),
                marks={"tip": (30, 17), "front": (52, 23)},
                recording=True,
                steps=12,
                wrist=True,
                goal="auto",
                follow="hands",
                decision="ok",
                score=SimpleNamespace(cut_mm=4.5, torn=0, median_strain=0.072),
                fault=False,
            )
            view.render(sample, paused=False)
            view.render(sample, paused=True)
            root.update_idletasks()
            self.assertIn("REC", view.rec_lbl.cget("text"))
            self.assertEqual(view.cut_val.cget("text"), "4.5")
        finally:
            root.destroy()

    def test_console_display_telemetry_and_bounds(self):
        backend = OfflineBackend()
        try:
            console = Console(backend, record=self.root)
            try:
                # Trigger an initial weak-grasp veto before bilateral support is established.
                console.tick(Input(events=("h",)), timestamp_s=0.0)
                for i in range(1, 70):
                    console.tick(Input(events=()), timestamp_s=i / 20.0)
                snap = console.display()
            finally:
                console.close()
        finally:
            backend.close()
        self.assertEqual([row["arm"] for row in snap["arms"]], ["psm1", "psm2", "psm3", "ecm"])
        for row in snap["arms"][:3]:
            self.assertGreaterEqual(row["jaw_ratio"], 0.0)
            self.assertLessEqual(row["jaw_ratio"], 1.0)
            self.assertIsNotNone(row["jaw_deg"])
        self.assertIsNone(snap["arms"][3]["jaw_ratio"])
        self.assertLessEqual(len(snap["strain_history"]), 60)
        self.assertGreater(len(snap["strain_history"]), 0)
        self.assertLessEqual(len(snap["events"]), 8)
        self.assertTrue(any(not ev["allowed"] for ev in snap["events"]))
        self.assertGreaterEqual(snap["veto_count"], 1)

    def test_web_workstation_endpoints_csrf_and_palette(self):
        from urllib.error import HTTPError
        from urllib.request import Request, urlopen
        from davinci_rcm.teleop.web import UI_HTML_PATH, WebConsoleServer

        html_src = UI_HTML_PATH.read_text(encoding="utf-8").lower()
        for legacy in ("#07111c", "#0c1b2a", "#14263b", "#0d1923", "#122634", "#22d3ee", "#06b6d4", "#8ee8d2"):
            self.assertNotIn(legacy, html_src)

        keys = Keys()
        keys.enable()
        stopped = Event()
        rgb = np.full((40, 96, 3), 80, dtype=np.uint8)
        sample = dict(
            rgb=rgb,
            marks={"tip": (30.5, 17.0), "front": (52.0, 23.0)},
            recording=False,
            steps=5,
            wrist=False,
            goal="auto",
            follow="hands",
            decision="ok",
            decision_reason="checks passed",
            decision_allowed=True,
            decision_rolled_back=False,
            veto_count=0,
            score=SimpleNamespace(cut_mm=3.0, target_mm=9.0, overcut_mm=0.0, torn=0,
                                  verified_done=False, median_strain=0.08,
                                  failure_reason=None, safety_vetoes=0),
            arms=[{"arm": "psm1", "model": "420172", "depth_mm": 135.0, "depth_ratio": 0.5,
                   "jaw_ratio": 0.2, "jaw_deg": 12.0, "committed": True}],
            strain_history=[0.07, 0.08],
            events=[{"step": 5, "arms": ["psm1"], "code": "ok", "reason": "checks passed",
                     "allowed": True, "rolled_back": False}],
            fault=False,
            saved=None,
        )

        with WebConsoleServer(keys=keys, offline=True, port=0, initial_frame=sample,
                              paused=True, on_shutdown=stopped.set) as server:
            self.assertTrue(server.url.startswith("http://127.0.0.1:"))

            with urlopen(server.url, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = resp.read().decode("utf-8")
                self.assertIn(server.token, body)
                self.assertIn("da Vinci RCM", body)

            with urlopen(server.url + "api/state", timeout=5) as resp:
                state = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(state["score"]["cut_mm"], 3.0)
                self.assertEqual(state["arms"][0]["arm"], "psm1")
                self.assertEqual(state["strain_history"], [0.07, 0.08])
                self.assertEqual(state["events"][0]["code"], "ok")

            for route in ("api/frame", "api/frame.jpg"):
                with urlopen(server.url + route, timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    raw = resp.read()
                    with Image.open(BytesIO(raw)) as img:
                        self.assertEqual(img.size, (96, 40))

            # Missing/invalid CSRF token must be rejected with 403
            bad_req = Request(server.url + "api/action",
                              data=json.dumps({"action": "toggle_pause"}).encode("utf-8"),
                              headers={"Content-Type": "application/json"},
                              method="POST")
            with self.assertRaises(HTTPError) as ctx:
                urlopen(bad_req, timeout=5)
            self.assertEqual(ctx.exception.code, 403)

            def post(path, payload):
                req = Request(server.url + path,
                              data=json.dumps(payload).encode("utf-8"),
                              headers={"Content-Type": "application/json",
                                       "X-Davinci-Token": server.token},
                              method="POST")
                with urlopen(req, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    return json.loads(r.read().decode("utf-8"))

            res = post("api/action", {"action": "toggle_pause"})
            self.assertFalse(res["paused"])
            post("api/action", {"action": "set_goal", "value": "auto"})
            post("api/action", {"action": "set_follow", "value": "cut"})
            post("api/action", {"action": "toggle_wrist"})
            post("api/key", {"type": "down", "code": "KeyW"})
            post("api/key", {"type": "up", "code": "KeyW"})
            cmd = keys.poll()
            self.assertIn("2", cmd.events)
            self.assertIn("5", cmd.events)
            self.assertIn("tab", cmd.events)
            self.assertIn("w", cmd.held)

            post("api/key", {"type": "blur"})
            self.assertTrue(keys.paused)
            post("api/action", {"action": "reset"})
            self.assertTrue(keys.poll().reset)
            post("api/action", {"action": "shutdown"})
            self.assertTrue(stopped.is_set())

    def test_cli_teleop_help_lists_web_ui_flags(self):
        with redirect_stdout(StringIO()) as out:
            with self.assertRaises(SystemExit) as ctx:
                cli.main(["teleop", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        text = out.getvalue()
        for flag in ("--ui", "--ui-port", "--no-browser"):
            self.assertIn(flag, text)
