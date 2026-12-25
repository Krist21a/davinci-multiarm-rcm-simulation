"""Real assets, offline lifecycle, staging and mocked CoppeliaSim transport."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from davinci_rcm.kinematics import ARMS, Rig, shaft_pose
from davinci_rcm.paths import Assets
from davinci_rcm.sim import Action, CoppeliaBackend, FakeBackend, JawAction, SensorObservation
from davinci_rcm.tissue.pbd import _edges


class AssetTests(unittest.TestCase):
    def test_resolve_and_deep_freeze(self):
        assets = Assets()
        self.assertTrue(assets.scene().is_file())
        self.assertIn("tissueCreate", assets.lua("tissue/tissue.lua"))
        self.assertTrue(assets.config("collision_pairs.json"))
        with self.assertRaises(TypeError):
            assets.config("rcm_config.json")[0]["joints"][0]["limits"][0] = 0
        with self.assertRaises(TypeError):
            assets.config("task/cut_task.json")["grasp"]["min_nodes"] = 0
        for bad in ("../config/rcm_config.json", assets.scene(), "..\\scenes\\file.ttt"):
            with self.assertRaises(ValueError):
                assets.path("config", bad)

    def test_scene_files_and_signed_anatomy_gate_match_archive(self):
        assets = Assets()
        # Immutable inputs from research-archive-2026. Never regenerate on mismatch.
        expected = {
            "si_articulated_verified": "8bff1b9e5af8c98a969d8ba6d6c2ea722c3e8070540439edeb84e27eda81c8d7",
            "endoscope_task": "df4b711f98816abd8e8f5c242a314a31770259b91b4d3ed45a2acaddc14ebff4",
            "foot_docking_rcm": "a48f396f319a9a9c3ebe214c00fcf7b0c04a99a7632504ed1e263e9fb7b2a743",
            "three_arm_rcm": "834ef47a3f4570e1a1f6901b32715eea33f797a8cadc92a62a6e0610ee889d9d",
        }
        for name, digest in expected.items():
            with self.subTest(scene=name), assets.scene(f"davinci_{name}.ttt").open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), digest)
        gate = assets.path("config", "task/fascia_benchmark.json")
        self.assertEqual(hashlib.sha256(gate.read_bytes()).hexdigest(),
                         "dc16c65dbfd9da80756c3d6e827d57ab3575af8db424c621c346abe0e3cd96e0")

    def test_third_party_geometry_and_licences_match_source_records(self):
        assets = Assets()
        for kind in ("instrument", "cannula"):
            base = Path("meshes", kind, "dvrk")
            source = assets.path("models", base / "SOURCE.json")
            files = json.loads(source.read_text(encoding="utf-8"))["files"]
            self.assertIn("LICENSE", files)
            for name, item in files.items():
                with self.subTest(kind=kind, name=name):
                    file = assets.path("models", base / name)
                    self.assertEqual(file.stat().st_size, item["bytes"])
                    self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), item["sha256"])

    def test_override_precedence(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, DAVINCI_RCM_ROOT=folder):
            self.assertEqual(Assets().root, Path(folder).resolve())
            self.assertTrue(Assets(Path(__file__).resolve().parents[1]).scene().is_file())


class FakeTests(unittest.TestCase):
    def test_lifecycle_and_deterministic_steps(self):
        b = FakeBackend()
        with self.assertRaises(RuntimeError):
            b.observe()
        self.assertFalse(b.step())
        initial = b.reset()
        self.assertEqual(len(b.encoder_names), 48)
        self.assertEqual(initial.joint_positions.size, 48)
        self.assertTrue(b.step(4))
        self.assertEqual(b.observe().rgb[0, 0, 0], 4)
        self.assertTrue(b.apply_action(Action("ecm", (1, 2, .081))))
        self.assertAlmostEqual(b.observe().joint_positions[-1], .081)
        self.assertTrue(b.apply_action(JawAction("psm3", .4)))
        q = b.observe().joint_positions
        self.assertAlmostEqual(q[b.encoder_names.index("psm3_joint10")], .2)
        np.testing.assert_array_equal(initial.joint_positions, b.reset().joint_positions)
        for n in (-1, 0, 1.5, True):
            with self.assertRaises(ValueError):
                b.step(n)
        b.close()
        b.close()
        self.assertFalse(b.apply_action(JawAction("psm3", .1)))

    def test_observation_is_detached_and_read_only(self):
        with FakeBackend() as backend:
            obs = backend.observe()
            for a in (obs.rgb, obs.depth_m, obs.joint_positions):
                self.assertFalse(a.flags.writeable)
                with self.assertRaises(ValueError):
                    a.setflags(write=True)
            for name in ("truth", "structure", "constraints", "cut_m", "nodes", "sim", "write"):
                self.assertFalse(hasattr(backend, name))
                self.assertFalse(hasattr(obs, name))
            with self.assertRaises(ValueError):
                SensorObservation(obs.rgb, np.full_like(obs.depth_m, np.nan), obs.joint_positions)


class RpcTests(unittest.TestCase):
    def test_lazy_constructor_and_bad_parameters(self):
        with patch("davinci_rcm.sim.coppelia._connect") as connect:
            CoppeliaBackend().close()
            for kwargs in (dict(port=0), dict(port=65536), dict(port=True), dict(host=" "),
                           dict(timeout=np.nan), dict(timeout=0), dict(scene="../wrong.ttt"),
                           dict(scene="unexpected.json")):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    CoppeliaBackend(**kwargs)
            connect.assert_not_called()

    def test_running_instance_never_replaced(self):
        with TemporaryDirectory() as folder, patch("davinci_rcm.sim.coppelia._connect") as connect:
            client = connect.return_value
            sim = client.require.return_value
            sim.simulation_stopped = 0
            sim.getSimulationState.return_value = 1
            with self.assertRaises(RuntimeError):
                CoppeliaBackend(stage_dir=folder).reset()
            sim.stopSimulation.assert_not_called()
            sim.loadScene.assert_not_called()
            sim.closeScene.assert_not_called()
            client.socket.close.assert_called_once_with(linger=0)
            client.context.term.assert_called_once()
            self.assertFalse(list(Path(folder).iterdir()))

    def test_partial_initialization_closes_staged_copy(self):
        with TemporaryDirectory() as folder, patch("davinci_rcm.sim.coppelia._connect") as connect:
            sim = connect.return_value.require.return_value
            sim.getSimulationState.return_value = sim.simulation_stopped
            sim.getObjectsInTree.return_value = []
            with self.assertRaises(KeyError):
                CoppeliaBackend(stage_dir=folder).reset()
            sim.closeScene.assert_called_once()
            sim.saveScene.assert_not_called()
            self.assertFalse(list(Path(folder).iterdir()))

    def test_staging_stepping_images_and_shielded_rpc(self):
        assets = Assets()
        rig = Rig(assets)
        client = Mock()
        sim = client.require.return_value
        sim.getSimulationState.return_value = sim.simulation_stopped
        aliases = ["RCMController", "EndoscopeCamera", "psm2_tcp", "psm2_joint8", "psm2_joint10"]
        aliases += [f"psm{i}_yaw_ref{k}_respondable_visual" for i in (1, 3) for k in (1, 2)]
        sim.getObjectsInTree.return_value = range(len(aliases))
        sim.getObjectAlias.side_effect = aliases.__getitem__
        prefix = 'CONFIG={}\nCOLLISION_PAIRS={}\nINSTRUMENTS={["articulation"]={}}\n'
        sim.getStringProperty.return_value = prefix + assets.lua("endoscope/rcm_controller.lua")

        def set_code(handle, key, text):
            sim.getStringProperty.return_value = text

        sim.setStringProperty.side_effect = set_code
        jaw = np.eye(4)
        jaw[:3, :3] = np.eye(3)[:, [1, 2, 0]]
        sim.getObjectMatrix.side_effect = lambda h, _: (jaw if h == 4 else np.eye(4))[:3].ravel().tolist()
        sim.getSimulationTime.side_effect = lambda: sim.step.call_count * .05
        sim.getVisionSensorImg.return_value = (bytes(range(12)), [2, 2])
        sim.getVisionSensorDepth.return_value = (b"depth", [2, 2])
        sim.unpackFloatTable.return_value = [1, 2, 3, 4]
        q = dict.fromkeys(rig.encoders, 0.)
        rows = []
        for arm in ARMS:
            c = rig.arms[arm]
            q[c["insertion_joint"]] = c["insertion_home"]
            target = [0, 0, c["insertion_home"]]
            rows.append(dict(arm=arm, target=target, clear=True, max_drift_m=0., drift_m=0., converged=True,
                             shaft=shaft_pose(c, target)[:3].ravel().tolist(),
                             wrist=dict(available=True, roll=0., pitch=0., yaw=0.)))
        table = [v for edge in _edges() for v in (*edge, 1)]

        def rpc(method, handle, *args):
            if method == "tissueCreate":
                return 336
            if method == "v1Encoders":
                return list(q.values())
            if method in ("v1Checks", "getRCMStats"):
                return rows
            if method == "tissueStats":
                return dict(exists=True, nodes=336, torn=0, median_strain=.08, grasped={"psm1": 3, "psm3": 3})
            if method == "tissueConstraints":
                return table
            if method == "setRCMTarget":
                rows[3]["target"] = list(args[1:])
                q["ecm_insertion_joint"] = args[3]
            return True

        sim.callScriptFunction.side_effect = rpc
        models = ("420172", "420179", "420093", "endoscope_camera")
        with (TemporaryDirectory() as folder,
              patch("davinci_rcm.sim.coppelia._connect", return_value=client),
              patch("davinci_rcm.sim.coppelia.identify_scene", return_value=models)):
            with CoppeliaBackend(stage_dir=folder) as b:
                staged = Path(sim.loadScene.call_args.args[0])
                self.assertNotEqual(staged, assets.scene())
                self.assertEqual(staged.read_bytes(), assets.scene().read_bytes())
                np.testing.assert_array_equal(b.observe().depth_m, [[3, 4], [1, 2]])
                before = sim.step.call_count
                self.assertTrue(b.step(3))
                self.assertEqual(sim.step.call_count, before + 3)
                self.assertTrue(b.apply_action(Action("ecm", (1, 0, .081))))
                self.assertAlmostEqual(b.observe().joint_positions[-1], .081)
                rows[0]["clear"] = False
                self.assertEqual(b.apply_action(Action("ecm", (2, 0, .081))).code, "collision")
                methods = [call.args[0] for call in sim.callScriptFunction.call_args_list]
                self.assertEqual(methods.count("setRCMTarget"), 1)
                self.assertLess(methods.index("v1Begin"), methods.index("setRCMTarget"))
                self.assertLess(methods.index("setRCMTarget"), methods.index("v1Commit"))
            self.assertFalse(staged.exists())
            sim.closeScene.assert_called_once()
            sim.saveScene.assert_not_called()
            sim.setStepping.assert_called_with(False)
            client.context.term.assert_called_once()
