"""Lazy ZeroMQ adapter for a dedicated, stopped CoppeliaSim instance."""

import shutil
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..kinematics import ARMS, rcm_error, within_limits
from ..kinematics.rcm import number
from ..paths import Assets, freeze
from ..safety import JawAction
from ..safety.shield import Readings
from ..tissue import damage_extent, sheet_spec
from ..tissue.pbd import NU, NV
from .backend import SensorObservation, SimBackend
from .scene import controller, identify_scene, matrix


def _connect(host, port):
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient

    return RemoteAPIClient(host=host, port=port)


class CoppeliaBackend(SimBackend):
    """Connect on reset only. The dedicated simulator must share the staging filesystem."""

    def __init__(self, *, host="localhost", port=23000, timeout=10.0, stage_dir=None, root=None,
                 scene="davinci_si_articulated_verified.ttt", teleop=False):
        if not isinstance(host, str) or not host.strip() or any(c.isspace() or c in "/:" for c in host):
            raise ValueError("Invalid RPC host")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid RPC port")
        if not number(timeout) or not 0.001 <= timeout <= 2147483:
            raise ValueError("Invalid RPC timeout")
        stage = Path(stage_dir if stage_dir is not None else tempfile.gettempdir()).resolve()
        if not str(stage).isascii() or not stage.is_dir():
            raise ValueError("The simulator needs an existing ASCII staging directory")

        self.__calibration = {}

        def factory(assets, rig):
            engine = _CoppeliaEngine(assets, rig, host, port, timeout, stage, scene)
            if teleop:
                self.__calibration.clear()
                engine.calibration = self.__calibration
            return engine

        super().__init__(factory, root=root)
        # Check resource containment before opening a socket.
        Assets(root).scene(scene)

    @property
    def home_calibration(self):
        """Robot-only home frames and optics. No runtime TCP or sheet state."""
        if not self.__calibration:
            raise RuntimeError("No home calibration")
        return freeze(self.__calibration)


class _CoppeliaEngine:
    calibration = None

    def __init__(self, assets, rig, host, port, timeout, stage, scene):
        self.assets, self.rig = assets, rig
        self.host, self.port, self.timeout = host, port, timeout
        self.stage, self.scene = stage, assets.scene(scene)
        self.stack = ExitStack()

    def open(self):
        folder = self.stack.enter_context(tempfile.TemporaryDirectory(prefix="rcm-", dir=self.stage))
        staged = Path(folder) / "scene.ttt"
        shutil.copyfile(self.scene, staged)
        client = _connect(self.host, self.port)
        self.stack.callback(client.context.term)
        self.stack.callback(client.socket.close, linger=0)
        client.socket.LINGER = 0
        client.socket.SNDTIMEO = client.socket.RCVTIMEO = int(self.timeout * 1000)
        sim = self.sim = client.require("sim")
        if sim.getSimulationState() != sim.simulation_stopped:
            raise RuntimeError("Refusing to replace a running simulation")
        sim.loadScene(str(staged))
        self.stack.callback(sim.closeScene)
        self.by = {sim.getObjectAlias(h): h for h in sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0)}
        self.ctrl = self.by["RCMController"]
        self.cam = self.by[self.assets.config("endoscope/endoscope.json")["camera"]["alias"]]
        code = controller(self.assets, sim.getStringProperty(self.ctrl, "code"))
        self.models = identify_scene(sim, self.by, self.assets, self.rig, self.cam)
        sim.setStringProperty(self.ctrl, "code", code)
        if sim.getStringProperty(self.ctrl, "code").replace("\r\n", "\n") != code:
            raise RuntimeError("Controller readback mismatch")

        self.stack.callback(sim.setStepping, False)
        sim.setStepping(True)
        realtime = sim.getBoolParam(sim.boolparam_realtime_simulation)
        self.stack.callback(sim.setBoolParam, sim.boolparam_realtime_simulation, realtime)
        sim.setBoolParam(sim.boolparam_realtime_simulation, False)
        self.stack.callback(self._stop)
        sim.startSimulation()
        sim.step()
        if self.call("homeRCM") is not True:
            raise RuntimeError("Homing refused")
        self.call("hold")
        if self.calibration is not None:
            self._calibrate()
        self._place_coupon()

    def _calibrate(self):
        sim = self.sim
        param = sim.visionfloatparam_perspective_angle
        sim.setObjectFloatParam(self.cam, param, float(np.deg2rad(21.)))
        self.calibration["fov_deg"] = float(np.rad2deg(sim.getObjectFloatParam(self.cam, param)))
        self.calibration["ecm"] = matrix(sim, self.cam).tolist()
        for i, arm in enumerate(ARMS[:3], 1):
            self.calibration[arm] = {
                "signs": self.call("v1WristSigns", i),
                "frames": [matrix(sim, self.by[arm + suffix]).tolist()
                           for suffix in ("_joint9", "_wrist_yaw_joint", "_tcp", "_joint10")],
            }

    def _place_coupon(self):
        tcp = matrix(self.sim, self.by["psm2_tcp"])
        shaft = matrix(self.sim, self.by["psm2_joint8"])
        jaw = matrix(self.sim, self.by["psm2_joint10"])
        spec = sheet_spec(tcp[:3, 3], shaft[:3, 2], jaw[:3, 2])
        if self.call("tissueCreate", spec) != NU * NV:
            raise RuntimeError("Coupon creation failed")
        grip = self.assets.config("task/bilateral_grip_v1.json")
        for i in (1, 3):
            faces = [self.by[f"psm{i}_yaw_ref{k}_respondable_visual"] for k in (1, 2)]
            if self.call("configureContact", i, *faces, grip["layer_m"], grip["friction"]) is not True:
                raise RuntimeError("Bilateral contact configuration refused")
        self.sim.step()

    def call(self, name, *args):
        return self.sim.callScriptFunction(name, self.ctrl, *args)

    def observe(self):
        s = self.sim
        s.handleVisionSensor(self.cam)
        rgb, res = s.getVisionSensorImg(self.cam)
        depth, size = s.getVisionSensorDepth(self.cam, 1)
        if tuple(size) != tuple(res):
            raise ValueError("Unregistered depth image")
        w, h = res
        return SensorObservation(np.frombuffer(rgb, np.uint8).reshape(h, w, 3)[::-1],
                                 np.asarray(s.unpackFloatTable(depth), np.float32).reshape(h, w)[::-1],
                                 np.asarray(self.call("v1Encoders"), np.float64))

    def structure(self):
        stats = self.call("tissueStats")
        if stats["exists"] is not True or stats["nodes"] != NU * NV:
            raise ValueError("Missing PBD coupon")
        return dict(grasped=stats["grasped"], torn=stats["torn"], median_strain=stats["median_strain"],
                    cut_m=damage_extent(self.call("tissueConstraints")))

    def score_structure(self):
        stats = self.call("tissueStats")
        if stats["exists"] is not True or stats["nodes"] != NU * NV:
            raise ValueError("Missing PBD coupon")
        return dict(constraints=self.call("tissueConstraints"), torn=stats["torn"],
                    median_strain=stats["median_strain"])

    def readings(self):
        q = dict(zip(self.rig.encoders, self.call("v1Encoders"), strict=True))
        drifts, clear, valid = [], True, all(number(x) for x in q.values())
        for a, row in zip(ARMS, self.call("v1Checks"), strict=True):
            config = self.rig.arms[a]
            if (row["arm"] != a or type(row["clear"]) is not bool
                    or row["converged"] is not True or not number(row["drift_m"]) or row["drift_m"] < 0):
                raise ValueError("Invalid collision readback")
            clear &= row["clear"]
            setup = config["joints"]
            valid &= within_limits([q[j["name"]] for j in setup], [j["limits"] for j in setup])
            target = list(row["target"])
            if a != "ecm":
                wrist = row["wrist"]
                if wrist["available"] is not True:
                    raise ValueError("Missing wrist")
                target.extend(wrist[k] for k in ("roll", "pitch", "yaw"))
                jaw = [q[name] for name in config["grip_joints"]]
                valid &= within_limits(jaw, [(0, self.rig.jaw_limit(a) / 2)] * 2)
                valid &= abs(jaw[0] - jaw[1]) < 1e-7
            valid &= within_limits(target, self.rig.limits(a))
            insertion = q[config["insertion_joint"]]
            valid &= number(insertion) and abs(insertion - target[2]) < 1e-7
            shaft = np.asarray(row["shaft"]).reshape(3, 4)
            drift = rcm_error(config["rcm_world"], shaft[:, 3], shaft[:, 2])
            if not number(row["max_drift_m"]) or row["max_drift_m"] < 0:
                raise ValueError("Invalid RCM readback")
            drifts.append(max(drift, row["max_drift_m"], row["drift_m"]))
        return Readings(bool(valid), clear, tuple(drifts), self.models)

    def begin(self, action):
        return self.call("v1Begin", ARMS.index(action.arm) + 1, isinstance(action, JawAction))

    def write(self, action):
        i = ARMS.index(action.arm) + 1
        if isinstance(action, JawAction):
            if self.call("setGrip", i, float(action.opening_rad) / 2) is not True:
                return False
            actual = self.call("getWristState", i)["jaw"]
            return number(actual) and abs(actual - action.opening_rad) < 1e-7
        method = "setRCMTarget" if action.arm == "ecm" else "setToolPose"
        if self.call(method, i, *map(float, action.target)) is not True:
            return False
        actual = list(self.call("getRCMStats")[i - 1]["target"])
        if action.arm != "ecm":
            wrist = self.call("getWristState", i)
            actual.extend(wrist[k] for k in ("roll", "pitch", "yaw"))
        return len(actual) == len(action.target) and all(
            number(x) and abs(x - y) < 1e-7 for x, y in zip(actual, action.target, strict=True)
        )

    def rollback(self):
        return self.call("v1Rollback")

    def commit(self):
        return self.call("v1Commit")

    def tick(self):
        before = self.sim.getSimulationTime()
        self.sim.step()
        after = self.sim.getSimulationTime()
        if not number(before) or not number(after) or after <= before:
            raise RuntimeError("Simulator did not advance")

    def _stop(self):
        sim = self.sim
        if sim.getSimulationState() != sim.simulation_stopped:
            sim.stopSimulation()
            deadline = time.monotonic() + self.timeout
            while sim.getSimulationState() != sim.simulation_stopped:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Simulation stop timed out")
                sim.step()

    def close(self):
        self.stack.close()
