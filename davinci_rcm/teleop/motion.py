"""Camera-relative teleop based on home calibration and encoder/command history."""

import numpy as np

from ..kinematics import shaft_pose, tool_pose_fk
from ..safety import Action, JawAction
from .controls import assistance, camera_step, manual
from .schema import ACTION_NAMES, ARMS, GOALS


class Motion:
    """A reset-bound policy. No simulator handle, evaluator or tissue coordinates."""

    def __init__(self, rig, obs, camera, calibration=None):
        self.rig, self.camera = rig, camera
        self.offline = calibration is None
        self.wrist, self.goal, self.follow = False, "off", "fixed"
        self.remaining = rig.task["budgets"]["retract_adjust_attempts"]
        self.settle = self.moves = self.primary_moves = 0
        self.primary_approach = self.cutting = False
        self.assist = "hold"
        self.targets, self.frames, self.initial = {}, {}, {}
        self.signs = {}
        for arm in ARMS:
            self.targets[arm] = np.zeros(3 if arm == "ecm" else 6)
        self._sense(obs)
        if self.offline:
            self.outward = np.array([1., 0., 0.])
            return
        for arm in ARMS:
            shaft = shaft_pose(rig.arms[arm], self.targets[arm][:3])
            if arm == "ecm":
                self.optics = np.linalg.inv(shaft) @ np.array(calibration[arm])
                continue
            self.signs[arm] = np.asarray(calibration[arm]["signs"])
            if self.signs[arm].shape != (3,) or not np.isin(self.signs[arm], (-1, 1)).all():
                raise ValueError("Invalid wrist calibration")
            self.initial[arm] = self.targets[arm][3:].copy()
            pitch, yaw, tip, jaw = map(np.asarray, calibration[arm]["frames"])
            self.frames[arm] = (np.linalg.inv(shaft) @ pitch, np.linalg.inv(pitch) @ yaw,
                                np.linalg.inv(yaw) @ tip)
            if arm == "psm2":
                axis = shaft[:3, 2]
                transverse = jaw[:3, 2] - axis * (jaw[:3, 2] @ axis)
                if np.linalg.norm(transverse) < 1e-8:
                    raise ValueError("Degenerate home guide")
                self.outward = transverse / np.linalg.norm(transverse)
                # Nominal setup marks on the calibrated work plane, no deformed mesh feedback.
                self.guide_axis = axis.copy()
                self.centre = tip[:3, 3] + .009 * axis

    def _sense(self, obs):
        q = dict(zip(self.rig.encoders, obs.joint_positions, strict=True))
        self.jaws = {}
        for arm, target in self.targets.items():
            config = self.rig.arms[arm]
            target[2] = q[config["insertion_joint"]]
            if arm != "ecm":
                target[3:] = [q[arm + name] for name in ("_joint8", "_joint9", "_wrist_yaw_joint")]
                self.jaws[arm] = sum(q[k] for k in config["grip_joints"])

    def _pose(self, arm, target=None):
        q = self.targets[arm] if target is None else target
        if self.offline:
            pose = np.eye(4)
            pose[:3, 3] = (q[0] * .002, q[1] * .002, q[2])
            return pose
        config = self.rig.arms[arm]
        if arm == "ecm":
            return shaft_pose(config, q) @ self.optics
        relative = np.r_[q[:3], q[3:] - self.initial[arm]]
        return tool_pose_fk(config, relative, *self.frames[arm])

    def _translate(self, arm, delta):
        q = self.targets[arm]
        origin = self._pose(arm)[:3, 3]
        jac = np.empty((3, 3))
        for i, epsilon in enumerate((1e-4, 1e-4, 1e-7)):
            if q[i] + epsilon > self.rig.limits(arm)[i][1]:
                epsilon = -epsilon
            trial = q.copy()
            trial[i] += epsilon
            jac[:, i] = (self._pose(arm, trial)[:3, 3] - origin) / epsilon
        # Inversion computes a request only. The shield owns all admission checks.
        return np.linalg.solve(jac, delta)

    def _move(self, arm, delta, wrist):
        q = self.targets[arm].copy()
        if np.any(delta):
            q[:3] += self._translate(arm, delta)
        q[3:] = q[3:] * self.signs.get(arm, 1) + wrist
        self.vector[self._slot(arm):self._slot(arm)+6] = np.r_[delta, wrist]
        return Action(arm, tuple(map(float, q)))

    @staticmethod
    def _slot(arm):
        return ARMS.index(arm) * 7

    def _jaw(self, arm, opening):
        self.vector[self._slot(arm)+6] = opening - self.jaws[arm]
        return JawAction(arm, opening)

    def approach(self, arm):
        if self.offline:
            return None
        mark = self.centre + (.0105 if arm == "psm3" else -.0105) * self.outward
        delta = mark - self._pose(arm)[:3, 3]
        distance = np.linalg.norm(delta)
        if distance <= .0002:
            return None
        return self._move(arm, delta * min(1., .001 / distance), np.zeros(3))

    def _assist(self, support, left, right):
        self.assist = assistance(self.goal, left, right, support.code, self.remaining)
        if self.settle:
            self.settle -= 1
            return None
        if self.assist == "release" or (self.assist == "retreat" and self.jaws["psm3"] < .05):
            return self._jaw("psm3", 1.)
        if self.assist == "retreat":
            self.goal = "off"
            q = self.targets["psm3"]
            home = np.r_[0., 0., self.rig.arms["psm3"]["insertion_home"],
                         self.initial.get("psm3", np.zeros(3))]
            self.vector[14:17] = self._pose("psm3", home)[:3, 3] - self._pose("psm3")[:3, 3]
            self.vector[17:20] = (home[3:] - q[3:]) * self.signs.get("psm3", 1)
            home[3:] *= self.signs.get("psm3", 1)
            return Action("psm3", tuple(map(float, home)))
        if self.assist == "approach":
            self.moves += 1
            if self.moves > 16:
                self.goal, self.assist = "off", "budget"
                return None
            if self.jaws["psm3"] < .05:
                return self._jaw("psm3", 1.)
            move = self.approach("psm3")
            if move:
                return move
            self.settle = 2
            return self._jaw("psm3", 0. if self.offline else .009)
        if self.assist == "pull":
            self.remaining -= 1
            self.settle = 4
            direction = np.array([0., 0., -1.]) if self.offline else self.outward
            return self._move("psm3", direction * self.rig.task["cut"]["retract_step_m"], np.zeros(3))

    def project(self, point):
        if self.offline:
            return None
        cam = self._pose("ecm")
        x, y, z = cam[:3, :3].T @ (point - cam[:3, 3])
        if z <= 0:
            return None
        return (self.camera["cx"] - self.camera["fx"] * x / z,
                self.camera["cy"] - self.camera["fy"] * y / z)

    def _camera(self, keys):
        q = self.targets["ecm"]
        limits = np.array([pair[1] for pair in self.rig.limits("ecm")[:2]])
        pan = np.array([int("left" in keys) - int("right" in keys),
                        int("up" in keys) - int("down" in keys)])
        if pan.any():
            self.follow = "fixed"
            dest = [*np.clip(q[:2] + .18 * pan, -limits, limits), q[2]]
        elif self.follow == "home":
            self.follow = "fixed"
            dest = [0., 4.9, .08]
        elif self.follow != "fixed" and not self.offline:
            point = self._pose("psm2")[:3, 3]
            if self.follow == "field":
                point = .5 * (point + self._pose("psm1")[:3, 3])
            pixel = self.project(point)
            if pixel is None:
                self.follow = "fixed"
                return None
            err = np.subtract(pixel, [self.camera["cx"], self.camera["cy"]])
            dest = camera_step(err, q, limits, self.camera["fx"])
            if dest is None:
                return None
        else:
            return None
        self.vector[21:23] = dest[:2] - q[:2]
        return Action("ecm", tuple(map(float, dest)))

    def plan(self, keys, obs, support):
        self._sense(obs)
        self.vector = np.zeros(len(ACTION_NAMES))
        for key in keys.events:
            if key in ("0", "1", "2", "3"):
                self.goal = GOALS[int(key)]
                self.moves = self.settle = 0
            elif key in ("4", "5", "6"):
                self.follow = {"4": "field", "5": "cut", "6": "home"}[key]
            elif key == "tab":
                self.wrist = not self.wrist
            elif key == "g":
                self.primary_approach = not self.primary_approach
                self.primary_moves = 0
        self.vector[-1] = GOALS.index(self.goal)
        left = support.code not in ("slip_psm1", "slip_both")
        right = support.code not in ("slip_psm3", "slip_both")
        requests = []
        for arm, toggle in (("psm1", "f"), ("psm2", "h")):
            first = arm == "psm1"
            if toggle in keys.events:
                close = .011 if first and not self.offline else 0.
                requests.append(self._jaw(arm, close if self.jaws[arm] > .05 else 1.))
                if first:
                    self.primary_approach = False
                continue
            dp, dr = manual(keys.held, first, self.wrist, first and left, self._pose("ecm")[:3, :3],
                            self._pose(arm)[:3, 2], -self.outward)
            if np.any(dp) or np.any(dr):
                requests.append(self._move(arm, dp, dr))
                if first:
                    self.primary_approach = False
            elif first and self.primary_approach:
                self.primary_moves += 1
                can_move = self.jaws[arm] > .05 and not left and self.primary_moves <= 16
                move = self.approach(arm) if can_move else None
                if move:
                    requests.append(move)
                else:
                    self.primary_approach = False
        if ("f" not in keys.events and "h" not in keys.events
                and not (right and self.goal == "auto" and not keys.held.isdisjoint("qweasdrt"))):
            requests.append(self._assist(support, left, right))
        requests.append(self._camera(keys.held))
        return [a for a in requests if a is not None], self.vector

    def guide_view(self, obs):
        """Transport the nominal guide and camera using robot calibration only."""
        from ..perception.guide import GuideView

        self._sense(obs)
        return GuideView(self._pose("ecm"), self._pose("psm2"),
                         self.centre - .007 * self.guide_axis, self.guide_axis,
                         self.outward, self.camera["fx"], self.camera["far_m"])

    def encode_request(self, obs, action):
        """Map one absolute FSM request to the same deltas as operator commands.

        FSM drives each arm directly. The PSM3 keyboard goal selector stays off.
        """
        self._sense(obs)
        vector = np.zeros(len(ACTION_NAMES))
        if action is None:
            return vector
        arm = action.arm
        start = self._slot(arm)
        q = self.targets[arm]
        if isinstance(action, JawAction):
            vector[start + 6] = action.opening_rad - self.jaws[arm]
        elif arm == "ecm":
            if not np.isclose(q[2], action.target[2], rtol=0, atol=1e-8):
                raise ValueError("The 24-column schema requires fixed ECM insertion")
            vector[21:23] = action.target[:2] - q[:2]
        else:
            goal = np.array(action.target, dtype=float)
            signs = self.signs.get(arm, 1)
            vector[start+3:start+6] = goal[3:] - q[3:] * signs
            goal[3:] *= signs
            # A rejected insertion may lie outside the FK domain. Compute the
            # requested axial displacement at the current admissible insertion.
            travel = goal[2] - q[2]
            goal[2] = q[2]
            moved = self._pose(arm, goal)[:3, 3]
            axis = (np.array([0., 0., 1.]) if self.offline else
                    shaft_pose(self.rig.arms[arm], goal[:3])[:3, 2])
            vector[start:start+3] = moved - self._pose(arm)[:3, 3] + travel * axis
        return vector

    def acknowledge(self, action, decision):
        if decision.allowed:
            if isinstance(action, Action):
                self.targets[action.arm][:2] = action.target[:2]
            elif action.arm == "psm2" and action.opening_rad == 0:
                self.cutting = True
        elif action.arm == "psm3":
            self.goal = "off"
        elif action.arm == "ecm":
            self.follow = "fixed"
        elif action.arm == "psm1":
            self.primary_approach = False
