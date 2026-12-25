"""Decode 24-column incremental policy vectors into guarded env commands."""

from __future__ import annotations

import numpy as np

from ..control.fsm import PARK_M
from ..kinematics import ARMS, Rig
from ..safety import Action, JawAction

_OFFLINE_DEG_SCALE = 0.002
_JAW_ACTIVE_RAD = 0.08
_POSE_ANGLE_ACTIVE_DEG = 0.05
_POSE_INS_ACTIVE_M = 1e-4
_WRIST_ACTIVE_RAD = 1e-3
_ECM_ACTIVE_DEG = 0.1
_PARK_DETENT_M = 2.5e-4
_CLOSE_DETENT_RAD = 0.05


class ActionCodec:
    """Convert a 24-D delta vector and current encoder reading into one env command.

    Reads only proprioceptive encoders (obs_qpos) and static rig metadata.
    The decoded Action or JawAction still passes unconditionally through SafetyShield.
    """

    def __init__(self, rig: Rig) -> None:
        self.rig = rig

    def _arm_state(self, arm: str, encoders: dict[str, float]) -> tuple[np.ndarray, float]:
        cfg = self.rig.arms[arm]
        yaw_pitch = [float(np.rad2deg(encoders[j["name"]])) for j in cfg["joints"][:2]]
        ins_m = float(encoders[cfg["insertion_joint"]])
        if arm == "ecm":
            return np.array([*yaw_pitch, ins_m], dtype=np.float64), 0.0
        wrist = [float(encoders[arm + suffix]) for suffix in ("_joint8", "_joint9", "_wrist_yaw_joint")]
        jaw = sum(float(encoders[j]) for j in cfg["grip_joints"])
        return np.array([*yaw_pitch, ins_m, *wrist], dtype=np.float64), jaw

    def decode(self, vector: np.ndarray, obs_qpos: np.ndarray, *, clamp: bool = False) -> Action | JawAction:
        """Select the strongest active arm delta and return an absolute env command.

        For PSM2, commands within 0.25 mm of PARK_M or 0.05 rad of closed snap to the
        exact mechanical detent expected by the optical withdrawal check.
        When clamp is False (default), out-of-range OOD commands remain unclipped so
        SafetyShield performs genuine admission control.
        """
        vec = np.asarray(vector, dtype=np.float64)
        if vec.shape != (24,) or not np.isfinite(vec).all():
            raise ValueError("Expected a finite 24-D action vector")
        encoders = dict(zip(self.rig.encoders, map(float, obs_qpos), strict=True))

        candidates: list[tuple[float, Action | JawAction]] = []

        for idx, arm in enumerate(ARMS[:3]):
            slot = idx * 7
            pose, cur_jaw = self._arm_state(arm, encoders)
            dx, dy, dz = vec[slot:slot + 3]
            dw = vec[slot + 3:slot + 6]
            djaw = float(vec[slot + 6])

            if abs(djaw) > _JAW_ACTIVE_RAD:
                target_jaw = cur_jaw + djaw
                if abs(target_jaw) < _CLOSE_DETENT_RAD:
                    target_jaw = 0.0
                if clamp:
                    target_jaw = float(np.clip(target_jaw, 0.0, self.rig.jaw_limit(arm)))
                candidates.append((abs(djaw) / 0.5, JawAction(arm, float(target_jaw))))

            dyaw = dx / _OFFLINE_DEG_SCALE
            dpitch = dy / _OFFLINE_DEG_SCALE
            if (max(abs(dyaw), abs(dpitch)) > _POSE_ANGLE_ACTIVE_DEG
                    or abs(dz) > _POSE_INS_ACTIVE_M
                    or float(np.max(np.abs(dw))) > _WRIST_ACTIVE_RAD):
                target_pose = pose.copy()
                target_pose[0] += dyaw
                target_pose[1] += dpitch
                target_pose[2] += dz
                target_pose[3:] += dw
                if arm == "psm2" and abs(target_pose[2] - PARK_M) < _PARK_DETENT_M:
                    target_pose[2] = PARK_M
                if clamp:
                    for i, (lo, hi) in enumerate(self.rig.limits(arm)):
                        target_pose[i] = float(np.clip(target_pose[i], lo, hi))
                score = max(abs(dz) / 0.002, abs(dyaw) / 5.0, abs(dpitch) / 5.0,
                            float(np.max(np.abs(dw))) / 0.5)
                candidates.append((score, Action(arm, tuple(map(float, target_pose)))))

        ecm_pose, _ = self._arm_state("ecm", encoders)
        decm = vec[21:23]
        if float(np.max(np.abs(decm))) > _ECM_ACTIVE_DEG:
            target_ecm = ecm_pose.copy()
            target_ecm[:2] += decm
            if clamp:
                for i, (lo, hi) in enumerate(self.rig.limits("ecm")):
                    target_ecm[i] = float(np.clip(target_ecm[i], lo, hi))
            candidates.append((float(np.max(np.abs(decm))), Action("ecm", tuple(map(float, target_ecm)))))

        if not candidates:
            # Safe zero-displacement hold advances one tick without moving instruments.
            return Action("ecm", tuple(map(float, ecm_pose)))
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
