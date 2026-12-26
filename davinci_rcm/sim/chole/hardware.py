"""Pose and render the real instrument meshes using the same joint angles as the dock."""

from functools import lru_cache
import numpy as np
from .mesh import Mesh, xyz, JAW, STEEL, SHAFT, CUTTER, INSULATION
from .distal import models, rotation, split_cover, _body, AMBER, GRAPHITE
from .robot import WRIST
from . import shears


@lru_cache(maxsize=2)
def hardware(codes):
    m = Mesh()
    archive = models()
    for i, code in enumerate(codes):
        j = i * 5
        wrist = WRIST[code]

        def part(name, types, slot):
            a = archive[name]
            kind = np.array(types)[a[:, 6].astype(int)]
            if code == "183" and name == "tip_183":
                kind = np.where((a[:, 6] == 1) & (a[:, 1] < 8.85), GRAPHITE, kind)
            uv = xyz(a[:, 1] * 0.04, a[:, 0] * 0.163 + a[:, 2] * 0.14)
            m.add(a[:, :3], a[:, 3:6], uv, kind, shade=slot, faces=archive[name + "_faces"])

        mat = {"0093": [AMBER, GRAPHITE, STEEL], "0091": [GRAPHITE, STEEL], "0107": [STEEL, GRAPHITE]}
        part("wrist_pitch_" + wrist, mat[wrist], j + 1)
        part("wrist_yaw_" + wrist, [STEEL] * 3, j + 2)
        if code == "183":
            part("tip_183", [STEEL, STEEL], j + 2)
        else:
            for leaf in (1, 2):
                part(f"tip_{code}_{leaf}", [CUTTER if code == "179" else JAW] * 2, j + 2 + leaf)
        _body(
            m,
            np.zeros(3),
            np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            [
                (-1.0, 0.2),
                (-0.9, 2.4),
                (0.31, 3.63),
                (1.15, 3.89),
                (2.0, 3.98),
                (2.13, 3.91),
                (2.36, 3.89),
                (2.78, 4.0),
                (120.0, 4.0),
            ],
            SHAFT,
            j,
        )
        if code == "179":
            # The imported leaves have a through bore. The yaw axle at Y=0
            # is a different part, 2.45 mm behind this shared blade pin.
            _body(
                m, shears.PIN, np.eye(3)[[2, 1, 0]],
                [
                    (-1.80, 0.001), (-1.80, 0.62), (-1.77, 0.78), (-1.69, 0.96),
                    (1.86, 0.96), (1.93, 0.82), (1.96, 0.64), (1.96, 0.001),
                ],
                STEEL, j + 2,
            )
            # Longitudinal coordinate runs along the articulated shaft,
            # pitch link and yaw socket. live.vert joins their mitre planes.
            _body(
                m,
                np.zeros(3),
                np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
                [
                    (-6.8, 3.94), (-6.65, 4.04), (-6.42, 4.12), (-6.16, 4.12),
                    (-6.0, 4.06), (-5.91, 4.10), (-5.47, 4.13), (-4.0, 4.14),
                    (-2.0, 4.22), (0.0, 4.31), (2.0, 4.38), (3.5, 4.42),
                    (4.5, 4.36), (6.0, 4.19), (7.5, 4.03), (9.1, 3.91), (9.82, 3.75),
                    (10.38, 3.49), (10.8, 3.22), (10.94, 3.17), (11.04, 3.18),
                    (11.24, 3.06), (11.32, 2.94), (11.32, 2.62), (11.15, 2.38),
                    (10.91, 2.10), (10.81, 1.60),
                ],
                INSULATION,
                j + 2,
            )
    if codes[1] == "183":
        a, b = split_cover(m)
        return a.arrays(), b.arrays()
    return m.arrays(), None


@lru_cache(maxsize=8)
def sign(code, k):
    p = models()[f"tip_{code}_{k}"]
    return -np.sign(p[p[:, 1] > p[:, 1].max() - 4.0, 0].mean())


def transforms(poses, codes, jaw):
    output = np.tile(np.eye(4, dtype="f4"), (16, 1, 1))
    for i, c in enumerate(codes):
        p = poses[i]
        # The roll rotates the shaft material as well as the pitch clevis.
        x, axis = p.pitch_axes[:, 0], p.shaft[:, 2]
        rolled = np.column_stack([x, np.cross(axis, x), axis])
        if c == "179":
            output[15, :3, :3] = rolled[:, [0, 2, 1]] * [1, 1, -1]
            output[15, :3, 3] = p.pitch
        pitch_from_yaw = models()["pitch_from_yaw_" + WRIST[c]][:3, :3]
        for k, mat, origin in [
            (0, rolled, p.pitch),
            (1, p.pitch_axes @ pitch_from_yaw.T, p.pitch),
            (2, p.basis, p.yaw),
        ]:
            output[5 * i + k, :3, :3] = mat
            output[5 * i + k, :3, 3] = origin
        if c == "183":
            continue
        for leaf in (1, 2):
            dst = output[5 * i + 2 + leaf]
            if c == "179":
                origin, axes = shears.leaf_frame(p, jaw[i], leaf)
                dst[:3, :3], dst[:3, 3] = axes, origin
                continue
            dst[:3, :3] = p.basis @ rotation(sign(c, leaf) * jaw[i] * 0.5)
            dst[:3, 3] = p.yaw
            if c == "093":
                dst[:3, 3] += (7.7 - 2.100845 * jaw[i]) * p.basis[:, 1]
    return np.ascontiguousarray(output.transpose(0, 2, 1))
