"""Pose and render the real instrument meshes using the same joint angles as the dock."""

from functools import lru_cache
import numpy as np
from .mesh import Mesh, xyz, JAW, STEEL, SHAFT, CUTTER, INSULATION
from .distal import models, rotation, split_cover, _body, AMBER, GRAPHITE
from .robot import WRIST, HINGE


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
            _body(
                m,
                np.zeros(3),
                np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
                [
                    (0.2, 2.1),
                    (0.55, 3.1),
                    (1.4, 3.6),
                    (3.0, 4.0),
                    (5.0, 4.35),
                    (7.0, 4.25),
                    (9.0, 4.11),
                    (11.0, 4.06),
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
        pitch_from_yaw = models()["pitch_from_yaw_" + WRIST[c]][:3, :3]
        for k, mat, origin in [
            (0, p.shaft, p.pitch),
            (1, p.pitch_axes @ pitch_from_yaw.T, p.pitch),
            (2, p.basis, p.yaw),
        ]:
            output[5 * i + k, :3, :3] = mat
            output[5 * i + k, :3, 3] = origin
        if c == "183":
            continue
        for leaf in (1, 2):
            dst = output[5 * i + 2 + leaf]
            dst[:3, :3] = p.basis @ rotation(sign(c, leaf) * jaw[i] * 0.5)
            dst[:3, 3] = p.yaw
            if c == "179":
                dst[:3, 3] += HINGE * (p.basis[:, 1] - dst[:3, 1])
            if c == "093":
                dst[:3, 3] += (7.7 - 2.100845 * jaw[i]) * p.basis[:, 1]
    return np.ascontiguousarray(output.transpose(0, 2, 1))
