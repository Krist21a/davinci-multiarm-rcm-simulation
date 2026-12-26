"""Paired CUDA replay with only the working tip moved in the experimental arm."""

import numpy as np
from .robot import Dock
from .surface import Body
from .trace import moves


def compare(folder=None):
    dock = Dock("hook")
    exp, baseline = Body(dock.codes), Body(dock.codes)
    poses = [dock.fk(i, q) for i, q in enumerate(dock.initial)]
    prev = poses[1].tip
    parked = poses[1]
    for i in (0, 2):
        for b in (exp, baseline):
            b.grasp(i, poses[i], dock.default_jaws[i])
    curve = []
    for j, commands in enumerate(moves(dock, "contact"), 1):
        for a in commands:
            i = ("psm1", "psm2", "psm3", "ecm").index(a.arm)
            poses[i] = dock.fk(i, np.array(a.target))
        ref = poses.copy()
        ref[1] = parked
        exp.advance(poses, prev, 0, 0, dock.default_jaws)
        baseline.advance(ref, parked.tip, 0, 0, dock.default_jaws)
        prev = poses[1].tip

        def dist(q, r):
            return np.linalg.norm(q - r, axis=-1).max()

        floor = baseline.floor_map[:, :, 0] - exp.floor_map[:, :, 0]
        curve.append(
            [
                j,
                float(floor.max()),
                dist(exp.skin, baseline.skin),
                dist(exp.p, baseline.p),
                exp.counts[1],
                exp.ratio.min(),
                exp.loss,
                exp.limited,
            ]
        )
    c = np.array(curve)
    fields = (
        "tick",
        "bed_delta_mm",
        "wall_delta_mm",
        "tet_node_delta_mm",
        "contact_samples",
        "min_det",
        "volume_error",
        "blocked",
    )
    if folder is not None:
        np.savetxt(
            folder / "paired.csv", c, delimiter=",", header=",".join(fields), comments="", fmt="%.9g"
        )

    # Measure only the bed window, then only the wall window and recovery.
    def peak(a, i):
        row = a[np.argmax(a[:, i])]
        return dict(tick=int(row[0]), mm=float(row[i]))

    result = dict(
        n=len(c),
        bed=peak(c[:91], 1),
        wall=peak(c[116:], 2),
        core=peak(c[116:], 3),
        peak_samples=int(c[:, 4].max()),
        bed_recovered_mm=float(c[90, 1]),
        wall_residual_mm=float(c[-1, 2]),
        min_J=float(c[:, 5].min()),
        max_volume_error=float(np.abs(c[:, 6]).max()),
        blocked=int(c[-1, 7]),
        pre_contact_difference_mm=float(abs(c[:22, 1:4]).max()),
    )
    if not (
        result["pre_contact_difference_mm"] < 1.0e-5
        and result["blocked"] == 0
        and result["bed"]["mm"] > 0.47
        and result["wall"]["mm"] > 0.41
        and result["core"]["mm"] > 0.10
        and result["bed_recovered_mm"] < 0.08
        and result["wall_residual_mm"] < result["wall"]["mm"] * 0.5
    ):
        raise RuntimeError(f"Unexpected paired response {result}")
    return result
