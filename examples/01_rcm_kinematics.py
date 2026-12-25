"""Check four software pivots and a calibrated-offset 6-DOF round trip offline."""

import numpy as np
from scipy.spatial.transform import Rotation

from davinci_rcm.kinematics import (
    ARMS, Rig, identify_instrument, rcm_error, reference_geometry, role_matches,
    shaft_pose, solve_tool_pose, tool_pose_fk,
)
from davinci_rcm.paths import Assets


def main():
    assets = Assets()
    rig = Rig(assets)
    for arm in ARMS:
        cfg = rig.arms[arm]
        shaft = shaft_pose(cfg, (1.5, -2., cfg["insertion_home"] + .001))
        error = rcm_error(cfg["rcm_world"], shaft[:3, 3], shaft[:3, 2])
        print(f"{arm.upper()} RCM error = {1000 * error:.3e} mm")

    # Reference meshes emulate a neutral geometry observation.
    refs = {k: reference_geometry(assets, rig.tools[k]) for k in ("420179", "legacy_lnd")}
    sample = {k: points[::4] for k, points in refs["420179"].items()}
    model = identify_instrument(sample, refs)
    print(f"Model {model} | cutter={role_matches(rig, 'psm2', model)} | "
          f"retractor={role_matches(rig, 'psm1', model)}")

    # Example frame offsets from the offline round-trip fixture.
    pitch, yaw, tcp = (np.eye(4) for _ in range(3))
    pitch[:3, :3] = yaw[:3, :3] = Rotation.from_euler("xyz", [-90, -90, 0], degrees=True).as_matrix()
    pitch[2, 3], yaw[0, 3], tcp[1, 3] = .467, .0091, .01305

    def fk(q):
        return tool_pose_fk(rig.arms["psm2"], q, pitch, yaw, tcp)

    goal = fk((1.4, -.6, .024, .15, .07, -.13))
    q = solve_tool_pose(fk, [0, 0, .02, 0, 0, 0], rig.limits("psm2"), goal)
    if q is None or not np.allclose(fk(q), goal, atol=1e-6):
        raise RuntimeError("IK round trip failed")
    print(f"PSM2 EndoWrist 6-DOF solution = {np.round(q, 5)}")


if __name__ == "__main__":
    main()
