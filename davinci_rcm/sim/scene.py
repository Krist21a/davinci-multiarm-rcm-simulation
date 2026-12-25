"""Private staging helpers for the articulated scene. No simulation or filesystem writes."""

from importlib.resources import files

import numpy as np

from ..kinematics import ARMS, identify_instrument, reference_geometry, role_matches
from ..kinematics.instruments import PARTS, surface_points
from ..kinematics.tool_pose import transform
from ..tissue import tissue_source


def controller(assets, embedded):
    marker = "-- Software RCM controller for the endoscope task scene"
    head, found, _ = embedded.replace("\r\n", "\n").partition(marker)
    data = head.rstrip().splitlines()
    if (not found or len(data) != 3 or '["articulation"]=' not in head
            or not all(line.startswith(prefix) for line, prefix in zip(
                data, ("CONFIG=", "COLLISION_PAIRS=", "INSTRUMENTS="), strict=True))):
        raise ValueError("A verified articulated scene is required")
    # The legacy predicate tests only > 0. A failed collision query must veto
    # the staged motion, including the controller's intermediate samples.
    rcm = assets.lua("endoscope/rcm_controller.lua")
    query = "if sim.checkCollision(p[1],p[2])>0 then"
    skin = "local n,segments=sim.checkCollisionEx(p[1],p[2]);allowed=n>0"
    if rcm.count(query) != 1 or rcm.count(skin) != 1:
        raise ValueError("Unexpected collision guard source")
    rcm = rcm.replace(query, """local hit=sim.checkCollision(p[1],p[2])
  if hit~=0 and hit~=1 then return false end
  if hit==1 then""")
    rcm = rcm.replace(skin, """local n,segments=sim.checkCollisionEx(p[1],p[2])
    if not finite(n) or n<=0 or type(segments)~='table' or #segments~=6*n then return false end
    for _,v in ipairs(segments) do if not finite(v) then return false end end
    allowed=true""")
    return "\n".join([*data, rcm,
                      assets.lua("instruments/capability_guard.lua"),
                      assets.lua("instruments/articulation.lua"),
                      tissue_source(assets, bilateral=True),
                      files(__package__).joinpath("transaction.lua").read_text(encoding="utf-8")])


def matrix(sim, handle):
    return transform(np.asarray(sim.getObjectMatrix(handle, -1)).reshape(3, 4))


def _link_shapes(sim, joint):
    pending = [joint]
    while pending:
        parent = pending.pop()
        i = 0
        while (h := sim.getObjectChild(parent, i)) != -1:
            i += 1
            kind = sim.getObjectType(h)
            if kind in (sim.sceneobject_joint, sim.sceneobject_forcesensor):
                continue
            if kind == sim.sceneobject_shape and sim.getObjectInt32Param(h, sim.objintparam_visibility_layer) & 255:
                yield h
            pending.append(h)


def neutral_surfaces(sim, by, arm):
    """Measure both leaves and wrist in the pitch frame of a stopped private copy."""
    joints = [by[f"{arm}_{s}"] for s in ("wrist_yaw_joint", "joint10", "joint11")]
    if arm + "_jaw_hinge_slide" in by:
        joints.append(by[arm + "_jaw_hinge_slide"])
    saved = {h: sim.getJointPosition(h) for h in joints}
    try:
        for h in joints:
            sim.setJointPosition(h, 0.0)
        pitch = matrix(sim, by[arm + "_dvrk_pitch_frame"])
        axis = matrix(sim, by[arm + "_joint9"])[:3, 2]
        if abs(axis @ pitch[:3, 2]) < 0.999:
            raise ValueError("Inconsistent pitch axis")
        inverse = np.linalg.inv(pitch)
        result = {}
        for name, n in zip(PARTS, (9, 10, 11), strict=True):
            handles = set(_link_shapes(sim, by[f"{arm}_joint{n}"]))
            if n == 9:
                handles.add(by[arm + "_wrist_yaw_visual"])
            parts = []
            for h in handles:
                points = surface_points(*sim.getShapeMesh(h)[:2])
                local = inverse @ matrix(sim, h)
                parts.append(points @ local[:3, :3].T + local[:3, 3])
            result[name] = np.vstack(parts)
        return result
    finally:
        for h, value in saved.items():
            sim.setJointPosition(h, value)


def identify_scene(sim, by, assets, rig, camera):
    references = {k: reference_geometry(assets, tool) for k, tool in rig.tools.items()}
    models = [identify_instrument(neutral_surfaces(sim, by, arm), references) for arm in ARMS[:3]]
    shaft = by[rig.arms["ecm"]["shaft_frame"]]
    sensors = sim.getObjectsInTree(shaft, sim.sceneobject_visionsensor, 0)
    models.append("endoscope_camera" if camera in sensors else None)
    if not all(role_matches(rig, arm, model) for arm, model in zip(ARMS, models, strict=True)):
        raise ValueError("Instrument geometry or ECM sensor does not match its role")
    return tuple(models)
