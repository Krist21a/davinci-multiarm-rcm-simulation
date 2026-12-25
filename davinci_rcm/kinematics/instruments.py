"""Neutral wrist and jaw surface matching in the dVRK pitch frame."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .rcm import ARMS

PARTS = ("wrist", "jaw_plus", "jaw_minus")
TOLERANCE_M = 0.0005


def surface_points(vertices, faces):
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    f = np.asarray(faces).reshape(-1, 3)
    if not len(f) or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Invalid surface triangles")
    return np.vstack((v, v[f].mean(axis=1)))


def _tree(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("Missing or invalid instrument surface")
    if np.linalg.matrix_rank(p - p[0]) < 2:
        raise ValueError("Degenerate surface")
    return cKDTree(p)


def identify_instrument(observed, references):
    """Symmetric nearest-surface distance. Reject ties and any unmatched part."""
    actual = {key: _tree(observed[key]) for key in PARTS}
    scores = []
    for model, reference in references.items():
        distances = []
        for key, a in actual.items():
            b = _tree(reference[key])
            distances.append(0.5 * (a.query(b.data)[0].mean() + b.query(a.data)[0].mean()))
        scores.append((np.mean(distances), max(distances), model))
    scores.sort()
    if not scores or scores[0][1] > TOLERANCE_M:
        return None
    if len(scores) > 1 and scores[1][0] - scores[0][0] <= 1e-9:
        return None
    return scores[0][2]


def role_matches(rig, arm, identified):
    """Only use this after geometry identification or ECM sensor verification."""
    if arm not in ARMS:
        return False
    spec = rig.roles["arms"][arm]
    need = set(rig.roles["roles"][spec["role"]]["requires"])
    if arm == "ecm":
        return identified == "endoscope_camera" and need == {"view"}
    if identified != spec["instrument"] or identified not in rig.tools:
        return False
    tool = rig.tools[identified]
    required = {"cut"} if arm == "psm2" else {"grasp_tissue", "retract_tissue"}
    return tool["model"] == identified and required <= need <= set(tool["capabilities"])


def _numbers(text):
    return np.array([float(x) for x in text.replace("${PI_2}", str(np.pi/2))
                     .replace("${PI}", str(np.pi)).split()])


def _origin(node):
    origin = node.find("origin")
    if origin is None:
        return np.eye(3), np.zeros(3)
    rpy = _numbers(origin.get("rpy", "0 0 0"))
    return Rotation.from_euler("xyz", rpy).as_matrix(), _numbers(origin.get("xyz", "0 0 0"))


def reference_geometry(assets, descriptor):
    """Read the repository's neutral Xacro/OBJ geometry without using legacy imports."""
    if "reference_npz" in descriptor:
        path = assets.path("models", Path(descriptor["reference_npz"]).relative_to("models"))
        with np.load(path, allow_pickle=False) as z:
            wrist, plus, minus = [surface_points(z[k + "_V"], z[k + "_F"]) for k in PARTS]
            r, offset = z["T_PY"][:3, :3], z["T_PY"][:3, 3]
            return dict(wrist=wrist, jaw_plus=(plus + z["hinge_Y"]) @ r.T + offset,
                        jaw_minus=(minus + z["hinge_Y"]) @ r.T + offset)

    import trimesh

    base = Path("meshes/instrument/dvrk")

    def stage(kind):
        file = f"{kind}_{descriptor['stages'][kind]}.urdf.xacro"
        return ElementTree.parse(assets.path("models", base / "urdf/common/instruments" / kind / file))

    def mesh(stage, link):
        parts = []
        for item in stage.iter("link"):
            if item.get("name").split("}")[-1] != link:
                continue
            for visual in item.findall("visual"):
                shape = visual.find("geometry/mesh")
                path = base / shape.get("filename").removeprefix("package://dvrk_model/")
                obj = trimesh.load(assets.path("models", path), force="mesh", process=True)
                r, t = _origin(visual)
                parts.append((surface_points(obj.vertices, obj.faces) *
                              _numbers(shape.get("scale", "1 1 1"))) @ r.T + t)
        return np.vstack(parts)

    pitch, yaw, tip = map(stage, ("wrist_pitch", "wrist_yaw", "tip"))
    rotation, offset = _origin(yaw.find(".//joint[@name='wrist_yaw']"))
    if abs(np.linalg.norm(offset) - descriptor["kinematics"]["pitch_to_yaw_m"]) > 1e-6:
        raise ValueError("Wrist dimensions disagree with descriptor")
    wrist = np.vstack((mesh(pitch, "wrist_pitch_link"),
                       mesh(yaw, "wrist_yaw_link") @ rotation.T + offset))
    hinge = np.zeros(3)
    jaws = {}
    for joint in tip.iter("joint"):
        mimic = joint.find("mimic")
        if mimic is None or mimic.get("joint") != "jaw":
            continue
        axis = _numbers(joint.find("axis").get("xyz"))
        if joint.get("type") == "prismatic":
            hinge = _origin(joint)[1] + axis * float(mimic.get("offset"))
        else:
            key = "jaw_plus" if float(mimic.get("multiplier")) * axis[2] > 0 else "jaw_minus"
            link = joint.find("child").get("link").split("}")[-1]
            jaws[key] = mesh(tip, link)
    # Re-pivoting the scissors preserves their neutral mesh in the pitch frame.
    return {"wrist": wrist, **{k: (v + hinge) @ rotation.T + offset for k, v in jaws.items()}}
