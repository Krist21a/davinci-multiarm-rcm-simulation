"""Pure two-step optical forecast. No simulator, command sink, scorer or file access."""
from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage
from shapely.geometry import MultiPoint, Polygon

from m6_hinge_feedback import pixel_jacobian
from m6_hinge_parallax_v5_1 import KEYS, _edge_threat, reference, transport
from phase31_projection_v1 import lift, mask_polygons, pose_at, project


STEPS = tuple((r * math.cos(k * math.pi / 4), r * math.sin(k * math.pi / 4))
              for r in (.625, 1.25) for k in range(8))


class Refusal(ValueError):
    """No supported optical proposal; never an instruction to continue cutting."""


def need(ok, reason):
    if not ok:
        raise Refusal(reason)


def decode(index):
    need(type(index) is int and 0 <= index < len(STEPS), "invalid proposal index")
    return STEPS[index]


@dataclass(frozen=True, slots=True)
class OpticalPacket:
    markers: np.ndarray
    bank: np.ndarray
    contours: tuple
    R: np.ndarray
    t: np.ndarray
    pivot: np.ndarray
    home: np.ndarray
    x: np.ndarray
    y: np.ndarray
    q: np.ndarray
    limits: np.ndarray
    wh: tuple
    focal: float
    remaining: int


def immutable(a):
    v = np.asarray(a, dtype=float)
    need(np.isfinite(v).all(), "nonfinite optical packet")
    return np.frombuffer(v.tobytes(), dtype=float).reshape(v.shape)


def packet(ref, mk0, q0, cur, mk, q, obs, ecm, rig, remaining, closed):
    need(closed is True and type(remaining) is int and 1 <= remaining <= 3, "not a stationary closed work hold or no budget")
    need(np.asarray(q).shape == (6,) and np.asarray(q0).shape == (6,) and np.isfinite(q).all()
         and np.allclose(q, q0, rtol=0, atol=1e-6), "cutter moved")
    for f in (ref, cur):
        need(np.isfinite(f.R).all() and np.isfinite(f.t).all() and np.allclose(f.R.T @ f.R, np.eye(3), atol=1e-6)
             and np.linalg.det(f.R) > 0 and f.far > 0 and f.focal > 0, "invalid calibration")
    stored = reference(ref, mk0, q0)
    need(stored is not None, "no valid closed optical reference")
    uv, depth = transport(cur, stored, q)
    wh = tuple(cur.depth.shape[::-1])
    for j, key in enumerate(KEYS):
        if mk[key] is not None:
            u, v = np.rint(mk[key]).astype(int)
            need(1 <= u < wh[0]-1 and 1 <= v < wh[1]-1, "marker on sensor edge")
            z = float(np.median(cur.depth[v-1:v+2, u-1:u+2]))
            need(0 < z < .999 * cur.far, "invalid observed marker depth")
            uv[j], depth[j] = mk[key], z
    (left, top), (right, bottom) = box = np.asarray(obs["bank_bounds"])
    zbank = obs["depth"]
    need(0 < zbank < .999 * cur.far and left < right and top < bottom, "invalid current bank")
    bank = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    protected = np.vstack((uv, bank))
    need(np.isfinite(protected).all() and np.all(protected >= 64) and np.all(protected <= np.array(wh)-65),
         "protected support outside image margin")
    lo = np.maximum(0, np.floor(protected.min(0)-64).astype(int))
    hi = np.minimum(wh, np.ceil(protected.max(0)+65).astype(int))
    labels, _ = ndimage.label((cur.depth > 0) & (cur.depth < .55*zbank))
    slices = ndimage.find_objects(labels)
    blobs = []
    current_threat = False
    home, x, y, pivot = (np.asarray(rig[k]) for k in ("axis_home", "transverse_x", "transverse_y", "rcm_world"))
    angles = np.deg2rad(ecm[:2])
    basis = np.array([x, y])
    shaft = home + np.tan(angles) @ basis
    axes = np.cross(shaft, basis) / (shaft@shaft) / np.cos(angles)[:, None]**2
    for n in sorted(set(np.unique(labels[lo[1]:hi[1], lo[0]:hi[0]])) - {0}):
        yy, xx = slices[n-1]
        mask = labels[yy, xx] == n
        if mask.sum() < 8:
            continue
        offset = np.array([xx.start, yy.start])
        joined_edge = xx.start == 0 or yy.start == 0 or xx.stop == wh[0] or yy.stop == wh[1]
        if joined_edge:
            need(not _edge_threat(np.argwhere(mask)[:, ::-1]+offset, uv, box, 10), "sensor-edge foreground threat")
            # v5.1 excludes unrelated sensor-edge components; never infer their unseen extent.
            continue
        z = float(np.median(cur.depth[yy, xx][mask]))
        for exterior, holes in mask_polygons(mask):
            rings = [ring+offset for ring in (exterior, *holes)]
            poly = Polygon(rings[0], rings[1:])
            if min(poly.distance(MultiPoint(uv)), poly.distance(Polygon(bank))) <= 10:
                current_threat = True
                center = (np.array([xx.stop-1, yy.stop-1])+offset)/2
                J = (pixel_jacobian(cur, center, z, axes, pivot)
                     - pixel_jacobian(cur, np.asarray(obs["center"]), zbank, axes, pivot))
                need(np.isfinite(J).all() and np.linalg.cond(J) <= 20, "unobservable parallax")
            blobs.append(tuple(immutable(lift(r, z, cur.R, cur.t, wh, cur.focal)) for r in rings))
    need(current_threat, "no directed measured threat")
    limit = [rig["limits"][key] for key in ("yaw_deg", "pitch_deg")]
    need(len(ecm) == 3 and np.all(np.abs(ecm[:2]) <= limit) and
         rig["limits"]["insertion_min"] <= ecm[2] <= rig["limits"]["insertion_max"], "invalid starting pose")
    return OpticalPacket(immutable(lift(uv, depth, cur.R, cur.t, wh, cur.focal)),
                         immutable(lift(bank, zbank, cur.R, cur.t, wh, cur.focal)), tuple(blobs),
                         *map(immutable, (cur.R, cur.t, pivot, home, x, y, ecm[:2], limit)), wh, cur.focal, remaining)


def slack_at(p, q):
    R, t = pose_at(p.R, p.t, p.pivot, p.home, p.x, p.y, p.q, q)
    def pixels(a):
        return project(a, R, t, p.wh, p.focal)
    marks, bank = pixels(p.markers), pixels(p.bank)
    support = np.vstack((marks, bank))
    if np.any(support < 64) or np.any(support > np.array(p.wh)-65):
        return None
    bank_hull, rays = MultiPoint(bank).convex_hull, MultiPoint(marks)
    clearance = math.inf
    for outer, *holes in p.contours:
        poly = Polygon(pixels(outer), [pixels(h) for h in holes])
        need(poly.is_valid and not poly.is_empty, "invalid reprojected silhouette")
        clearance = min(clearance, poly.distance(bank_hull), poly.distance(rays))
    return clearance - 10


def propose(p):
    need(type(p) is OpticalPacket and type(p.remaining) is int and 1 <= p.remaining <= 3, "invalid optical packet/budget")
    initial = slack_at(p, p.q)
    need(initial is not None and np.isfinite(initial) and initial <= 0, "no initial optical conflict")
    best = None
    tested = 0
    highest = None
    def visit(q, path, slacks, length):
        nonlocal best, tested, highest
        for idx, step in enumerate(STEPS):
            q1 = q + step
            if np.any(np.abs(q1) > p.limits):
                continue
            tested += 1
            s = slack_at(p, q1)
            if s is None or s < slacks[-1]+1:
                continue
            ids = (*path, idx)
            scores = (*slacks[1:], s)
            dist = length + (.625 if idx < 8 else 1.25)
            highest = s if highest is None else max(highest, s)
            rank = (-s, -min(scores), -float(min(p.limits-np.abs(q1))), dist, len(ids), ids)
            if s >= 3 and (best is None or rank < best[0]):
                best = rank, ids, scores
            if len(ids) < min(2, p.remaining):
                visit(q1, ids, (initial, *scores), dist)
    visit(p.q, (), (initial,), 0.)
    return dict(passed=best is not None, initial_slack_px=initial, legal_poses_tested=tested,
                best_directed_slack_px=highest, proposal_id=best[1][0] if best else None,
                path_ids=list(best[1]) if best else [], path_slacks_px=list(best[2]) if best else [],
                first_delta_deg=list(decode(best[1][0])) if best else None)
