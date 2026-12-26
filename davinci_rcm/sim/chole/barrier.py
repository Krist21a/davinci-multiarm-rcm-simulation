"""Pre-step tool travel against deforming tissue. Scratch only during writes."""

import numpy as np
from .kernels import wp, V, W, F, I, H, bed
from .contact_kernels import closest, xyz
from .contact import probes
from .tissue import NU, NV, NX


@wp.func
def limit(gap: float, change: float, allowance: float):
    # Only the inward component consumes compliance. Retreat is always
    # possible, even if the surface has moved towards stationary metal.
    if change < -1.0e-5 and gap + change < -allowance:
        return wp.clamp((gap + allowance) / (-change), 0.0, 1.0)
    return 1.0


@wp.kernel
def wall_sweep(skin: V, inner: V, shift: V, holes: I, prev: W, goal: W, arm: int, result: F):
    i = wp.tid()
    intact = holes[(i / NV) * (NV - 1) + (i % NV) % (NV - 1)] == 0
    p = skin[i]
    # A second envelope follows cross-sectional motion, independent of
    # superficial indentation. Repeated pushes cannot ratchet through a
    # fold or use a breach as a tunnel into the opposite wall.
    core = inner[i] + shift[i / NV]
    fraction = float(1.0)
    clearance = float(50.0)
    for k in range(prev.shape[0] / 2):
        # The instrument's own grasped end has bilateral tooth contact.
        # Its other surfaces and the remainder of the organ are unilateral.
        if k > 1 and ((arm == 0 and i < 30 * NV) or (arm == 2 and i >= (NU - 26) * NV)):
            continue
        r = prev[2 * k][3]
        a = xyz(prev[2 * k])
        b = xyz(prev[2 * k + 1])
        s = closest(p, a, b)
        d = wp.lerp(a, b, s) - p
        deep = wp.lerp(a, b, closest(core, a, b)) - core
        if wp.min(wp.dot(deep, deep), wp.dot(d, d)) > (r + 4.0) * (r + 4.0):
            continue
        start = wp.length(d) - r
        backing = wp.length(deep) - r
        if intact:
            clearance = wp.min(clearance, start)
        c = xyz(goal[2 * k])
        e = xyz(goal[2 * k + 1])
        # Half-step prevents a thin curved edge exiting the other side
        # before the endpoint test. Recompute the closest axial coordinate.
        for j in range(2):
            t = 0.5 * float(j + 1)
            f = wp.lerp(a, c, t)
            g = wp.lerp(b, e, t)
            end = wp.length(wp.lerp(f, g, closest(p, f, g)) - p) - r
            inner_gap = wp.length(wp.lerp(f, g, closest(core, f, g)) - core) - r
            take = limit(backing, inner_gap - backing, 0.0)
            if intact:
                take = wp.min(take, limit(start, end - start, 0.18))
            if take < 1.0:
                fraction = wp.min(fraction, t * take)
    if fraction < 1.0:
        wp.atomic_min(result, 0, fraction)
    if clearance < 3.0:
        wp.atomic_min(result, 2, clearance)


@wp.kernel
def bed_sweep(h: H, neutral: H, prev: W, goal: W, result: F):
    i = wp.tid()
    k = i / 81
    t = float(i % 81) / 80.0
    a = wp.lerp(xyz(prev[2 * k]), xyz(prev[2 * k + 1]), t)
    b = wp.lerp(xyz(goal[2 * k]), xyz(goal[2 * k + 1]), t)
    r = prev[2 * k][3]
    start = a[2] - bed(a, h) - r
    floor = a[2] - bed(a, neutral) - r
    wp.atomic_min(result, 3, start)
    for j in range(2):
        phase = 0.5 * float(j + 1)
        p = wp.lerp(a, b, phase)
        end = p[2] - bed(p, h) - r
        solid = p[2] - bed(p, neutral) - r
        take = wp.min(limit(start, end - start, 0.44), limit(floor, solid - floor, 2.68))
        if take < 1.0:
            wp.atomic_min(result, 1, phase * take)


@wp.kernel
def seat_wall(p: V, caps: W, holes: I, blanch: F):
    # Remove residual intersections after superficial folds and smoothing.
    # Also drives the next collision sweep and the optical depth buffer.
    i = wp.tid()
    if holes[(i / NV) * (NV - 1) + (i % NV) % (NV - 1)] != 0:
        return
    q = p[i]
    for j in range(2):
        for k in range(caps.shape[0] / 2):
            if caps[2 * k + 1][3] != 1.0:
                continue
            a = xyz(caps[2 * k])
            b = xyz(caps[2 * k + 1])
            x = wp.lerp(a, b, closest(q, a, b))
            gap = wp.length(q - x)
            r = caps[2 * k][3] + 0.035
            if gap < r:
                q = x + (q - x) * (r / wp.max(1.0e-6, gap))
                blanch[i] = wp.max(blanch[i], wp.min(1.0, (r - gap) * 2.0))
    p[i] = q


def metal(poses, jaws, codes, i):
    p = poses[i]
    rod = np.r_[p.pitch - 38.0 * p.shaft[:, 2], 4.0, p.pitch, i]
    parts = probes(poses, jaws, codes).reshape(-1, 8)
    return np.vstack((rod, parts[parts[:, 7] == i])).reshape(-1, 4).astype("f4")


class Travel:
    def __init__(self, body, poses, jaws):
        self.body = body
        self.buffers = [
            [wp.empty(len(metal(poses, jaws, body.codes, i)), dtype=wp.vec4, device=body.device)
             for _ in range(2)]
            for i in range(3)
        ]
        self.scratch = wp.empty(4, dtype=float, device=body.device)
        rings = body.data["skin"].reshape(NU, NV, 3)
        center = rings[:, :-1].mean(1, keepdims=True)
        inside = center + .915 * (rings - center)
        self.inner = wp.array(inside.reshape(-1, 3), dtype=wp.vec3, device=body.device)
        self.shift = wp.empty(NU, dtype=wp.vec3, device=body.device)
        self.axis = center[:, 0, 0]
        self.population = np.maximum(1, np.bincount(body.coupling.slabs, minlength=NX))
        self.frame = -1

    def _follow(self):
        b = self.body
        if self.frame == b.frame:
            return
        # Mean material motion, never a fit to the commanded metal pose.
        motion = np.empty((NU, 3), "f4")
        for j, delta in enumerate((b.p - b.data["x"]).T):
            avg = np.bincount(b.coupling.slabs, weights=delta, minlength=NX) / self.population
            motion[:, j] = np.interp(self.axis, b.coupling.axis, avg)
        self.shift.assign(motion)
        self.frame = b.frame

    def scan(self, i, old, jaws, poses, target):
        b = self.body
        self._follow()
        a, c = self.buffers[i]
        start = metal(old, jaws, b.codes, i)
        end = start if old is poses and jaws is target else metal(poses, target, b.codes, i)
        a.assign(start)
        c.assign(end)
        self.scratch.assign(np.array([1., 1., 3., 3.], "f4"))
        # The bilateral exception is local to a live grasp. An empty or
        # slipping-off tool gets no exemption just because it is at a pole.
        cuff = i if i != 1 and np.any(b.hold == i + 1) else -1
        b._launch(wall_sweep, NU * NV, b.surface, self.inner, self.shift, b.holes, a, c, cuff, self.scratch)
        b._launch(bed_sweep, len(start) // 2 * 81, b.g_height, b.neutral, a, c, self.scratch)
        return self.scratch.numpy()
