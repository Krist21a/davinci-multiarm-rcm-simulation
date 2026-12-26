"""CUDA graph kernels, mm and 1/240 s. Research parameters, not measured forces."""

import os

os.environ.setdefault("WARP_CACHE_PATH", ".warp-cache")
import warp as wp
from .tissue import NU, NV, STEP, EXTENT
from .shears import TIPS

V = wp.array(dtype=wp.vec3)
I = wp.array(dtype=int)
T = wp.array(dtype=wp.vec4i)
W = wp.array(dtype=wp.vec4)
F = wp.array(dtype=float)
H = wp.array2d(dtype=float)


@wp.func
def bed(p: wp.vec3, h: H):
    a = wp.clamp((p[0] + EXTENT) / STEP, 0.0, 319.999)
    b = wp.clamp((p[1] + EXTENT) / STEP, 0.0, 319.999)
    i = int(a)
    j = int(b)
    return wp.lerp(
        wp.lerp(h[i, j], h[i, j + 1], b - float(j)),
        wp.lerp(h[i + 1, j], h[i + 1, j + 1], b - float(j)),
        a - float(i),
    )


@wp.func
def follow(x: V, rest: V, t: wp.vec4i, w: wp.vec4):
    d = wp.vec3(0.0)
    for k in range(4):
        d += w[k] * (x[t[k]] - rest[t[k]])
    return d


@wp.kernel
def predict(x: V, old: V, v: V, load: V, gravity: float):
    i = wp.tid()
    old[i] = x[i]
    x[i] += 0.925 * v[i] + load[i] + gravity * wp.vec3(0.0, -0.000035, -0.00012)


@wp.kernel
def project(
    x: V,
    tet: T,
    inv: wp.array(dtype=wp.mat33),
    alpha: F,
    lam: wp.array(dtype=wp.vec2),
    delta: V,
    first: int,
):
    # Two XPBD constraints per tetrahedron, hydrostatic J-1 and
    # sqrt(I1 - 3 J^(2/3)). The latter removes uniform dilation from shear.
    i = wp.tid()
    t = tet[i]
    o = x[t[0]]
    dm = inv[i]
    f = wp.matrix_from_cols(x[t[1]] - o, x[t[2]] - o, x[t[3]] - o) * dm
    a = wp.vec3(f[0, 0], f[1, 0], f[2, 0])
    b = wp.vec3(f[0, 1], f[1, 1], f[2, 1])
    c = wp.vec3(f[0, 2], f[1, 2], f[2, 2])
    J = wp.dot(a, wp.cross(b, c))
    co = wp.matrix_from_cols(wp.cross(b, c), wp.cross(c, a), wp.cross(a, b))
    r = wp.pow(wp.max(J, 0.06), 1.0 / 3.0)
    g = wp.sqrt(wp.max(wp.dot(a, a) + wp.dot(b, b) + wp.dot(c, c) - 3.0 * r * r, 0.0) + 1.0e-6)
    dh = co * wp.transpose(dm)
    ds = ((f - co * (1.0 / r)) * wp.transpose(dm)) * (1.0 / g)
    h0 = -(dh * wp.vec3(1.0))
    s0 = -(ds * wp.vec3(1.0))
    ah = 0.00065 * alpha[i]
    ashear = 0.013 * alpha[i]
    l = lam[i]
    if first == 1:
        l = wp.vec2(0.0)
    lh = (1.0 - J - ah * l[0]) / (wp.ddot(dh, dh) + wp.dot(h0, h0) + ah)
    ls = (0.001 - g - ashear * l[1]) / (wp.ddot(ds, ds) + wp.dot(s0, s0) + ashear)
    # Dampen the deviatoric projection near inversion.
    ls *= 0.72 * wp.clamp(J * 3.0, 0.0, 1.0)
    lam[i] = l + wp.vec2(lh, ls)
    base = i * 4
    delta[base] = lh * h0 + ls * s0
    d = dh * lh + ds * ls
    for k in range(3):
        delta[base + 1 + k] = wp.vec3(d[0, k], d[1, k], d[2, k])


@wp.func
def segment_dist(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
    u = b - a
    v = d - c
    e = a - c
    uu = wp.dot(u, u) + 1.0e-10
    uv = wp.dot(u, v)
    vv = wp.dot(v, v) + 1.0e-10
    ue = wp.dot(u, e)
    ve = wp.dot(v, e)
    s = wp.clamp((uv * ve - vv * ue) / wp.max(uu * vv - uv * uv, 1.0e-9), 0.0, 1.0)
    t = wp.clamp((ve + uv * s) / vv, 0.0, 1.0)
    s = wp.clamp((uv * t - ue) / uu, 0.0, 1.0)
    return wp.length(e + s * u - t * v)


@wp.func
def jaw_space(p: wp.vec3, tool: V):
    q = p - tool[2]
    return wp.vec3(wp.dot(q, tool[3]), wp.dot(q, tool[4]), wp.dot(q, tool[5]))


@wp.kernel
def combine(
    x: V, offsets: I, incident: I, degree: I, delta: V, held: I, start: V, target: V, h: H, phase: float
):
    i = wp.tid()
    d = wp.vec3(0.0)
    begin = offsets[i]
    split = begin + degree[i]
    for j in range(begin, split):
        d += delta[incident[j]]
    d *= 0.86 / float(degree[i])
    for j in range(split, offsets[i + 1]):
        d += delta[incident[j]]
    p = x[i] + d
    if held[i] != 0:
        residual = wp.lerp(start[i], target[i], phase) - p
        # A limited, compliant contact rather than a prescribed Dirichlet fixation.
        p += wp.min(0.42, 0.045 / wp.max(wp.length(residual), 0.00001)) * residual
    z = bed(p, h) + 0.38
    if p[2] < z:
        p[2] = z
    x[i] = p


@wp.kernel
def admissible(x: V, tet: T, ref: F, blocked: I, step: int):
    # A substep proposal cannot cross the determinant barrier. The commanded
    # grasp may continue to move, so excessive relative travel produces slip.
    i = wp.tid()
    t = tet[i]
    a = x[t[0]]
    j = wp.dot(x[t[1]] - a, wp.cross(x[t[2]] - a, x[t[3]] - a)) / (6.0 * ref[i])
    if j < 0.22:
        wp.atomic_add(blocked, step, 1)


@wp.kernel
def velocity(x: V, old: V, v: V, blocked: I, step: int):
    i = wp.tid()
    if blocked[step] > 0:
        x[i] = old[i]
    u = x[i] - old[i]
    v[i] = u * wp.min(1.0, 0.28 / wp.max(wp.length(u), 0.000001))


@wp.kernel
def sample(x: V, rest: V, ids: T, weights: W, original: V, out: V):
    i = wp.tid()
    out[i] = original[i] + follow(x, rest, ids[i], weights[i])


@wp.kernel
def normals(p: V, n: V):
    k = wp.tid()
    i = k / NV
    j = k % NV
    # Average the displacement at the poles to keep the cap watertight.
    if i == 0 or i == NU - 1:
        n[k] = wp.vec3(wp.where(i == 0, -1.0, 1.0), 0.0, 0.0)
    else:
        before = wp.where(j == 0, NV - 2, j - 1)
        after = wp.where(j == NV - 1, 1, j + 1)
        n[k] = wp.normalize(wp.cross(p[k + NV] - p[k - NV], p[i * NV + after] - p[i * NV + before]))


@wp.kernel
def volume(x: V, tet: T, ref: F, ratio: F):
    i = wp.tid()
    t = tet[i]
    a = x[t[0]]
    ratio[i] = wp.dot(x[t[1]] - a, wp.cross(x[t[2]] - a, x[t[3]] - a)) / (6.0 * ref[i])


@wp.kernel
def particles(p: W, v: W, h: H):
    i = wp.tid()
    a = p[i]
    if a[3] > 0.0:
        b = v[i]
        u = wp.vec3(b[0], b[1], b[2])
        pos = wp.vec3(a[0], a[1], a[2])
        u = 0.954 * u + wp.vec3(0.0, -0.027, -0.084)
        pos += u
        floor = bed(pos, h) + 0.12
        if pos[2] <= floor:
            pos[2] = floor
            u = wp.vec3(0.85 * u[0], 0.82 * u[1], 0.0)
        p[i] = wp.vec4(pos[0], pos[1], pos[2], a[3] - 1.0)
        v[i] = wp.vec4(u[0], u[1], u[2], b[3])


@wp.func
def hits(a: wp.vec3, b: wp.vec3, c: wp.vec3, start: wp.vec3, end: wp.vec3, r: float):
    # Closed triangular faces with a thin, rounded contact margin.
    u = b - a
    v = c - a
    n = wp.cross(u, v)
    h = wp.dot(n, n)
    if h < 1.0e-13:
        return False
    e0 = wp.dot(start - a, n)
    e1 = wp.dot(end - a, n)
    s = float(0.0)
    if e0 * e1 <= 0.0 and wp.abs(e0 - e1) > 1.0e-10:
        s = e0 / (e0 - e1)
    elif wp.abs(e1) < wp.abs(e0):
        s = 1.0
    rel = wp.lerp(start, end, s) - a
    if wp.abs(wp.dot(rel, n)) > wp.sqrt(h) * r:
        return False
    x = wp.dot(wp.cross(rel, v), n)
    y = wp.dot(wp.cross(u, rel), n)
    if x >= 0.0 and y >= 0.0 and x + y <= h:
        return True
    return (
        segment_dist(a, b, start, end) < r
        or segment_dist(b, c, start, end) < r
        or segment_dist(c, a, start, end) < r
    )


@wp.func
def lip_point(tool: V, r: float):
    # Piecewise linear interpolation on the measured polar edge profile.
    for j in range(8, TIPS - 1):
        a = tool[j]
        b = tool[j + 1]
        if r <= b[0]:
            return wp.lerp(a, b, wp.clamp((r - a[0]) / (b[0] - a[0]), 0.0, 1.0))
    return tool[TIPS - 1]


@wp.func
def shear_contact(a: wp.vec3, b: wp.vec3, c: wp.vec3, tool: V, radius: float):
    # Two real tips, not the centre of a fully open jaw. A closure also
    # tests just the new length of the curved crossing line.
    if tool.shape[0] > TIPS and tool[7][2] > 0.5:
        for j in range(2):
            s = tool[TIPS + j]
            e = tool[TIPS + 2 + j]
            if wp.length(a - e) < 4.0 + wp.length(e - s) and hits(a, b, c, s, e, 0.23):
                return True
        if tool[6][0] > 1.5 and wp.length(a - tool[2]) < 14.0:
            lo = tool[7][0]
            hi = tool[7][1]
            if hi > lo:
                x = tool[2] + lo * tool[4] + lip_point(tool, lo)[1] * tool[5]
                y = tool[2] + hi * tool[4] + lip_point(tool, hi)[1] * tool[5]
                return hits(a, b, c, x, y, radius)
        return False
    if wp.length(a - tool[1]) < wp.length(tool[1] - tool[0]) + 4.0:
        return hits(a, b, c, tool[0], tool[1], radius)
    return False


@wp.kernel
def pierce(p: V, tool: V, contact: I, removed: I):
    i = wp.tid()
    j = i + i / (NV - 1)
    a = p[j]
    b = p[j + NV]
    c = p[j + NV + 1]
    d = p[j + 1]
    radius = 0.23
    if tool[6][0] > 0.5:
        radius = 0.66
    if ((removed[2 * i] == 0 and shear_contact(a, b, c, tool, radius))
        or (removed[2 * i + 1] == 0 and shear_contact(a, c, d, tool, radius))):
        wp.atomic_min(contact, 0, j)


@wp.kernel
def pierce_rim(p: V, faces: T, tool: V, contact: I):
    # The moving replacement triangles use the same swept edge and contact
    # margin as the intact exterior. There is no collision with the liquid cap.
    f = faces[wp.tid()]
    radius = wp.where(tool[6][0] > 0.5, 0.66, 0.23)
    if shear_contact(p[f[0]], p[f[1]], p[f[2]], tool, radius):
        wp.atomic_min(contact, 0, f[3])
