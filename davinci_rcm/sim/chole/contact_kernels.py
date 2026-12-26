"""Warp contact kernels. Finite compliance in solver units (mm per substep)."""

from .kernels import wp, V, I, T, W, F, H, follow, bed
from .contact import NC, LOCAL
from .tissue import STEP, NU, NV


@wp.func
def xyz(q: wp.vec4):
    return wp.vec3(q[0], q[1], q[2])


@wp.func
def closest(p: wp.vec3, a: wp.vec3, b: wp.vec3):
    d = b - a
    return wp.clamp(wp.dot(p - a, d) / (wp.dot(d, d) + 1.0e-8), 0.0, 1.0)


@wp.kernel
def relax_skin(base: V, delta: V, release: F, site: V):
    i = wp.tid()
    k = wp.where(i < (NU * NV) / 2, 0, 1)
    site[i] = base[i] + release[k] * delta[i]


@wp.kernel
def contact(
    x: V,
    rest: V,
    indices: T,
    weight: W,
    point: V,
    lookup: I,
    normal: V,
    hold: I,
    prev: W,
    curr: W,
    v: V,
    phase: float,
    correction: V,
    load: F,
    tool_id: I,
    holes: I,
    tooth: I,
    traction: V,
):
    i = wp.tid()
    site = lookup[i]
    if holes[(site / NV) * (NV - 1) + (site % NV) % (NV - 1)] != 0:
        correction[i] = wp.vec3(0.0)
        load[i] = 0.0
        tool_id[i] = -1
        return
    t = indices[i]
    w = weight[i]
    p = point[lookup[i]] + follow(x, rest, t, w)
    # Stick/slip is measured relative to the instantaneous moving leaf.
    speed = wp.vec3(0.0)
    fixed = int(0)
    for j in range(4):
        speed += w[j] * v[t[j]]
        if w[j] > 0.075 and hold[t[j]] != 0:
            fixed = hold[t[j]]
    best = float(0.0)
    correction[i] = wp.vec3(0.0)
    actor = int(-1)
    for k in range(NC):
        tip = curr[2 * k + 1]
        arm = int(tip[3])
        # The captured bite has its own friction-limited bilateral constraints.
        # It must not also be pushed out by its own unilateral contacts.
        if fixed != arm + 1:
            c = curr[2 * k]
            a0 = xyz(prev[2 * k])
            b0 = xyz(prev[2 * k + 1])
            a = wp.lerp(a0, xyz(c), phase)
            b = wp.lerp(b0, xyz(tip), phase)
            u = closest(p, a, b)
            dp = p - wp.lerp(a, b, u)
            r = c[3] + 0.13
            d2 = wp.dot(dp, dp)
            if d2 < r * r:
                dist = wp.sqrt(d2 + 1.0e-10)
                gap = r - dist
                if gap > best:
                    # Use the material side to resist a thin edge passing
                    # across the shell. Temper tangential drag on a wet wall.
                    n = dp / dist
                    if wp.dot(n, normal[i]) > 0.24:
                        n = -normal[i]
                    rel = speed - wp.lerp(xyz(c) - a0, xyz(tip) - b0, u) * 0.125
                    vt = rel - n * wp.dot(rel, n)
                    dn = wp.min(0.112, 0.63 * gap)
                    friction = wp.min(0.83, 0.26 * dn / (wp.length(vt) + 1.0e-6))
                    correction[i] = dn * n - friction * vt
                    best = gap
                    actor = arm
    # Feed the previous tick's tooth shear back into the corresponding
    # held quadrature patch. Never apply it after release or to another arm.
    if actor < 0 and fixed != 0 and tooth[site] != 0:
        owner = wp.where(tooth[site] <= 2, 1, 3)
        if fixed == owner:
            correction[i] = 0.006 * traction[site]
    load[i] = best
    tool_id[i] = actor


@wp.kernel
def transfer(x: V, old: V, weights: W, off: I, order: I, dx: V, compression: F, h: H, held: I):
    i = wp.tid()
    q = wp.vec3(0.0)
    mass = float(0.0)
    for j in range(off[i], off[i + 1]):
        e = order[j]
        u = e / 4
        c = weights[u][e % 4]
        q += c * dx[u]
        if wp.dot(dx[u], dx[u]) > 1.0e-10:
            mass += c
    q = q / wp.max(mass, 1.7)
    load = wp.min(1.0, wp.length(q) * 11.0)
    if held[i] != 0:
        load = wp.max(load, 0.86)
    compression[i] = wp.max(compression[i] * 0.978, load)
    a = x[i] + q
    # Limited tangential skin drag at the liver interface.
    z = bed(a, h) + 0.38
    if a[2] < z + 0.02:
        slip = a - old[i]
        amount = wp.min(0.27, 0.19 * wp.max(z + 0.02 - a[2], 0.0) / (wp.length(slip) + 1.0e-5))
        a = wp.vec3(a[0] - amount * slip[0], a[1] - amount * slip[1], wp.max(a[2], z))
    x[i] = a


@wp.kernel
def recoil(base: H, anchors: F, caps: W, dyn: H, vel: H, out: H, press: H, resp: F):
    i, j = wp.tid()
    ix = i + 80
    iy = j + 80
    x = float(i - 80) * STEP
    y = float(j - 80) * STEP
    traction = wp.min(1.5, 4.25 * anchors[i * LOCAL + j])
    excursion = resp[0] * (0.79 + 0.18 * wp.sin(0.063 * x + 0.035 * y + 0.96 * resp[0]))
    # Contact sees the same breathing, lifted bed as the travel limiter.
    z = base[ix, iy] + traction + excursion
    surf = wp.vec3(x, y, z)
    sink = float(0.0)
    # Bed contact differentiates the solid core from peripheral yielding
    # tissue. The shoulder displaces a wider region than the metal radius.
    for k in range(NC):
        c = caps[2 * k]
        a = xyz(c)
        b = xyz(caps[2 * k + 1])
        r = c[3]
        u = closest(surf, a, b)
        delta = wp.lerp(a, b, u) - surf
        rho = delta[0] * delta[0] + delta[1] * delta[1]
        width = 1.34 + 0.56 * r
        if rho < 12.0 * width * width and delta[2] < r + 0.5:
            contact_z = wp.max(0.0, r - delta[2] - 0.12 * rho)
            sink = wp.max(sink, wp.min(3.9, contact_z) * wp.exp(-0.5 * rho / (width * width)))
            # Project the lower metal envelope at this grid location. The
            # closest 3-D point alone underestimates an oblique tip's depth.
            ab = b - a
            u_xy = wp.clamp(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) /
                            (ab[0] * ab[0] + ab[1] * ab[1] + 1.0e-8), 0.0, 1.0)
            axis = wp.lerp(a, b, u_xy) - surf
            rho_xy = axis[0] * axis[0] + axis[1] * axis[1]
            if rho_xy < (r + .55) * (r + .55):
                depth = r + .09 - axis[2] - .33 * rho_xy
                sink = wp.max(sink, wp.min(3.9, depth))
    prev = dyn[i, j]
    lap = (
        dyn[wp.max(i - 1, 0), j]
        + dyn[wp.min(i + 1, 160), j]
        + dyn[i, wp.max(j - 1, 0)]
        + dyn[i, wp.min(j + 1, 160)]
        - 4.0 * prev
    )
    target = traction + excursion - 0.90 * sink
    speed = 0.47 * vel[i, j] + 0.42 * (target - prev) + 0.095 * lap
    disp = wp.clamp(prev + speed, -3.9, 1.7)
    if sink > 0.0:
        disp = wp.min(disp, traction + excursion - sink)
    fall = wp.clamp(float(wp.min(wp.min(i, j), wp.min(160 - i, 160 - j))) * 0.125, 0.0, 1.0)
    out[i, j] = disp * fall
    vel[i, j] = speed * fall
    press[i, j] = wp.max(press[i, j] * 0.89, wp.min(1.0, sink * 0.56)) * fall


@wp.kernel
def apply_floor(h: H, base: H, dyn: H, nxt: H, shrink: H):
    i, j = wp.tid()
    dyn[i, j] = nxt[i, j]
    h[i + 80, j + 80] = base[i + 80, j + 80] + nxt[i, j] - shrink[i, j]


@wp.kernel
def attach(base: V, h: H, root: V):
    i = wp.tid()
    p = base[i]
    root[i] = wp.vec3(p[0], p[1], bed(p, h) + 0.1)


@wp.kernel
def pressure(weights: W, ids: T, compression: F, output: F):
    i = wp.tid()
    s = float(0.0)
    for k in range(4):
        s += weights[i][k] * compression[ids[i][k]]
    output[i] = s


@wp.kernel
def serosa(p: V, normals: V, caps: W, out: V, skin_depth: F, blanch: F, load: F):
    # A thin compliant surface layer resolves metal features below the
    # tetrahedral spacing. Integrate in material coordinates so the compressed
    # patch is carried with the wall. The next sweep uses this same skin.
    i = wp.tid()
    q = p[i]
    n = normals[i]
    pressure = float(0.0)
    for k in range(NC):
        tip = caps[2 * k + 1]
        a = xyz(caps[2 * k])
        b = xyz(tip)
        axis = wp.lerp(a, b, closest(q, a, b))
        d = axis - q
        r = caps[2 * k][3]
        rad = r + 1.85
        gap = wp.dot(n, d)
        if wp.dot(d, d) < rad * rad and gap > -1.75:
            rho = wp.max(0.0, wp.dot(d, d) - gap * gap)
            width = 0.78 + 0.54 * r
            # Bilateral jaws already supply compression on captured nodes.
            scale = float(1.0)
            if int(tip[3]) != 1:
                scale = 0.30 * (1.0 - blanch[i])
            sink = scale * wp.max(0.0, r + 0.055 - gap - 0.13 * rho)
            sink = wp.min(1.23, sink) * wp.exp(-0.57 * rho / (width * width))
            pressure = wp.max(pressure, sink)
    last = skin_depth[i]
    rate = wp.where(pressure > last, 0.82, 0.36)
    disp = wp.lerp(last, pressure, rate)
    skin_depth[i] = disp
    out[i] = q - n * disp
    load[i] = wp.max(load[i] * 0.889, wp.min(1.0, pressure * 1.22))
    blanch[i] = wp.max(blanch[i], load[i])


@wp.kernel
def flow(p: W, v: W, h: H):
    # Damped ballistic drops transition to a thin film following the local
    # tangent plane, with different wall drag for blood and bile.
    i = wp.tid()
    a = p[i]
    if a[3] > 0.0:
        b = v[i]
        x = xyz(a)
        g = wp.vec3(0.0, -0.026, -0.082)
        u = 0.962 * xyz(b) + g
        dx = wp.vec3(0.5, 0.0, 0.0)
        dy = wp.vec3(0.0, 0.5, 0.0)
        if x[2] + u[2] <= bed(x + u, h) + 0.18:
            n = wp.normalize(wp.vec3(bed(x - dx, h) - bed(x + dx, h), bed(x - dy, h) - bed(x + dy, h), 1.0))
            drag = wp.where(b[3] == 2.0, 0.88, 0.78)
            u = drag * (u - wp.dot(u, n) * n)
            u *= wp.min(1.0, 0.32 / wp.max(1.0e-6, wp.length(u)))
            x += u
            x[2] = bed(x, h) + 0.125
        else:
            x += u
        p[i] = wp.vec4(x[0], x[1], x[2], a[3] - 1.0)
        v[i] = wp.vec4(u[0], u[1], u[2], b[3])
