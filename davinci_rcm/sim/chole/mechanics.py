"""Committed-tick contact, cohesive attachment and two-species surface flow."""

from .kernels import wp, V, W, T, F, H, I, follow, bed, jaw_space
from .tissue import NU, NV
from .kernels import lip_point
from .shears import TIPS
from .contact import LOCAL


@wp.kernel
def cavity_gradient(x: V, nodes: I, offset: I, edges: wp.array(dtype=wp.vec2i),
                    gradient: V, terms: wp.array(dtype=wp.vec2)):
    # Only interior boundary vertices participate. Gather each one-ring
    # from a frozen position field, with a consistent outward winding.
    j = wp.tid()
    i = nodes[j]
    p = x[i]
    g = wp.vec3(0.0)
    for k in range(offset[i], offset[i + 1]):
        pair = edges[k]
        g += wp.cross(x[pair[0]] - p, x[pair[1]] - p)
    g *= 1.0 / 6.0
    gradient[j] = g
    terms[j] = wp.vec2(wp.dot(g, p) / 3.0, wp.dot(g, g))


@wp.kernel
def partial_sum(terms: wp.array(dtype=wp.vec2), sums: wp.array(dtype=wp.vec2)):
    j = wp.tid()
    s = wp.vec2(0.0)
    for k in range(j, terms.shape[0], sums.shape[0]):
        s += terms[k]
    sums[j] = s


@wp.kernel
def enclose(x: V, nodes: I, gradient: V, sums: wp.array(dtype=wp.vec2), target: F):
    # One compliant volume projection after contact, before the existing
    # element barrier. Fixed reduction order avoids floating-point atomics.
    j = wp.tid()
    s = wp.vec2(0.0)
    for k in range(sums.shape[0]):
        s += sums[k]
    step = gradient[j] * ((target[0] - s[0]) / (s[1] + 60.0))
    x[nodes[j]] += step * wp.min(1.0, 0.04 / wp.max(wp.length(step), 1.0e-7))


# One leaf identifier per sample. No force on missing cells of a fenestrated jaw.
@wp.kernel
def bite(p: V, axes: V, profiles: W, raw: V, leaf: I, crest: F):
    i = wp.tid()
    q = p[i]
    best = float(0.0)
    shift = wp.vec3(0.0)
    ident = int(0)
    peak = float(0.0)
    for k in range(4):
        axis = axes[4 * k + 1] * float(2 * (k % 2) - 1)
        r = q - axes[4 * k]
        x = wp.dot(r, axis)
        y = 25.0 * (wp.dot(r, axes[4 * k + 2]) - 10.0)
        z = 25.0 * (wp.dot(r, axes[4 * k + 3]) + 3.2)
        u = int(wp.floor(y + 0.5))
        v = int(wp.floor(z + 0.5))
        if u >= 0 and u < 288 and v >= 0 and v < 161 and x > 0.0:
            a = profiles[(k * 288 + u) * 161 + v]
            if a[0] > -7.0 and x < a[1] + 0.36:
                # Interpolate only within a continuous patch. A sample in
                # the fenestration cannot borrow contact from a nearby rail.
                if y >= 0.0 and y < 287.0 and z >= 0.0 and z < 160.0:
                    j = (k * 288 + int(y)) * 161 + int(z)
                    b = profiles[j]
                    c = profiles[j + 1]
                    e = profiles[j + 161]
                    f = profiles[j + 162]
                    if wp.min(wp.min(b[0], c[0]), wp.min(e[0], f[0])) > -7.0:
                        t = wp.frac(z)
                        a = wp.lerp(wp.lerp(b, c, t), wp.lerp(e, f, t), wp.frac(y))
                # Rounded tooth shoulders, including the boundaries of windows.
                d = wp.clamp(x - a[0], 0.0, 1.48) * a[2] * wp.clamp((a[1] + 0.36 - x) * 2.75, 0.0, 1.0)
                if d > best:
                    best = d
                    ident = k + 1
                    shift = -axis * d
                    peak = a[3] * wp.min(1.0, 2.45 * d)
    raw[i] = shift
    leaf[i] = ident
    crest[i] = peak


@wp.kernel
def tooth_drag(p: V, axes: V, raw: V, leaf: I, crest: F, holes: I, film: F,
               anchor: W, traction: V, offset: F):
    # A material point stores its last sticking coordinates in the *leaf*
    # frame. This removes rigid jaw motion, including wrist rotation. A
    # saturated contact slides by moving the anchor along the metal.
    i = wp.tid()
    site = (i / NV) * (NV - 1) + (i % NV) % (NV - 1)
    k = leaf[i] - 1
    if holes[site] != 0:
        raw[i] = wp.vec3(0.0)
        leaf[i] = 0
        crest[i] = 0.0
        anchor[i] = wp.vec4(0.0)
        traction[i] = wp.vec3(0.0)
        offset[i] = 0.0
        return
    if k < 0:
        anchor[i] = wp.vec4(0.0)
        traction[i] *= 0.61
        offset[i] = 0.0
        return
    last = anchor[i]
    rel = p[i] - axes[4 * k]
    along = axes[4 * k + 2]
    across = axes[4 * k + 3]
    uv = wp.vec2(wp.dot(rel, along), wp.dot(rel, across))
    drag = wp.vec2(0.0)
    if int(last[2]) == k + 1:
        drag = wp.vec2(last[0], last[1]) - uv
    # The rounded ridges resist longitudinal motion. Local bile film
    # reduces the friction cap, even before a drop leaves the surface.
    wet = film[site] / (film[site] + 0.006)
    cap = wp.min(0.29, wp.length(raw[i]) * (0.19 + 0.22 * crest[i])) * (1.0 - 0.48 * wet)
    scaled = wp.vec2(drag[0], 1.36 * drag[1])
    slip = wp.max(0.0, wp.length(scaled) - cap)
    drag *= wp.min(1.0, cap / wp.max(1.0e-7, wp.length(scaled)))
    hold = uv + 0.945 * drag
    anchor[i] = wp.vec4(hold[0], hold[1], float(k + 1), slip)
    traction[i] = along * drag[0] + across * drag[1]
    offset[i] = wp.length(drag)


@wp.kernel
def drape(p: V, shear: V, leaf: I, holes: I, out: V):
    # Carry the local tangential displacement into the unloaded shoulders.
    # Use a frozen displacement field and wrap only the circumferential seam.
    i = wp.tid()
    u = i / NV
    v = i % NV
    out[i] = p[i]
    if u == 0 or u == NU - 1 or holes[u * (NV - 1) + v % (NV - 1)] != 0:
        return
    a = u * NV + (v + NV - 2) % (NV - 1)
    b = u * NV + (v + 1) % (NV - 1)
    t = shear[a] + shear[b] + shear[i - NV] + shear[i + NV]
    if leaf[i] != 0:
        out[i] = p[i] + 0.81 * shear[i] + 0.0475 * t
    else:
        out[i] = p[i] + 0.49 * shear[i] + 0.1275 * t


@wp.kernel
def recover(p: V, raw: V, crest: F, memory: V, creep: V, skin: W, blanch: F, out: V, depth: F):
    i = wp.tid()
    u = i / NV
    v = i % NV
    # Material space low-pass across the circumferential seam. The loaded
    # tooth centre deforms more than the shoulders. A released fold relaxes.
    a = u * NV + wp.where(v == 0, NV - 2, v - 1)
    b = u * NV + wp.where(v == NV - 1, 1, v + 1)
    c = wp.max(i - NV, v)
    d = wp.min(i + NV, (NU - 1) * NV + v)
    crown = crest[i]
    # A crown carries a sharper imprint than the sloping faces between teeth.
    # The neighbouring compliant layer bulges beyond the edge of a rail.
    around = 0.25 * (raw[a] + raw[b] + raw[c] + raw[d])
    if u == 0 or u == NU - 1:
        around = raw[i]
    weight = 0.58 + 0.27 * crown
    z = wp.lerp(around, raw[i], weight)
    z -= 0.23 * around * (1.0 - wp.min(1.0, 4.0 * wp.length(raw[i])))
    prev = memory[i]
    loading = wp.dot(z, z) > wp.dot(prev, prev)
    # Two relaxation times. The slow term builds only during actual contact.
    fast = wp.lerp(prev, z, wp.where(loading, 0.86, 0.43))
    slow = wp.lerp(creep[i], z, wp.where(loading, 0.108, 0.061))
    memory[i] = fast
    creep[i] = slow
    disp = 0.89 * fast + 0.11 * slow
    depth[i] = wp.length(disp)
    # Pressure colour and wetting history stay at the material sample after
    # the metal leaves. Neither is updated by drawing another camera frame.
    old = skin[i]
    print_depth = wp.max(crown, old[0] * 0.909)
    load = wp.min(1.0, 1.44 * wp.length(z) + 0.42 * crown)
    pale = wp.lerp(old[1], load, wp.where(load > old[1], 0.20, 0.055))
    skin[i] = wp.vec4(print_depth, pale, old[2], old[3])
    blanch[i] = wp.max(blanch[i], wp.min(1.0, depth[i] * 1.37))
    out[i] = p[i] + disp


@wp.func
def free_path(p: wp.vec3, axes: V, profiles: W):
    # Same material chart as bite(). Holes have no inner or outer face.
    for k in range(4):
        q = p - axes[4 * k]
        x = wp.dot(q, axes[4 * k + 1]) * float(2 * (k % 2) - 1)
        u = int(wp.floor(25.0 * (wp.dot(q, axes[4 * k + 2]) - 10.0) + 0.5))
        v = int(wp.floor(25.0 * (wp.dot(q, axes[4 * k + 3]) + 3.2) + 0.5))
        if u >= 0 and u < 288 and v >= 0 and v < 161 and x > 0.0:
            a = profiles[(k * 288 + u) * 161 + v]
            if a[0] > -7.0 and x >= a[0] - 0.035 and x <= a[1] + 0.12:
                return False
    return True


@wp.kernel
def extrusion(p: V, normal: V, depth: F, crest: F, teeth: I, axes: V, profiles: W, rise: F, out: V):
    # Resolve the cuff displaced into unloaded valleys and jaw windows. Read
    # neighbouring compression from a frozen grid, including the periodic seam.
    i = wp.tid()
    u = i / NV
    v = i % NV
    q = p[i]
    out[i] = q
    prev = rise[i]
    rise[i] = 0.0
    if u < 3 or u >= NU - 3 or teeth[i] != 0:
        return
    load = float(0.0)
    # Two longitudinal and four circumferential shoulder samples per side.
    for k in range(1, 5):
        for side in range(2):
            j = (side * 2 - 1) * k
            a = u * NV + (v + NV - 1 + j) % (NV - 1)
            load += (1.16 - 0.18 * float(k)) * depth[a] * (1.0 + 0.63 * crest[a])
            if k <= 2:
                b = i + j * NV
                load += (1.61 - 0.42 * float(k)) * depth[b] * (1.0 + 0.51 * crest[b])
    target = wp.min(0.38, load * 0.118) * (1.0 - wp.min(1.0, 2.4 * depth[i]))
    h = wp.lerp(prev, target, wp.where(target > prev, 0.48, 0.158))
    if h < 0.0001:
        return
    # Bound the proposed excursion by both rails, including a mid-point test
    # so even thin crests can block an outward step.
    offset = normal[i] * h
    if not free_path(q, axes, profiles) or not free_path(q + 0.5 * offset, axes, profiles):
        return
    if not free_path(q + offset, axes, profiles):
        h *= 0.5
    rise[i] = h
    out[i] = q + normal[i] * h


@wp.func
def hook_at(a: wp.vec3, b: wp.vec3, c: wp.vec3, d: wp.vec3):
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
    return wp.where(wp.length(e + s * u - t * v) < 1.06, s, -1.0)


@wp.func
def blade_at(p: wp.vec3, q: wp.vec3, tool: V, old: wp.vec4):
    # Material coordinates of a strand in the open throat. Track this point
    # until the two edges meet, it slides clear, or the blades reopen.
    a = jaw_space(p, tool)
    b = jaw_space(q, tool)
    u = float(-1.0)
    r = float(0.0)
    opening = tool[6][2]
    prior = tool[6][1]
    lo = tool[7][0]
    retained = bool(False)
    if old[0] > 0.0 and opening <= prior:
        h = wp.lerp(a, b, old[0])
        if wp.abs(h[1] - old[1]) < 0.65 and wp.abs(h[2] - old[2]) < 0.53 and wp.abs(h[0]) < old[3] + 0.42:
            u = old[0]
            r = old[1]
            retained = True
    if u < 0.0:
        if wp.max(a[1], b[1]) < lo or wp.min(a[1], b[1]) > tool[TIPS - 1][0]:
            return wp.vec4(0.0)
        # Clip the line against the *curved* bevel in the YZ plane.
        # Only tissue already between the inner edges can be gathered.
        for k in range(8, TIPS - 1):
            aa = tool[k]
            bb = tool[k + 1]
            if bb[0] >= lo and wp.min(a[1], b[1]) <= bb[0] and wp.max(a[1], b[1]) >= aa[0]:
                slope = (bb[1] - aa[1]) / (bb[0] - aa[0])
                az = a[2] - aa[1] - slope * (a[1] - aa[0])
                bz = b[2] - aa[1] - slope * (b[1] - aa[0])
                v = float(0.5)
                if wp.abs(az - bz) > 1.0e-6:
                    v = wp.clamp(az / (az - bz), 0.001, 0.999)
                h = wp.lerp(a, b, v)
                if h[1] >= wp.max(lo, aa[0]) and h[1] <= bb[0] and wp.abs(wp.lerp(az, bz, v)) <= 0.12:
                    angle = wp.lerp(aa[2], bb[2], (h[1] - aa[0]) / (bb[0] - aa[0]))
                    width = h[1] * wp.sin(0.5 * (wp.max(opening, prior) - angle))
                    if wp.abs(h[0]) <= width + 0.06:
                        u = v
                        r = h[1]
                        break
    if u <= 0.0:
        return wp.vec4(0.0)
    station = lip_point(tool, r)
    width = wp.max(0.0, r * wp.sin(0.5 * (wp.max(opening, prior) - station[2])))
    if retained:
        width = wp.max(width, old[3])
    return wp.vec4(u, r, station[1], width)


@wp.func
def push_to_edge(a: wp.vec3, b: wp.vec3, tool: V, hit: wp.vec4):
    station = lip_point(tool, hit[1])
    gap = wp.max(0.0, hit[1] * wp.sin(0.5 * (tool[6][2] - station[2])))
    p = wp.lerp(a, b, hit[0])
    local = jaw_space(p, tool)
    x = wp.clamp(local[0], -gap, gap)
    d = tool[2] + x * tool[3] + hit[1] * tool[4] + hit[2] * tool[5] - p
    return wp.vec4(d[0], d[1], d[2], hit[0])


@wp.func
def crossed(hit: wp.vec4, tool: V):
    return (tool[6][0] > 1.5 and tool[7][0] < hit[1] and hit[1] <= tool[7][1])


@wp.func
def bent_at(d: wp.vec4, u: float):
    if d[3] <= 0.0:
        return wp.vec3(0.0)
    t = wp.min(u / d[3], (1.0 - u) / (1.0 - d[3]))
    return t * wp.vec3(d[0], d[1], d[2])


@wp.kernel
def fracture_step(
    x: V,
    rest: V,
    ids: T,
    weights: W,
    top: V,
    base: V,
    lengths: F,
    status: I,
    tool: V,
    active: int,
    bonds: W,
    prior: I,
    fracture: W,
    severed: W,
    grasp: W,
    bend: W,
    exposed: I,
):
    i = wp.tid()
    p = top[i] + follow(x, rest, ids[i], weights[i])
    u = base[i] - p
    length = wp.max(wp.length(u), 0.001)
    e = wp.max(length - lengths[i], 0.0)
    if status[i] == 0:
        mat = bonds[i]
        strain = e / lengths[i]
        # Use only the last committed front. No concurrent reads of newly
        # split neighbours, so CUDA scheduling cannot steer the crack.
        edge = int(0)
        if i >= 8 and prior[i - 8] != 0:
            edge += 1
        if i + 8 < status.shape[0] and prior[i + 8] != 0:
            edge += 1
        if i % 8 > 0 and prior[i - 1] != 0:
            edge += 1
        if i % 8 < 7 and prior[i + 1] != 0:
            edge += 1
        ratio = strain * (1.0 + 0.045 * float(edge)) / mat[0]
        soft = wp.max(fracture[i][1], wp.clamp((ratio - 0.57) / 0.43, 0.0, 1.0))
        pos = float(-1.0)
        if ratio >= 1.0:
            pos = mat[2]
            status[i] = 2
        elif active == 1:
            if tool[7][2] > 0.5:
                hit = blade_at(base[i], p, tool, grasp[i])
                grasp[i] = hit
                bend[i] = wp.vec4(0.0)
                if hit[0] > 0.0:
                    bend[i] = push_to_edge(base[i], p, tool, hit)
                    if crossed(hit, tool):
                        pos = hit[0]
            elif tool[6][0] > 0.5:
                pos = hook_at(base[i], p, tool[0], tool[1])
            if exposed[i] == 0:
                pos = -1.0
            if pos >= 0.0:
                status[i] = 1
        if status[i] != 0:
            # Capture the actual substep of rupture. Each free end must
            # stop following the opposite organ as the gap opens.
            severed[i] = wp.vec4(-u[0], -u[1], -u[2], 1.0)
        fracture[i] = wp.vec4(pos, soft, strain, mat[3])
    elif active == 1:
        span = severed[i]
        severed[i] = wp.vec4(span[0], span[1], span[2], wp.min(32.0, span[3] + 1.0))


@wp.kernel
def shear(x: V, rest: V, ids: T, weights: W, top: V, base: V, status: I, tool: V,
          active: int, weave: W, cross: W, bend: W, held: W, exposed: I):
    # One owner per chord, gathering from the completed primary-fracture
    # pass. Both endpoints see the same force in the next projection.
    i = wp.tid()
    j = i + 8
    if cross[i][3] < 0.0:
        return
    if status[i] != 0 or status[j] != 0:
        cross[i] = wp.vec4(0.0, 0.0, 0.0, -2.0)
        return
    w = weave[i]
    a = wp.lerp(base[i], top[i] + follow(x, rest, ids[i], weights[i]), w[0])
    b = wp.lerp(base[j], top[j] + follow(x, rest, ids[j], weights[j]), w[1])
    a += bent_at(bend[i], w[0])
    b += bent_at(bend[j], w[1])
    length = wp.max(0.001, wp.length(b - a))
    stretch = wp.max(0.0, length - w[2])
    ratio = stretch / (w[2] * w[3])
    if ratio >= 1.0:
        cross[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
        return
    if active == 1:
        hit = float(-1.0)
        if tool[7][2] > 0.5:
            capture = blade_at(a, b, tool, held[i])
            held[i] = capture
            if crossed(capture, tool):
                hit = capture[0]
        elif tool[6][0] > 0.5:
            hit = hook_at(a, b, tool[0], tool[1])
        if hit >= 0.0 and exposed[i] != 0 and exposed[j] != 0:
            cross[i] = wp.vec4(0.0, 0.0, 0.0, -3.0)
            return
    force = (0.000032 * (0.64 + w[3]) * stretch / length) * (b - a)
    cross[i] = wp.vec4(force[0], force[1], force[2], ratio)


@wp.kernel
def links(
    x: V,
    rest: V,
    ids: T,
    weights: W,
    top: V,
    base: V,
    lengths: F,
    status: I,
    delta: V,
    offset: int,
    bonds: W,
    fracture: W,
    weave: W,
    cross: W,
    bend: W,
):
    i = wp.tid()
    force = wp.vec3(0.0)
    if status[i] == 0:
        u = base[i] - top[i] - follow(x, rest, ids[i], weights[i])
        length = wp.max(wp.length(u), 0.001)
        d = bend[i]
        if d[3] > 0.0:
            # Tension follows the two spans either side of the moving nip.
            pull = wp.vec3(d[0], d[1], d[2])
            upper = (1.0 - d[3]) * u + pull
            length = wp.length(upper) + wp.length(d[3] * u - pull)
            u = upper * length / wp.max(wp.length(upper), 0.001)
        e = wp.max(length - lengths[i], 0.0)
        force = (0.000092 * bonds[i][1] * (1.0 - 0.62 * fracture[i][1]) * e / length) * u
        if i < cross.shape[0]:
            right = cross[i]
            force += weave[i][0] * wp.vec3(right[0], right[1], right[2])
        if i >= 8:
            left = cross[i - 8]
            force -= weave[i - 8][1] * wp.vec3(left[0], left[1], left[2])
    for j in range(4):
        delta[offset + 4 * i + j] = weights[i][j] * force


@wp.kernel
def protect(x: V, tet: T, ref: F, delta: V, approach: I, step: int):
    # Signed volume projection local to compressed elements. Shared vertices
    # gather in deterministic order before the global admissibility check.
    i = wp.tid()
    t = tet[i]
    a = x[t[0]]
    b = x[t[1]] - a
    c = x[t[2]] - a
    d = x[t[3]] - a
    six = 6.0 * ref[i]
    deficit = 0.345 * six - wp.dot(b, wp.cross(c, d))
    if deficit > 0.0:
        wp.atomic_add(approach, step, 1)
        g1 = wp.cross(c, d)
        g2 = wp.cross(d, b)
        g3 = wp.cross(b, c)
        g0 = -g1 - g2 - g3
        scale = deficit / (1.0e-10 + wp.dot(g0, g0) + wp.dot(g1, g1) + wp.dot(g2, g2) + wp.dot(g3, g3))
        delta[4 * i] = scale * g0
        delta[4 * i + 1] = scale * g1
        delta[4 * i + 2] = scale * g2
        delta[4 * i + 3] = scale * g3
    else:
        for j in range(4):
            delta[4 * i + j] = wp.vec3(0.0)


@wp.kernel
def heal(x: V, offset: I, incident: I, degree: I, delta: V, approach: I, step: int):
    i = wp.tid()
    if approach[step] > 0:
        correction = wp.vec3(0.0)
        count = float(0.0)
        for j in range(offset[i], offset[i] + degree[i]):
            d = delta[incident[j]]
            if wp.dot(d, d) > 0.0:
                correction += d
                count += 1.0
        x[i] += correction / wp.max(1.0, count)


# One volume packet is transferred once, on impact. Integer counters make
# co-located impacts deterministic. Surface state is depth in mm on .5 mm cells.
Film = wp.array2d(dtype=wp.vec2)


@wp.kernel
def cohere(p: W, velocity: W, impulse: V):
    # Resolve nearby packets of the same liquid against a frozen state.
    # Emission order is a bounded neighbour list in the circular buffer.
    # Pairs use the same support and opposite impulses, including at wrap.
    i = wp.tid()
    a = p[i]
    total = wp.vec3(0.0)
    if a[3] > 0.0:
        vi = velocity[i]
        for delta in range(-24, 25):
            j = (i + p.shape[0] + delta) % p.shape[0]
            b = p[j]
            if i != j and b[3] > 0.0 and velocity[j][3] == vi[3]:
                d = wp.vec3(b[0] - a[0], b[1] - a[1], b[2] - a[2])
                r = wp.length(d)
                if r < 1.13:
                    vj = velocity[j]
                    dv = wp.vec3(vj[0] - vi[0], vj[1] - vi[1], vj[2] - vi[2])
                    w = 1.0 - r / 1.13
                    # Matching pair coefficients preserve momentum. A fast
                    # blood filament stretches more easily than a slow pool.
                    visc = 0.015 + 0.015 / (1.0 + 42.0 * wp.dot(dv, dv))
                    drag = wp.where(vi[3] == 2.0, 0.018, visc)
                    # Weak repulsion at the core prevents point collapse.
                    pull = wp.clamp(0.008 * (r - 0.19), -0.0018, 0.0038)
                    total += w * (pull * d / wp.max(0.01, r) + drag * dv)
    impulse[i] = total


@wp.kernel
def neck(p: W, v: W, impulse: V, links: I, surface: V):
    # A newly shed cluster retains a short viscous neck to its moving
    # material sample. Broken links never reform, even on a return pass.
    i = wp.tid()
    root = links[i] - 1
    if root < 0:
        return
    a = p[i]
    b = v[i]
    delta = surface[root] - wp.vec3(a[0], a[1], a[2])
    span = wp.length(delta)
    age = 54.0 - a[3]
    if b[3] != 2.0 or span >= 2.45 - 0.115 * age or age >= 8.0:
        links[i] = 0
        return
    axis = delta / wp.max(span, 0.001)
    separation = wp.max(0.0, -wp.dot(axis, wp.vec3(b[0], b[1], b[2])))
    tension = wp.min(0.039, 0.019 * wp.max(0.0, span - 0.31) + 0.053 * separation)
    impulse[i] += axis * (tension * (1.0 - 0.091 * age))


@wp.kernel
def land(p: W, v: W, h: H, rain: I, impulse: V):
    i = wp.tid()
    a = p[i]
    if a[3] > 0.0:
        b = v[i]
        u = 0.96 * wp.vec3(b[0], b[1], b[2]) + wp.vec3(0.0, -0.026, -0.082) + impulse[i]
        q = wp.vec3(a[0], a[1], a[2]) + u
        life = a[3] - 1.0
        if q[2] <= bed(q, h) + 0.12:
            x = wp.clamp(int(80.5 + 2.0 * q[0]), 0, LOCAL - 1)
            y = wp.clamp(int(80.5 + 2.0 * q[1]), 0, LOCAL - 1)
            wp.atomic_add(rain, (x * LOCAL + y) * 2 + wp.where(b[3] == 2.0, 1, 0), 1)
            life = 0.0
        p[i] = wp.vec4(q[0], q[1], q[2], life)
        v[i] = wp.vec4(u[0], u[1], u[2], b[3])


@wp.kernel
def ripple(rain: I, f: Film, wave: Film, out: Film):
    # Optical free surface height and velocity. Impact depresses the centre,
    # a damped wave propagates through wet neighbours, never through dry bed.
    # These offsets perturb reflection only. Deposit owns the packet volume.
    i, j = wp.tid()
    k = 2 * (i * LOCAL + j)
    hits = float(rain[k] + rain[k + 1])
    liquid = f[i, j]
    wet = wp.min(1.0, hits + 21.0 * (liquid[0] + liquid[1]))
    a = wave[i, j]
    lap = (
        wave[wp.max(0, i - 1), j][0] + wave[wp.min(LOCAL - 1, i + 1), j][0]
        + wave[i, wp.max(0, j - 1)][0] + wave[i, wp.min(LOCAL - 1, j + 1)][0] - 4.0 * a[0]
    )
    speed = 0.77 * a[1] + 0.27 * lap - 0.067 * a[0] - 0.038 * wp.sqrt(hits)
    out[i, j] = wp.vec2(wp.clamp(a[0] + speed, -0.12, 0.12), speed) * wet


@wp.kernel
def deposit(rain: I, f: Film):
    i, j = wp.tid()
    k = 2 * (i * LOCAL + j)
    f[i, j] = f[i, j] + wp.vec2(0.184 * float(rain[k]), 0.238 * float(rain[k + 1]))
    rain[k] = 0
    rain[k + 1] = 0


@wp.func
def flow(a: wp.vec2, s: float):
    # At most 21 percent to one neighbour, with a thin adherent residue.
    return wp.vec2(
        wp.min(0.21, 0.146 * s) * wp.max(0.0, a[0] - 0.012),
        wp.min(0.21, 0.239 * s) * wp.max(0.0, a[1] - 0.006),
    )


@wp.kernel
def transport(f: Film, h: H, dst: Film):
    i, j = wp.tid()
    a = f[i, j]
    da = wp.vec2(0.0)
    for k in range(4):
        x = wp.clamp(i + wp.where(k < 2, 2 * k - 1, 0), 0, LOCAL - 1)
        y = wp.clamp(j + wp.where(k > 1, 2 * k - 5, 0), 0, LOCAL - 1)
        b = f[x, y]
        s = (h[i + 80, j + 80] - h[x + 80, y + 80]) + 0.158 * float(j - y) + (a[0] + a[1]) - (b[0] + b[1])
        da += flow(b, wp.max(-s, 0.0)) - flow(a, wp.max(s, 0.0)) + 0.016 * (b - a)
    dst[i, j] = a + da


# Bile retained on the sac is transported on the moving, periodic skin.
# Store volume per material cell. The area is estimated from rest triangles.
@wp.func
def potential(p: wp.vec3):
    return p[2] + 0.316 * p[1]


@wp.kernel
def runoff(src: F, area: F, p: V, holes: I, dst: F):
    i = wp.tid()
    r = i / (NV - 1)
    v = i % (NV - 1)
    a = src[i]
    p0 = p[r * NV + v]
    delta = float(0.0)
    for k in range(4):
        u = wp.clamp(r + wp.where(k < 2, 2 * k - 1, 0), 0, NU - 1)
        w = (v + NV - 1 + wp.where(k > 1, 2 * k - 5, 0)) % (NV - 1)
        j = u * (NV - 1) + w
        b = src[j]
        p1 = p[u * NV + w]
        s = (potential(p0) - potential(p1) + 0.72 * (a / area[i] - b / area[j])) / wp.max(
            0.21, wp.length(p1 - p0)
        )
        if holes[i] == 0 and holes[j] == 0:
            delta += 0.018 * (b - a) + 0.208 * (wp.clamp(-s, 0.0, 1.0) * b - wp.clamp(s, 0.0, 1.0) * a)
    dst[i] = a + delta
