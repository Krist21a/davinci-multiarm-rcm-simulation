"""Millimetre template, conforming tetrahedra and skin bindings for the local field."""

from functools import lru_cache
import numpy as np
from .anatomy import sac, liver_z, liver_edge, capsule_folds
from .mesh import grid, xyz
from .atlas_shape import liver_relief, wall

NX, NA = 27, 20
NS = 1 + NA * 2
CAP = 4  # solid terminal slabs support the two instrument cuffs
NU, NV = 225, 159
BUNDLES, ROWS = 136, 8
LIFT = 0.62
EXTENT = 80.0
STEP = 0.5


def respiration(frame):
    """Synthetic bed excursion in mm. Time comes only from accepted ticks."""
    # A faster rise and a longer return, with slow modulation between cycles.
    phase = frame / 144.0
    t = (phase + 0.022 * np.sin(1.57 * phase)) % 1.0
    ramp = t / 0.405 if t < 0.405 else (1.0 - t) / 0.595
    return float((0.55 + 0.058 * np.sin(1.83 * phase)) * ramp * ramp * (3.0 - 2.0 * ramp))


def field(x, y):
    # Recess the fundal seat. In M1 the back of the static sac overlapped the liver.
    depression = 7.65 * np.exp(-(((x - 15.0) / 13.9) ** 2) - ((y - 11.0) / 13.8) ** 2)
    roll = np.arcsin(np.clip((y - liver_edge(x)) / 7.0, -1, 0))
    margin = (7.6 + 1.4 * np.sin(x * 0.124)) * (np.cos(roll) - 1)
    return liver_z(x, y) - depression + margin + liver_relief(x, y) + texture_z(x, y) + capsule_folds(x, y)


def texture_z(x, y):
    # Surface relief is part of the contact field as well as the render.
    plate = np.exp(-(((x + 2.0) / 21.0) ** 2) - ((y + 8.8 - 0.1 * x) / 6.0) ** 2)
    return (
        0.138 * np.sin(0.44 * x + 0.13 * y) * np.cos(0.22 * x - 0.31 * y)
        + 0.058 * np.sin(0.85 * x - 0.17 * y) * np.sin(y * 0.98)
        + plate
        * (
            0.162 * np.sin(1.71 * x + 0.4 * y)
            + 0.116 * np.cos(1.12 * y - 0.52 * x)
            + 0.084 * np.sin(2.91 * x + 1.4 * y)
        )
    )


def shape(u, a):
    a = (a + np.pi) % (2 * np.pi) - np.pi
    p = wall(u, a, sac(u, a, LIFT))
    # Smoothly close the end caps, including the UV seam.
    k = np.clip(140 * np.minimum(u, 1 - u), 0, 1)[..., None]
    end = np.where((u < 0.5)[..., None], sac(0.0, 0.0, LIFT), sac(1.0, 0.0, LIFT))
    return k * p + (1 - k) * end


def boundary(cells):
    """Oriented boundary of positively wound tetrahedra, without internal faces."""
    f = cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, first, count = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    return f[first[count == 1]]


def lattice():
    # A conforming split of triangular prisms. Sorting the base triangle forces
    # adjacent cells to choose the same diagonal on every shared quad.
    u, v = grid(NX, NA + 1)
    u = 0.023 + 0.970 * u[:, :-1]
    p = shape(u, (v[:, :-1] - 0.5) * 2 * np.pi)
    center = p.mean(1, keepdims=True)
    # Cross sections are planar to prevent inverted wedges at the two poles.
    p[:, :, 0] = center[:, :, 0]
    p = 0.6 * p + 0.2 * np.roll(p, 1, 1) + 0.2 * np.roll(p, -1, 1)
    # Thicker transition into the solid ends. The middle has two independent
    # moving surfaces, with no solid constraints passing through the fluid.
    phase = np.clip((np.minimum(np.arange(NX), np.arange(NX)[::-1]) - 2) / 5.0, 0, 1)
    radius = 0.49 + 0.275 * phase**2 * (3.0 - 2.0 * phase)
    inside = np.concatenate([center, center + radius[:, None, None] * (p - center), p], axis=1)
    # Add the longitudinal shear of the surface as a global affine shear per slice.
    inside[:, :, 0] += -0.118 * (inside[:, :, 1] - center[:, :, 1])
    x = inside.reshape(-1, 3)
    cells = []
    for j in range(NA):
        a, b = j + 1, (j + 1) % NA + 1
        for tri in ((0, a, b), (a, a + NA, b + NA), (a, b, b + NA)):
            i, k, l = sorted(tri)
            cells.extend([(i, k, l, l + NS), (i, k, k + NS, l + NS), (i, i + NS, k + NS, l + NS)])
    t = (np.array(cells)[None, :, :] + np.arange(NX - 1)[:, None, None] * NS).reshape(-1, 4)

    def D():
        return (x[t[:, 1:]] - x[t[:, :1]]).transpose(0, 2, 1)

    neg = np.linalg.det(D()) < 0
    t[neg] = t[neg][:, [0, 2, 1, 3]]
    dm = D()
    vol = np.linalg.det(dm) / 6
    if vol.min() < 0.002:
        raise ValueError("Degenerate tetrahedron")
    slab = t.min(1) // NS
    empty = (t % NS == 0).any(1) & (slab >= CAP) & (slab < NX - 1 - CAP)
    inner, outer = boundary(t[empty]), boundary(t)
    kept = np.unique(t[~empty])
    remap = np.full(len(x), -1, "i4")
    remap[kept] = np.arange(len(kept))
    return dict(
        x=x[kept].astype("f4"), t=remap[t[~empty]], B=np.linalg.inv(dm[~empty]).astype("f4"),
        vol=vol[~empty], inner=remap[inner], outer=remap[outer],
        exterior=kept % NS > NA, remap=remap,
    )


def bind(u, v):
    a = np.clip((u - 0.023) / 0.970 * (NX - 1), 0, NX - 1.0001)
    b = (v % 1.0) * NA
    i, j = a.astype(int), b.astype(int)
    s, t = a - i, b - j
    k = i * NS + NA + 1
    ids = xyz(k + j, k + (j + 1) % NA, k + j + NS, k + (j + 1) % NA + NS)
    weights = xyz((1.0 - s) * (1.0 - t), (1.0 - s) * t, s * (1.0 - t), s * t)
    return ids.reshape(-1, 4).astype("i4"), weights.reshape(-1, 4).astype("f4")


def relaxed(skin):
    """Alternative stress-free geometry of the thin folded layer at each pole.

    Flatten the longitudinal cusp, restore transverse fullness and iron out
    traction folds. The differential lives in material space on the same grid.
    The deep volume still evolves under XPBD.
    """
    p = skin.reshape(NU, NV, 3)
    out = p.copy()
    for ring, span, tip, direction in ((out, 26, 2.66, 1.0), (out[::-1], 20, 2.42, -1.0)):
        u = np.linspace(0.0, 1.0, span + 1)[:, None, None]
        end = ring[: span + 1]
        center = end[:, :-1].mean(1, keepdims=True)
        r = end - center
        # Attenuate high angular modes of the released fold.
        a = np.fft.rfft(r[:, :-1], axis=1)
        a[:, 5:] *= 0.14
        soft = np.fft.irfft(a, n=NV - 1, axis=1)
        soft = np.concatenate([soft, soft[:, :1]], axis=1)
        w = (1.0 - u) ** 2 * (1.0 + 2.0 * u)
        end += w * (soft - r)
        end[:, :, 1:] += w * 0.26 * soft[:, :, 1:]
        end[:, :, 0] += direction * tip * (1.0 - u[:, :, 0]) ** 2
        end[:, :, 1:] += w * (center[span, 0, 1:] - center[0, 0, 1:]) * 0.43
        end[0] = end[0].mean(0)
    return (out - p).reshape(-1, 3).astype("f4")


@lru_cache(maxsize=1)
def template():
    mesh = lattice()
    x, t, remap = mesh["x"], mesh["t"], mesh.pop("remap")
    u, v = grid(NU, NV)
    from .serosa import detail

    offset, lipid = detail()
    skin = shape(u, (v - 0.5) * 2 * np.pi).reshape(-1, 3) + offset
    ids, w = bind(u, v)
    for edge, center in ((slice(0, NV), 0), (slice(-NV, None), (NX - 1) * NS)):
        ids[edge] = center
    # Each strand spans exactly one attachment, one distinct liver anchor.
    rng = np.random.default_rng(1047)
    col, row = grid(BUNDLES, ROWS)
    col = (0.001 + 0.998 * col + rng.uniform(-0.002, 0.002, col.shape)).ravel()
    row = row.ravel()
    fu = 0.201 + 0.566 * col + 0.017 * np.sin(18 * col + row) + 0.019 * (row - 0.5)
    fa = -1.64 + 0.085 * np.sin(13 * col) + 0.205 * (row - 0.5) + 0.029 * np.cos(27 * col + row)
    top = shape(fu, fa)
    gi, gw = bind(fu, fa / (2 * np.pi) + 0.5)
    ids, gi = remap[ids], remap[gi]
    bx = -12.6 + 31.0 * col + 0.77 * np.sin(19 * col) + 1.23 * (row - 0.5) + rng.normal(0, 0.21, len(col))
    by = liver_edge(bx) + 1.57 + 1.43 * np.sin(10 * col) + 1.52 * (row - 0.5) + 0.36 * np.sin(32 * col)
    bottom = xyz(bx, by, field(bx, by) + 0.1)
    rest = np.linalg.norm(top - bottom, axis=1) * (0.94 + 0.043 * rng.random(len(col)))
    # Constraints and their incident contributions are reduced in a stable order.
    all_ids = np.r_[t, gi]
    degree = np.bincount(all_ids.ravel(), minlength=len(x))
    offsets = np.r_[0, np.cumsum(degree)].astype("i4")
    gather = np.argsort(all_ids.ravel(), kind="stable").astype("i4")
    axis = np.arange(-EXTENT, EXTENT + STEP, STEP)
    height = field(axis[:, None], axis[None, :])
    return dict(
        **mesh,
        lipid=lipid,
        offsets=offsets,
        gather=gather,
        height=height.astype("f4"),
        skin=skin.astype("f4"),
        relax=relaxed(skin),
        ids=ids,
        w=w,
        gi=gi,
        gw=gw,
        top=top.astype("f4"),
        bottom=bottom.astype("f4"),
        rest=rest.astype("f4"),
        degree=np.bincount(t.ravel(), minlength=len(x)).astype("i4"),
    )
