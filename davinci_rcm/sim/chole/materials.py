"""Material-coordinate accessory maps, independent of camera and light."""

from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from .textures import _noise


@lru_cache(maxsize=1)
def coat():
    n = 1024
    rng = np.random.default_rng(52286)
    y, x = np.mgrid[:n, :n].astype("f4")

    def noise(k):
        return _noise(rng, k, n)

    # Ridged serosal lobules and locally interwoven matrix. There is no
    # screen-space texture or background plate.
    u = x + 8.0 * noise(17) + 2.8 * noise(56) + 0.69 * noise(233)
    v = y + 6.0 * noise(13) + 2.5 * noise(67) + 0.67 * noise(219)
    pts = rng.uniform(0.0, n, (1297, 2))
    dist, group = cKDTree(pts, boxsize=n).query(np.stack([u, v], -1) % n, k=2)
    cells = np.tanh(0.21 * (dist[..., 1] - dist[..., 0]))
    fat = np.clip(0.31 + 0.39 * noise(9) + 0.17 * noise(23) + 0.115 * noise(72), 0.0, 1.0)
    fat *= 0.71 + 0.28 * cells + 0.14 * rng.normal(size=len(pts))[group[..., 0]]
    fat = gaussian_filter(fat, 0.76, mode="wrap")
    # Lace-like collagen with curved windows. Use the same field for wet
    # normals and for correlated density, never independent alpha noise.
    strand = gaussian_filter(rng.normal(size=x.shape), (8.1, 0.91), mode="wrap")
    strand = map_coordinates(strand / strand.std(), [v, u + 0.5 * v], order=1, mode="grid-wrap")
    trace = map_coordinates(cells, [v - 0.23 * u, u], order=1, mode="grid-wrap")
    lace = 0.5 + 0.136 * strand + 0.15 * noise(33) + 0.19 * (trace - 0.5)
    h = 0.37 * fat + 0.042 * strand + 0.04 * noise(116) + 0.027 * noise(305)
    out = np.stack(
        (fat, lace, 0.5 + np.roll(h, -1, 1) - np.roll(h, 1, 1), 0.5 + np.roll(h, -1, 0) - np.roll(h, 1, 0)),
        axis=-1,
    )
    return np.clip(255 * out, 0, 255).astype("u1")


@lru_cache(maxsize=1)
def capsule():
    """Non-repeating 120 mm chart along the rolled margin of the liver."""
    from PIL import Image, ImageDraw

    n = 1280
    rng = np.random.default_rng(74124)
    canvas = Image.new("L", (2 * n, 2 * n))
    pen = ImageDraw.Draw(canvas)

    def twig(x, y, heading, length, radius, level):
        count = max(5, round(length * 2.7))
        step = length / count
        bend = rng.normal(0, 0.025)
        fork = rng.uniform(0.13, 0.33)
        side = rng.choice([-1, 1])
        scale = n / 60
        for j in range(count):
            t = (j + 0.5) / count
            bend = 0.81 * bend + rng.normal(0, 0.029)
            heading += bend + rng.normal(0, 0.115)
            u, v = x + step * np.cos(heading), y + step * np.sin(heading)
            width = radius * (1 - 0.83 * t)
            if level and t >= fork:
                twig(x, y, heading + side * rng.uniform(0.43, 1.2), length * rng.uniform(0.25, 0.52),
                     width * rng.uniform(0.48, 0.74), level - 1)
                fork += rng.uniform(0.14, 0.34)
                side = -side
            ink = int(245 * min(1, width * 17) * (1.0 - 0.63 * t))
            pen.line(tuple((a + 60) * scale for a in (x, y, u, v)), ink, max(1, round(width * scale)))
            x, y = u, v

    for x, y, a, length, size in (
        (-49, -1, 0.52, 30, 0.29), (-36, 25, -0.56, 26, 0.26),
        (-17, -6, 0.67, 16, 0.17), (-11, 28, -0.82, 21, 0.19),
        (19, -8, 1.61, 21, 0.19), (42, 18, 3.6, 24, 0.27),
        (50, -5, 2.83, 19, 0.22), (22, 42, -1.49, 26, 0.22),
    ):
        twig(x, y, a, length, size, 3)
    for _ in range(165):
        twig(rng.uniform(-58, 58), rng.uniform(-12, 46), rng.uniform(-3.14, 3.14),
             rng.uniform(3, 12), rng.uniform(0.063, 0.148), 2)
    tree = np.asarray(canvas.resize((n, n), Image.Resampling.LANCZOS), "f4") / 255
    tree = gaussian_filter(tree, 0.56)
    # Faint interconnected septa beneath the capsule. Correlate colour and
    # slopes, then soften them separately to retain a continuous wet surface.
    y, x = np.mgrid[:n, :n].astype("f4")
    x += 4.7 * _noise(rng, 43, n) + 0.94 * _noise(rng, 211, n)
    y += 3.2 * _noise(rng, 31, n) + 0.86 * _noise(rng, 195, n)
    points = rng.uniform(0.0, n, (10643, 2))
    dist, ix = cKDTree(points).query(np.stack((x, y), -1), k=2)
    edge = np.exp(-0.22 * (dist[..., 1] - dist[..., 0]) ** 2)
    tone = rng.normal(0.0, 0.087, len(points))[ix[..., 0]] - 0.21 * edge
    tone = 0.56 + gaussian_filter(tone, 0.98) + 0.12 * _noise(rng, 81, n)
    height = 0.73 * gaussian_filter(tree, 0.95) + 0.44 * tone + 0.11 * _noise(rng, 52, n)
    dy, dx = np.gradient(height)
    out = np.stack((tree, tone, 0.5 + dx, 0.5 + dy), axis=-1)
    return np.clip(255 * out, 0, 255).astype("u1")


def finish(mesh, shell=False):
    """Estimate bevels and recesses on each rigid piece without moving teeth."""
    from .mesh import unit

    v, f = mesh
    a = v.copy()
    # Different actuated slots often coincide in their local coordinates.
    keys = np.round(a[:, (8, 10, 0, 1, 2)], 4)
    _, idx = np.unique(keys, axis=0, return_inverse=True)
    g = idx.ravel()
    count = int(g.max()) + 1
    smooth = np.zeros((count, 3), "f4")
    weight = np.zeros(count, "f4")
    curve = np.zeros(count, "f4")
    p = a[f, :3]
    axis = unit(np.roll(p, -1, axis=1) - p)
    face = unit(np.cross(axis[:, 0], axis[:, 1]))
    next_axis = -np.roll(axis, 1, axis=1)
    angle = np.arccos(np.clip(np.sum(axis * next_axis, axis=2), -1.0, 1.0))
    np.add.at(smooth, g[f], angle[..., None] * face[:, None])
    np.add.at(weight, g[f], angle)
    smooth = unit(smooth)
    slope = np.sum((axis + next_axis) * smooth[g[f]], axis=2)
    np.add.at(curve, g[f], -0.5 * angle * slope)
    curve /= np.maximum(1.0e-5, weight)
    q = smooth[g]
    dot = np.sum(q * a[:, 3:6], axis=1)
    # Leave sharp planes and openings split. Blend shallow tessellation seams.
    blend = np.clip((dot - (0.52 if shell else 0.84)) * 8.0, 0.0, 1.0)
    a[:, 3:6] = unit(a[:, 3:6] + blend[:, None] * (q - a[:, 3:6]))
    # Signed curvature drives occlusion and polishing in the material pass.
    a[:, 9] *= 1.0 - 0.68 * np.clip(-2.1 * curve[g], 0, 1)
    a[:, 11] = np.clip(2.05 * curve[g], 0, 1)
    return a, f


@lru_cache(maxsize=2)
def tools(codes):
    from .hardware import hardware

    solid, cover = hardware(codes)
    return finish(solid), None if cover is None else finish(cover, True)
