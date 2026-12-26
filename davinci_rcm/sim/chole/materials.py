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


@lru_cache(maxsize=2)
def tools(codes):
    from .hardware import hardware

    solid, cover = hardware(codes)
    if cover is None:
        return solid, cover
    # Weld only normal estimation across duplicated faces on the translucent
    # shell. Keep the indexed vertices and instrument poses unchanged.
    v, f = cover
    a = v.copy()
    _, idx = np.unique(np.round(a[:, :3], 4), axis=0, return_inverse=True)
    g = idx.ravel()
    n = np.zeros((int(g.max()) + 1, 3), "f4")
    np.add.at(n, g, a[:, 3:6])
    n /= np.maximum(1.0e-6, np.linalg.norm(n, axis=1, keepdims=True))
    q = n[g]
    dot = np.sum(q * a[:, 3:6], 1)
    a[dot > 0.68, 3:6] = q[dot > 0.68]
    return solid, (a, f)
