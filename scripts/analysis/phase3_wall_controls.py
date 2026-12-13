"""Static optical controls on frozen meshes. Only the scorer may use the constraint table."""
from collections import Counter

import numpy as np

import phase3_review_rays as rays
import phase3_wall_reader as reader
from seam_damage_v2 import KEYS, DamageBaseline


def controls():
    """Enumerate all supported states, including damage beyond a complete three-row prefix."""
    intact = np.column_stack((KEYS, np.ones(len(KEYS), dtype=int)))
    baseline = DamageBaseline(intact)
    selected = [(k, k+d) for k in (11, 35, 59) for d in (1, 25)]+[(83, 84)]
    ids = [np.flatnonzero((KEYS == pair).all(1)).item() for pair in selected]
    for mask in range(128):
        table = intact.copy()
        table[ids, 2] = [1-((mask >> j) & 1) for j in range(7)]
        try:
            score = baseline.score(table)
        except ValueError as exc:
            if str(exc) not in ('unsupported transverse bond', 'unsupported diagonal',
                                'surface and structural prefixes disagree'):
                raise
            continue
        faces = score['faces']
        states = [('OPEN', 'PARTIAL', 'INTACT')[sum(pair)] for pair in faces[:5]]
        yield mask, faces, states


def surface(faces):
    """Top faces in the central nine columns, with the original material winding."""
    for j in range(13):
        for i in range(7, 16):
            a = 24*j+i
            pair = ((a, a+1, a+25), (a, a+25, a+24))
            for half, ids in enumerate(pair):
                if i != 11 or faces[j][half]:
                    yield i, j, half, ids


def boundaries(triangles):
    count = Counter()
    direction = {}
    for _, _, _, tri in triangles:
        for a, b in zip(tri, tri[1:]+tri[:1]):
            key = min(a, b), max(a, b)
            direction[key] = (a, b)
            count[key] += 1
    # The lateral boundaries of the *crop* are not edges of the original sheet.
    return [direction[k] for k, n in count.items() if n == 1 and
            not (k[0] % 24 == k[1] % 24 and k[0] % 24 in (7, 16))]


def raster(rgb, depth, xyz, ink, origin):
    """Pinhole projection with reciprocal-depth interpolation at sensor pixel centers."""
    points = rays.SIZE*.5-.5-rays.FOCAL*xyz[:, :2]/xyz[:, 2, None]-origin
    a, b, c = points
    e, f = b-a, c-a
    det = e[0]*f[1]-e[1]*f[0]
    if abs(det) < 1e-12:
        return
    x0, y0 = np.maximum(np.ceil(points.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.floor(points.max(0)).astype(int)+1, depth.shape[::-1])
    if x0 >= x1 or y0 >= y1:
        return
    y, x = np.ogrid[y0:y1, x0:x1]
    p = ((x-a[0])*f[1]-(y-a[1])*f[0])/det
    q = ((y-a[1])*e[0]-(x-a[0])*e[1])/det
    inside = (p >= 0) & (q >= 0) & (p+q <= 1)
    inv = (1-p-q)/xyz[0, 2]+p/xyz[1, 2]+q/xyz[2, 2]
    block = depth[y0:y1, x0:x1]
    visible = inside & (inv > 1/block)
    block[visible] = 1/inv[visible]
    rgb[y0:y1, x0:x1][visible] = ink


def printed(xyz, ids, j, side):
    """Split corner caps using the same 15% barycentric fraction as the Lua print."""
    r, k = 32+48*(j % 4), 35+46*(j//4)
    bank = (r, 235, k) if side == 0 else (r, k, 235)
    if not any(i % 24 in (11, 12) for i in ids):
        yield xyz, bank
        return
    vertices = []
    for n, idx in enumerate(ids):
        a = .85*xyz[n]+.15*xyz[(n+1) % 3]
        b = .85*xyz[n]+.15*xyz[(n-1) % 3]
        col = idx % 24
        ink = (14, 24+14*(idx//24), 147+58*(col-11)) if col in (11, 12) else bank
        yield np.array([xyz[n], a, b]), ink
        vertices.extend((b, a))
    for n in range(1, 5):
        yield np.array([vertices[0], vertices[n], vertices[n+1]]), bank


class Projector:
    """Cache only fixed bank surfaces. Recompute central faces and all walls for each mask."""
    def __init__(self, vertices, matrix, far):
        self.xyz = (vertices-matrix[:, 3])@matrix[:, :3]
        rays.check(self.xyz.shape == (672, 3) and (self.xyz[:, 2] > 0).all()
                   and self.xyz[:, 2].max()+.002 < far*.9, 'invalid projection depth')
        uv = rays.SIZE*.5-.5-rays.FOCAL*self.xyz[:, :2]/self.xyz[:, 2, None]
        bank = uv.reshape(2, 14, 24, 2)[:, :, 7:17].reshape(-1, 2)
        self.origin = np.maximum(0, np.floor(bank.min(0)).astype(int)-2)
        limit = np.minimum(rays.SIZE, np.ceil(bank.max(0)).astype(int)+3)
        self.region = np.s_[self.origin[1]:limit[1], self.origin[0]:limit[0]]
        shape = tuple((limit-self.origin)[::-1])
        self.rgb = np.zeros(shape+(3,), np.uint8)
        self.depth = np.full(shape, far*.9)
        for i, j, _, ids in surface([(False, False)]*13):
            for tri, ink in printed(self.xyz[list(ids)], ids, j, int(i > 11)):
                raster(self.rgb, self.depth, tri, ink, self.origin)
            raster(self.rgb, self.depth, self.xyz[np.array(ids)+336], reader.SKIN, self.origin)

    def render(self, faces):
        rgb, z = self.rgb.copy(), self.depth.copy()
        triangles = list(surface(faces))
        for i, j, half, ids in triangles:
            if i != 11:
                continue
            ink = (248, 24+14*j, 147+58*half)
            raster(rgb, z, self.xyz[list(ids)], ink, self.origin)
            raster(rgb, z, self.xyz[np.array(ids)+336], reader.SKIN, self.origin)
        for a, b in boundaries(triangles):
            for tri in ([a, a+336, b], [b, a+336, b+336]):
                raster(rgb, z, self.xyz[tri], reader.RIM, self.origin)
        return rgb, z
