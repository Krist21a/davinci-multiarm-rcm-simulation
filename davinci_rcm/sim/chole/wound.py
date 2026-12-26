"""Cut the embedded wall in material coordinates, keeping the XPBD cage intact."""

from functools import lru_cache
import numpy as np

from .mesh import unit
from .tissue import NU, NV, NA, NX, CAP


@lru_cache(maxsize=1)
def triangles():
    # Same diagonal and row order as Mesh.add and the CUDA sweep.
    a = np.arange(NU * NV).reshape(NU, NV)[:-1, :-1]
    b, c, d = a + NV, a + NV + 1, a + 1
    return np.stack([a, b, c, a, c, d], -1).reshape(-1, 3)


class Wound:
    """Union of irregular openings. Linear edge crossings share vertex IDs.

    Level < 0 denotes missing exterior. Only triangles touched by an opening
    are replaced. The new rim follows the moving wall at every committed step.
    """

    def __init__(self):
        self.level = np.ones(NU * NV, "f4")
        self.owner = np.full(NU * NV, -1, "i4")
        self.areas = {}
        self.revision = 0
        self.area = 0.0
        self.rim_faces = 0
        self.depth = 0.0

    def cut(self, skin, index, travel, crush=False):
        i, j = divmod(int(index), NV)
        i = int(np.clip(i, 2, NU - 3))
        # Estimate a tangent chart in mm. Clamp singular values so a fold or
        # compressed end cap cannot open a strip around the entire circumference.
        p = skin.reshape(NU, NV, 3)
        du = (p[i + 1, j] - p[i - 1, j]) * 0.5
        dv = (p[i, (j + 1) % (NV - 1)] - p[i, (j - 1) % (NV - 1)]) * 0.5
        basis, sizes, frame = np.linalg.svd(np.stack((du, dv), 1), full_matrices=False)
        chart = np.clip(sizes, 0.154, 0.72)[:, None] * frame
        axis = basis.T @ travel
        if crush or np.linalg.norm(axis) < 0.045:
            axis = chart[:, 0]
        a, b = unit(axis)
        u, v = np.mgrid[-14:15, -14:15].reshape(2, -1)
        x, y = chart @ np.stack((u, v))
        length, width = (0.81, 0.49) if crush else (1.49, 0.61)
        t = (x * a + y * b) / length
        s = (y * a - x * b) / width + 0.14 * np.sin(6.3 * t) - 0.066 * np.sin(12.7 * t)
        signed = t * t + np.abs(s) ** 1.43 + 0.09 * np.sin(u + 1.4 * v) - 1.0
        valid = (i + u > 1) & (i + u < NU - 2)
        idx = (i + u[valid]) * NV + (j + v[valid]) % (NV - 1)
        # Keep zero crossings away from exact material vertices.
        values = np.where(signed < 0, np.minimum(-0.035, signed), np.maximum(0.035, signed))
        new = np.minimum(self.level[idx], values[valid]).astype("f4")
        if np.array_equal(self.level[idx], new):
            return
        changed = idx[new < self.level[idx]]
        self.owner[changed] = i * NV + j % (NV - 1)
        self.owner[NV - 1 :: NV] = self.owner[::NV]
        self.level[idx] = new
        self.level[NV - 1 :: NV] = self.level[::NV]
        self._clip()
        self.revision += 1

    def _clip(self):
        faces = triangles()
        self.removed = (self.level[faces] < 0).any(1)
        # Represent each point by its two material endpoints and fraction.
        # The same crossing is used on both sides of a shared edge.
        nodes, refs = {}, []
        outer, boundary, floor, vents = [], [], [], []

        def node(a, b):
            if (a, b) not in nodes:
                t = 0.0 if a == b else self.level[a] / (self.level[a] - self.level[b])
                nodes[a, b] = len(refs)
                refs.append((a, b, t))
            return nodes[a, b]

        def fan(poly, target):
            for k in range(2, len(poly)):
                target.append((poly[0], poly[k - 1], poly[k]))

        for face in faces[self.removed]:
            outside, inside = [], []
            for a, b in zip(face, (face[1], face[2], face[0])):
                neg = self.level[a] < 0
                (inside if neg else outside).append(node(a, a))
                if neg != (self.level[b] < 0):
                    edge = node(a, b) if neg else node(b, a)
                    outside.append(edge)
                    inside.append(edge)
                    if neg:
                        exit_edge = edge
                    else:
                        entry_edge = edge
            if outside:
                boundary.append((entry_edge, exit_edge))
            fan(outside, outer)
            fan(inside, floor)
            # Assign each clipped polygon once, including overlaps. Its most
            # interior material vertex determines the outlet on this face.
            vents.extend([self.owner[face[self.level[face].argmin()]]] * (len(inside) - 2))

        self.a, self.b, t = zip(*refs)
        self.a, self.b = np.array(self.a), np.array(self.b)
        self.t = np.array(t, "f4")[:, None]
        self.edges = np.flatnonzero(self.a != self.b)
        self.inner = (self.a == self.b) & (self.level[self.a] < 0)
        # Five linked bands form the rolled edge, cut wall and recessed lining.
        lower = np.arange(len(refs))
        ring = np.asarray(boundary)
        sides = []
        for k in range(5):
            last = lower[ring]
            lower[self.edges] = len(refs) + k * len(self.edges) + np.arange(len(self.edges))
            x, y = lower[ring].T
            u, v = last.T
            sides.extend(np.stack((v, u, x, v, x, y), -1).reshape(-1, 3))
        self.rim_faces = len(sides)
        self.floor = np.asarray(floor)
        self.sites, self.region = np.unique(vents, return_inverse=True)
        self.faces = np.vstack([outer, sides, lower[self.floor]]).astype("u4")
        # The dark fluid behind the rim occludes the camera but cannot be cut.
        self.solid = len(outer) + len(sides)
        self.source = np.r_[np.arange(len(refs)), np.tile(self.edges, 5)]
        anchor = self.a[self.source[self.faces[: self.solid, 0]]]
        self.contact = np.column_stack((self.faces[: self.solid], anchor)).astype("i4")
        self.band = np.repeat(np.arange(1, 6), len(self.edges))
        self.band = np.r_[5 * self.inner.astype(int), self.band]
        self.uv = self.mix(np.stack(np.divmod(np.arange(NU * NV), NV), 1) / [NU - 1, NV - 1])
        # Use the periodic material gradient to orient the rolled lip. A
        # boundary crossing at the UV seam must match on the duplicate column.
        grid = self.level.reshape(NU, NV)[:, :-1]
        dy = 0.5 * (np.roll(grid, -1, 1) - np.roll(grid, 1, 1))
        g = np.stack([np.gradient(grid, axis=0), dy], -1)
        self.grad = self.mix(np.concatenate([g, g[:, :1]], 1).reshape(-1, 2))
        u, v = self.uv.T
        angle = 2 * np.pi * v
        self.fray = 0.93 + 0.18 * np.sin(491 * u + 18 * angle) + 0.092 * np.cos(141 * angle - 275 * u)

    def mix(self, values):
        return values[self.a] + self.t * (values[self.b] - values[self.a])

    def update(self, skin, normals, coating, cage=None, data=None):
        base = self.mix(skin)
        p, q, r = base[self.floor].transpose(1, 0, 2)
        areas = 0.5 * np.linalg.norm(np.cross(q - p, r - p), axis=1)
        self.areas = dict(zip(self.sites.tolist(), np.bincount(self.region, areas).tolist()))
        self.area = sum(self.areas.values())
        n = unit(self.mix(normals))
        # Dual tangent basis gives the direction of decreasing material level.
        a = self.a
        u, v = np.divmod(a, NV)
        du = skin[np.minimum(u + 1, NU - 1) * NV + v] - skin[np.maximum(u - 1, 0) * NV + v]
        dv = skin[u * NV + (v + 1) % (NV - 1)] - skin[u * NV + (v - 1) % (NV - 1)]
        inward = -unit(np.cross(dv, n) * self.grad[:, :1] + np.cross(n, du) * self.grad[:, 1:])
        thickness = np.clip(self.mix(coating)[:, 2], 0.54, 1.37)
        src, band = self.source, self.band
        height = np.array([0, 0.107, 0.166, 0.014, -0.47, -1.32])[band] * thickness[src]
        if cage is not None:
            # The paired inner/outer rings are contiguous even after removing
            # unused centre nodes. Interpolate only the cut material patch.
            # Solid terminal cuffs retain their short recessed lining.
            ids, weight = data["ids"], data["w"]

            def span(index):
                ring = ids[index]
                return np.einsum("ij,ijk->ik", weight[index], cage[ring] - cage[ring - NA])

            chord = (1.0 - self.t) * span(self.a) + self.t * span(self.b)
            slab = (self.uv[:, 0] - 0.023) / 0.970 * (NX - 1)
            central = (slab >= CAP) & (slab <= NX - 1 - CAP)
            distance = np.where(central, np.linalg.norm(chord, axis=1), 1.32 * thickness)
            # The lip flares locally. The bottom of the five-band cut
            # follows the inner layer, closed optically by a fluid meniscus.
            height = np.where(band == 4, -0.42 * distance[src], height)
            height = np.where(band == 5, -distance[src] / self.fray[src], height)
            self.depth = float(np.mean(distance[self.edges]))
        roll = np.array([0, 0.046, 0.128, 0.154, 0.091, 0.0])[band] * np.sqrt(thickness[src])
        offset = height[:, None] * n[src] + roll[:, None] * inward[src]
        self.xyz = (base[src] + self.fray[src, None] * offset).astype("f4")
        tilt = np.array([0, -0.52, 0.11, 1.26, 1.44, 0.0])[band, None]
        self.normals = unit(n[src] * np.cos(tilt) + inward[src] * np.sin(tilt)).astype("f4")
