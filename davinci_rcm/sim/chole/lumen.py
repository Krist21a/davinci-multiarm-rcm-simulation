"""Finite fluid reserve in a closed, deformable cavity. Units are mm and s.

The pressure ratio is dimensionless. A surface vent changes the enclosed
volume target. Its hydraulic closure is retained for volume integration.
"""

import numpy as np

from . import DT

BILE = 0.0595
RESERVE = 190  # M12 preload in packets, independent of the wall discretization


def volume(points, faces):
    """Signed volume from an oriented closed surface, in double precision."""
    a, b, c = points[faces].astype(float, copy=False).transpose(1, 0, 2)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def fan(faces, n):
    """CSR of oriented neighbours for deterministic GPU volume gradients."""
    corners = np.vstack([np.roll(faces, k, axis=1) for k in range(3)])
    order = np.argsort(corners[:, 0], kind="stable")
    offset = np.r_[0, np.cumsum(np.bincount(corners[:, 0], minlength=n))]
    return offset.astype("i4"), np.ascontiguousarray(corners[order, 1:], dtype="i4")


class Lumen:
    def __init__(self, data):
        self.data = data
        self.initial = volume(data["x"], data["inner"])
        self.capacity = RESERVE
        self.actual = self.initial
        self.left = self.capacity
        self.pressure = 1.0
        self.rate = 0.0
        self.fraction = 0.0
        self.credit = {}
        self.patches = {}
        self.inverse = None
        self.relaxed = 0.0

    @property
    def target(self):
        return self.initial - self.relaxed

    def advance(self, areas, cavity_deficit, jaw_load, overlap):
        """One accepted tick. Allocate whole packets across the union of cuts."""
        # Volumetric compression and contact raise the head. A completely
        # spent reserve cannot be primed again by closing a jaw.
        squeeze = max(0.0, max(jaw_load) - 0.82)
        compression = max(0.0, cavity_deficit) / (BILE * self.capacity)
        load = 1.0 + min(0.85, 0.16 * overlap + 0.45 * compression + 1.6 * squeeze)
        self.pressure = load * self.left / self.capacity
        self.rate = 0.0
        area = sum(areas.values())
        if area <= 0.0 or not self.left:
            return {}
        # Flow is limited both by the openings and by a shared feed resistance.
        self.fraction += 13.0 * area / (area + 2.7) * self.pressure**0.5
        n = min(self.left, int(self.fraction))
        if n == 0:
            return {}
        self.fraction -= n
        self.left -= n
        self.pressure = load * self.left / self.capacity
        self.rate = n * BILE / DT
        # Error diffusion prevents a small opening losing all fractional
        # packets to a larger neighbour. Retired outlets cannot emit again.
        self.credit = {j: self.credit.get(j, 0.0) + n * a / area for j, a in areas.items() if a > 0}
        packets = {}
        for _ in range(n):
            j = max(self.credit, key=self.credit.get)
            self.credit[j] -= 1.0
            packets[j] = packets.get(j, 0) + 1
        for j, count in packets.items():
            self._contract(j, count * BILE)
        return packets

    def _patch(self, index, radius):
        # Move both boundaries by the same *swept volume*. Their normals and
        # areas differ, so equal displacements would also remove wall material.
        d = self.data
        centre = d["w"][index] @ d["x"][d["ids"][index]]
        r2 = np.sum((d["x"] - centre)**2, axis=1)
        regions = []
        for surface in ("inner", "outer"):
            f = d[surface]
            dist = r2[f]
            weight = np.exp((dist.min() - dist) * (0.5 / radius**2))
            weight[weight < 0.004] = 0.0
            active = weight.any(axis=1)
            faces = f[active]
            nodes, first = np.unique(faces, return_index=True)
            regions.append((faces, weight[active].sum(1), nodes, weight[active].ravel()[first]))
        involved = np.zeros(len(self.rest), bool)
        for _, _, nodes, _ in regions:
            involved[nodes] = True
        cells = np.flatnonzero(involved[d["t"]].any(1))
        return regions, cells

    def _contract(self, index, amount):
        """Bend the local wall while preserving its net material volume.

        For a common displacement direction scaled per vertex the signed
        volume of a closed surface is affine in the displacement. Its exact
        directional derivative is an area-weighted sum over incident faces.
        The two surface node sets are disjoint. Recompute only affected tets.
        """
        d = self.data
        if self.inverse is None:
            self.inverse = d["B"].astype(float)
            self.rest = d["x"].astype(float)
        for radius in (1.95, 2.8, 4.5, 7.0, 12.0):
            key = (index, radius)
            if key not in self.patches:
                self.patches[key] = self._patch(index, radius)
            regions, cells = self.patches[key]
            proposed = self.rest.copy()
            for faces, weight, nodes, influence in regions:
                a, b, c = self.rest[faces].transpose(1, 0, 2)
                g = weight @ np.cross(b - a, c - a) / 6.0
                if g @ g < 1.0:
                    break
                proposed[nodes] -= influence[:, None] * (amount / (g @ g)) * g
            else:
                tet = d["t"][cells]
                dm = (proposed[tet[:, 1:]] - proposed[tet[:, :1]]).transpose(0, 2, 1)
                if np.all(np.linalg.det(dm) > 3.6 * d["vol"][cells]):
                    self.inverse[cells] = np.linalg.inv(dm)
                    self.rest = proposed
                    self.relaxed += amount
                    return
        raise RuntimeError("No admissible shell patch for pressure release")
