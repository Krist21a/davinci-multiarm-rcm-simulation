"""A finite, compliant fluid reserve and local changes to XPBD rest shape.

Lengths are mm. Pressure is a dimensionless proxy. The solid interior of
the cage is retained. Only the small volume supported by the preload can
escape, so the organ cannot empty through a persistent model puncture.
"""

import numpy as np

from . import DT
from .tissue import NA, NS

BILE = 0.0595


class Lumen:
    def __init__(self, data):
        self.data = data
        core = (data["t"] % NS == 0).any(1)
        self.capacity = round(0.0027 * float(data["vol"][core].sum()) / BILE)
        self.left = self.capacity
        self.pressure = 1.0
        self.rate = 0.0
        self.fraction = 0.0
        self.credit = {}
        self.patches = {}
        self.inverse = None
        self.relaxed = 0.0

    def advance(self, areas, volume_error, jaw_load, overlap):
        """One accepted tick. Allocate whole packets across the union of cuts."""
        # Volumetric compression and contact raise the head. A completely
        # spent reserve cannot be primed again by closing a jaw.
        squeeze = max(0.0, max(jaw_load) - 0.82)
        load = 1.0 + min(0.85, 0.16 * overlap + 7.0 * max(0.0, -volume_error) + 1.6 * squeeze)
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

    def _patch(self, index):
        d = self.data
        x, t = d["x"], d["t"]
        centre = d["w"][index] @ x[d["ids"][index]]
        r2 = ((x - centre) ** 2).sum(1)
        # A load on the outside ring decays into the inner ring. Select the
        # narrowest patch able to accommodate even the full pressure release.
        outer = np.arange(len(x)) % NS > NA
        for radius in (1.95, 2.8, 4.5, 7.0):
            weight = np.exp(-0.5 * r2 / radius**2) * outer
            weight[weight < 0.004] = 0
            delta = weight[t[:, 1:]] - weight[t[:, :1]]
            ids = np.flatnonzero(delta.any(1))
            diff = delta[ids].astype(float)
            g = np.einsum("ij,ijk->ik", diff, self.inverse[ids])
            normal = self.vol[ids] @ g
            magnitude = np.linalg.norm(normal)
            if magnitude < 1.0:
                continue
            step = self.capacity * BILE / magnitude
            if step <= 0.83 and (1 - (g @ normal) * step / magnitude).min() > 0.66:
                return ids, diff
        return None

    def _contract(self, index, amount):
        """Remove exactly the released volume from the local rest matrices.

        A common displacement direction scaled per node gives a rank-one
        change to each incident tetrahedron. The determinant lemma gives
        the volume gradient and Sherman-Morrison updates the inverse. Keep
        the original reference volumes for the independent inversion guard.
        """
        if self.inverse is None:
            self.inverse = self.data["B"].astype(float)
            self.vol = self.data["vol"].copy()
        if index not in self.patches:
            self.patches[index] = self._patch(index)
        patch = self.patches[index]
        if patch is not None:
            ids, diff = patch
            inv = self.inverse[ids]
            g = np.einsum("ij,ijk->ik", diff, inv)
            normal = self.vol[ids] @ g
            move = -amount * normal / max(normal @ normal, 1e-12)
            ratio = 1.0 + g @ move
            if normal @ normal > 1e-6 and np.all(self.vol[ids] * ratio > 0.60 * self.data["vol"][ids]):
                self.inverse[ids] -= (inv @ move)[:, :, None] * (g / ratio[:, None])[:, None, :]
                self.vol[ids] *= ratio
                self.relaxed = float(self.data["vol"].sum() - self.vol.sum())
                return
        # Near an exceptionally narrow pole distribute the small change over
        # the whole reference shape instead of collapsing a single element.
        ratio = 1.0 - amount / self.vol.sum()
        self.inverse *= ratio ** (-1.0 / 3.0)
        self.vol *= ratio
        self.relaxed = float(self.data["vol"].sum() - self.vol.sum())
