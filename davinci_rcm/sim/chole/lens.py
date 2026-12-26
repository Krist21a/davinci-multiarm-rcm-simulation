"""Scope response over simulation ticks. No dependency on render or observation rate."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter


class ScopeResponse:
    """A sparse incident-light meter and a delayed vapour/condensate model.

    The surface sample estimates a change in illumination, independent of
    output resolution. The per-frame GPU meter still measures the actual
    tissue colour. All amounts here are dimensionless simulation variables.
    """

    def __init__(self):
        self.gain = 1.0
        self.haze = 0.0
        self.film = 0.0
        self.drain = 0.0
        self.reference = None
        self.focus_mm = 140.0
        y, x = np.mgrid[-4:5, -7:8]
        self.weights = np.exp(-((x / 3.9) ** 2 + (y / 2.6) ** 2)).ravel()
        self.floor = np.zeros((33, 33, 3), "f4")
        self.floor[..., :2] = np.mgrid[-40:41:2.5, -40:41:2.5].transpose(1, 2, 0)

    def advance(self, body, camera, fov, active):
        # Sparse first tissue returns exclude the back of the sac, instrument
        # shafts and vapour. This meter also runs on ticks with no RGB readback.
        self.floor[..., 2] = body.data["height"][80:241:5, 80:241:5] + body.floor_map[::5, ::5, 0]
        skin = body.skin[::37]
        if body.wound.revision:
            rim = body.wound
            skin = np.vstack((skin[rim.level[::37] >= 0], rim.xyz[::7]))
        samples = np.vstack((skin, self.floor.reshape(-1, 3)))
        local = (samples - camera.tip) @ camera.basis
        self.meter(local, fov, active)

    def meter(self, local, fov, active):
        z = local[:, 2]
        cone = np.maximum(1.0, z * np.tan(np.deg2rad(fov * 0.5)))
        uv = local[:, :2] * (0.5 / cone)[:, None] * (1.0, 16.0 / 9.0) + 0.5
        inside = (z > 5.0) & (z < 380.0) & ((uv >= 0.0) & (uv < 1.0)).all(axis=1)
        i, j = (uv[inside] * (15, 9)).astype(int).T
        depth = np.full(self.weights.size, np.inf)
        np.minimum.at(depth, j * 15 + i, z[inside])
        w = self.weights * np.isfinite(depth)
        total = w.sum()
        illumination = float((4.0 + w @ (19600.0 / np.maximum(depth, 60.0) ** 2)) / (4.0 + total))
        if total > 1.0:
            # Drive the focus in inverse metres. A small dead band suppresses
            # hunting over ripples. Hold the last position outside the field.
            power = 1000.0 / self.focus_mm
            target = np.clip((w @ (1000.0 / depth)) / total, 3.5, 18.0)
            delta = target - power
            if self.reference is None:
                power = target
            elif abs(delta) > 0.026:
                power += np.clip(delta * (0.23 if delta > 0 else 0.14), -0.11, 0.14)
            self.focus_mm = float(1000.0 / power)
        if self.reference is None:
            self.reference = illumination
        self.step(illumination / self.reference, active)

    def step(self, light, active):
        # Cooling does not immediately clear moisture on the front element.
        # Only a powered material contact can emit vapour.
        self.haze += (0.115 if active else 0.064) * (float(active) - self.haze)
        if self.haze < 1.0e-5:
            self.haze = 0.0
        self.film += 0.034 * self.haze * (1.0 - self.film) - 0.0115 * self.film
        if self.film < 1.0e-5:
            self.film = 0.0
            self.drain = 0.0
        self.drain = min(0.072, self.drain + 0.00069 * self.film**2)
        target = min(1.19, max(0.78, (max(0.05, light) + 0.12 * self.haze) ** -0.64))
        self.gain += (0.226 if target < self.gain else 0.081) * (target - self.gain)


@lru_cache(maxsize=1)
def glass_map():
    """Meniscus slopes, water height and diffuse veil on the objective."""
    rng = np.random.default_rng(340612)
    h, w = 432, 768
    y, x = np.mgrid[:h, :w].astype("f4")

    def noise(sigma):
        a = gaussian_filter(rng.normal(size=(h, w)).astype("f4"), sigma)
        return a / a.std()

    # Pinned beads collect predominantly near the edge. Keeping this field
    # on the lens also avoids texture swimming when the ECM turns.
    warp = noise(5.1)
    field = np.zeros_like(x)
    X = x + 0.75 * warp
    Y = y + 0.9 * noise(4.3)
    for i in range(114):
        cx, cy = rng.uniform((0.0, 0.0), (w, h))
        radial = ((cx / w - 0.5) * 2.0) ** 2 + ((cy / h - 0.5) * 2.0) ** 2
        if radial < 0.34:
            continue
        r = np.clip(rng.lognormal(1.39, 0.66), 1.1, 21.0)
        rx, ry = r * rng.uniform(0.84, 1.28), r * rng.uniform(1.0, 1.65)
        region = np.s_[
            max(0, int(cy - 2 * ry)) : int(cy + 2 * ry + 1), max(0, int(cx - 2 * rx)) : int(cx + 2 * rx + 1)
        ]
        v = (Y[region] - cy) / ry
        u = (X[region] - cx) / rx - 0.13 * v
        d = u * u + v * v
        cap = np.maximum(0.0, 1.0 - d) ** 1.33 * rng.uniform(0.41, 1.1)
        field[region] = np.maximum(field[region], cap)
    field = gaussian_filter(field, 1.04)
    sy, sx = np.gradient(field)
    edges = ((x / w - 0.5) * 2.0) ** 2 + ((y / h - 0.5) * 1.47) ** 2
    veil = (0.29 + 0.11 * warp + 0.15 * noise(33) + 0.043 * noise(1.5)) * np.clip(edges, 0.12, 1.0)
    return np.stack((sx * 5.1, sy * 5.1, field, np.clip(veil, 0.0, 1.0)), 2).astype("f2")
