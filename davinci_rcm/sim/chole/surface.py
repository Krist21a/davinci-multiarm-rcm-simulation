"""Fine serosa, capillary retention and two-species flow. Units are millimetres."""

from functools import lru_cache
import numpy as np
from . import kernels as k
from .kernels import wp, V, H, F
from .tissue import NU, NV
from .contact import LOCAL
from . import mechanics as m
from .solver import Body as Core, init, DROPS

Film = wp.array2d(dtype=wp.vec2)


@wp.kernel
def buckle(surface: V, n: V, rest: V, pressure: F, free: F, result: V):
    # Pull-induced creases use the evolving longitudinal/circumferential
    # metric. Amplitude falls off at the caps, metal and the attachment line.
    i = wp.tid()
    row = i / NV
    col = i % NV
    if row <= 1 or row >= NU - 2:
        result[i] = surface[i]
        return
    a = row * NV + (col + NV - 3) % (NV - 1)
    b = row * NV + (col + 2) % (NV - 1)
    c = i - 2 * NV
    d = i + 2 * NV
    axial = wp.length(surface[c] - surface[d]) / wp.max(0.02, wp.length(rest[c] - rest[d]))
    hoop = wp.length(surface[a] - surface[b]) / wp.max(0.02, wp.length(rest[a] - rest[b]))
    u = float(row) / float(NU - 1)
    v = float(col % (NV - 1)) * 6.2831853 / float(NV - 1)
    tip = wp.min(u, 1.0 - u)
    hold = 1.0 - free[wp.where(u < 0.5, 0, 1)]
    pull = wp.clamp(0.31 + 1.51 * (axial - 1.0) + 1.25 * (1.0 - hoop), 0.0, 1.0)
    theta = v + 0.086 * wp.sin(3.0 * v + 15.0 * u) + 0.06 * wp.sin(5.0 * v - 19.0 * u)
    crease = wp.sin(8.0 * theta + 9.0 * u + 0.5 * wp.cos(14.0 * theta - 13.0 * u))
    secondary = wp.sin(15.0 * theta + 32.0 * u + 1.22 * wp.sin(3.0 * theta - 26.0 * u))
    cuff = wp.exp(-54.0 * (tip - 0.084) * (tip - 0.084)) * wp.clamp(12.0 * tip - 0.19, 0.0, 1.0)
    fold = hold * cuff * (0.18 + 0.29 * pull) * (0.63 * crease + 0.26 * secondary - 0.34 * crease * crease)
    fine = 0.045 * wp.sin(37.0 * u + 2.2 * wp.sin(4.0 * v + 41.0 * u)) * wp.sin(7.0 * v + 19.0 * u)
    # Leave the attachment line and the already resolved tooth contact intact.
    w = wp.clamp(11.0 * tip - 0.28, 0.0, 1.0) * wp.clamp((0.93 - wp.sin(v)) * 8.0, 0.0, 1.0)
    w *= 1.0 - wp.clamp(pressure[i] * 2.6, 0.0, 1.0)
    result[i] = surface[i] + n[i] * (w * (fold + fine))


@wp.kernel
def contract(p: V, n: V, converted: F, blanch: F):
    i = wp.tid()
    # A bounded surface retraction after coagulation. The next tool sweep
    # and surface normals see the new wall, without displacing held teeth.
    p[i] = p[i] - n[i] * (0.29 * converted[i] * (1.0 - wp.clamp(blanch[i], 0.0, 1.0)))


@wp.func
def link(p: wp.vec2, delta: float, pin: float):
    # Contact-line hysteresis. A thin coating stays behind. A thicker pool
    # drains downhill as the surface pressure overcomes the pinning barrier.
    shear = wp.max(0.0, delta - 0.087 * pin)
    x = wp.max(p[0] - 0.018 * pin, 0.0)
    y = wp.max(p[1] - 0.009 * pin, 0.0)
    return wp.vec2(x * wp.min(0.21, 0.175 * shear), y * wp.min(0.21, 0.27 * shear))


@wp.kernel
def spread(src: Film, h: H, grain: H, dst: Film):
    i, j = wp.tid()
    a = src[i, j]
    dh = wp.vec2(0.0)
    for k0 in range(4):
        x = wp.clamp(i + wp.where(k0 < 2, 2 * k0 - 1, 0), 0, LOCAL - 1)
        y = wp.clamp(j + wp.where(k0 > 1, 2 * k0 - 5, 0), 0, LOCAL - 1)
        b = src[x, y]
        pressure = h[i + 80, j + 80] - h[x + 80, y + 80] + 0.154 * float(j - y)
        pressure += 0.82 * ((a[0] + a[1]) - (b[0] + b[1])) + 0.093 * (grain[i, j] - grain[x, y])
        pin = 0.5 * (grain[i, j] + grain[x, y])
        wet = wp.clamp(10.0 * wp.min(a[0] + a[1], b[0] + b[1]), 0.0, 1.0)
        # Opposite sides of a face evaluate exactly opposite fluxes.
        dh += link(b, -pressure, pin) - link(a, pressure, pin) + (0.002 + 0.013 * wet) * (b - a)
    dst[i, j] = a + dh


@lru_cache(maxsize=1)
def ready():
    from scipy.ndimage import gaussian_filter
    import sys

    device = init()
    wp.load_module(module=sys.modules[__name__], device=device)
    n = np.random.default_rng(2245).normal(size=(LOCAL, LOCAL))
    g = gaussian_filter(n, (1.6, 0.92))
    return (1.0 + 0.78 * np.tanh(g / g.std() + 0.33 * n)).astype("f4")


class Body(Core):
    def __init__(self, codes):
        self.grain = wp.array(ready(), dtype=float, device=init())
        super().__init__(codes)
        self.skin = self.surface.numpy()

    def _surface(self, adapt=True):
        super()._surface(adapt)
        self._launch(
            buckle, NU * NV, self.surface, self.normal, self.seated, self.blanch, self.unfold, self.under
        )
        self._launch(contract, NU * NV, self.under, self.normal, self.wall_set, self.blanch)
        wp.copy(self.surface, self.under)
        self._launch(k.normals, NU * NV, self.surface, self.normal)

    def thermal_response(self, reaction):
        # Advance the contact field on the next committed tick. Do not
        # integrate a second time when a sensor frame is requested.
        if reaction.bed.ever:
            self.bed_offset = 0.38 * reaction.bed.converted
            self.shrink.assign(self.bed_offset)
        if reaction.wall.ever:
            self.wall_set.assign(reaction.wall_image("converted").ravel())

    def _gravity(self):
        self._launch(m.runoff, NU * (NV - 1), self.wet, self.g_area, self.surface, self.next_wet)
        self._launch(m.runoff, NU * (NV - 1), self.next_wet, self.g_area, self.surface, self.wet)
        self._launch(m.land, DROPS, self.fluids, self.vel, self.g_height, self.rain)
        self._launch(m.deposit, (LOCAL, LOCAL), self.rain, self.film)
        self._launch(spread, (LOCAL, LOCAL), self.film, self.g_height, self.grain, self.temp)
        self._launch(spread, (LOCAL, LOCAL), self.temp, self.g_height, self.grain, self.film)
