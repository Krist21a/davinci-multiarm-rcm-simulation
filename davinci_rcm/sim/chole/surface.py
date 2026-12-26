"""Fine serosa, capillary retention and two-species flow. Units are millimetres."""

from functools import lru_cache
import numpy as np
from . import kernels as k
from .kernels import wp, V, H, F, W
from .tissue import NU, NV
from .contact import LOCAL
from .solver import Body as Core, init
from .barrier import seat_wall

Film = wp.array2d(dtype=wp.vec2)


@wp.func
def patch_area(p: V, i: int, left: int, right: int):
    return wp.length(wp.cross(p[i + NV] - p[i - NV], p[right] - p[left]))


@wp.kernel
def laminate(surface: V, rest: V, pressure: F, layers: W):
    # Use the local area ratio for approximate incompressible thinning.
    # The last column duplicates the circumferential seam.
    i = wp.tid()
    u = i / NV
    v = i % NV
    state = layers[i]
    ratio = float(1.0)
    if u > 0 and u < NU - 1:
        left = u * NV + (v + NV - 2) % (NV - 1)
        right = u * NV + (v + 1) % (NV - 1)
        ref = patch_area(rest, i, left, right)
        now = patch_area(surface, i, left, right)
        ratio = wp.clamp((ref + 0.045) / (now + 0.045), 0.52, 1.65)
    squeeze = wp.clamp(0.55 * pressure[i] + 0.45 * state[1], 0.0, 1.0)
    thickness = ratio * (1.0 - 0.41 * squeeze)
    # Fraction of clear surface coating displaced. Keep this dimensionless
    # optical history separate from tracked volumes of blood and bile.
    loss = wp.clamp(0.79 * squeeze + 0.66 * (1.0 - ratio), 0.0, 1.0)
    dry = wp.lerp(state[3], loss, wp.where(loss > state[3], 0.37, 0.035))
    layers[i] = wp.vec4(state[0], state[1], thickness, dry)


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
    # Shear thinning and lubrication by a mixed film. Bound the per-edge
    # flux so even four outgoing neighbours + diffusion cannot overdraw.
    layer = x + y
    mobile = layer / (layer + 0.056)
    dilute = y / (layer + 0.012)
    drive = shear * (0.38 + 0.82 * mobile)
    blood = 0.089 + 0.116 * shear / (0.18 + shear) + 0.04 * dilute
    return wp.vec2(x * wp.min(0.21, blood * drive), y * wp.min(0.21, 0.283 * drive))


@wp.func
def capillary(src: Film, i: int, j: int):
    # A convex free surface has positive Laplace pressure. A wet patch
    # draws in adjacent liquid across a shallow gap at its contact line.
    a = src[i, j]
    near = src[wp.max(i - 1, 0), j] + src[wp.min(i + 1, LOCAL - 1), j]
    near += src[i, wp.max(j - 1, 0)] + src[i, wp.min(j + 1, LOCAL - 1)]
    h = a[0] + a[1]
    avg = 0.25 * (near[0] + near[1])
    return 0.24 * wp.clamp(h - avg, -0.46, 0.46) - 0.123 * avg / (avg + 0.061)


@wp.kernel
def spread(src: Film, h: H, grain: H, dst: Film):
    i, j = wp.tid()
    a = src[i, j]
    dh = wp.vec2(0.0)
    head = capillary(src, i, j)
    for k0 in range(4):
        x = wp.clamp(i + wp.where(k0 < 2, 2 * k0 - 1, 0), 0, LOCAL - 1)
        y = wp.clamp(j + wp.where(k0 > 1, 2 * k0 - 5, 0), 0, LOCAL - 1)
        b = src[x, y]
        pressure = h[i + 80, j + 80] - h[x + 80, y + 80] + 0.154 * float(j - y)
        pressure += 0.82 * ((a[0] + a[1]) - (b[0] + b[1])) + 0.093 * (grain[i, j] - grain[x, y])
        pressure += head - capillary(src, x, y)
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
    def __init__(self, codes, case=None, data=None):
        self.grain = wp.array(ready(), dtype=float, device=init())
        super().__init__(codes, case, data)
        self.skin = self.surface.numpy()
        self.coating = self.layers.numpy()

    def _surface(self, adapt=True):
        super()._surface(adapt)
        self._launch(
            buckle, NU * NV, self.surface, self.normal, self.seated, self.blanch, self.unfold, self.under
        )
        self._launch(contract, NU * NV, self.under, self.normal, self.wall_set, self.blanch)
        wp.copy(self.surface, self.under)
        if adapt:
            self._launch(seat_wall, NU * NV, self.surface, self.caps, self.holes, self.blanch)
        self._launch(k.normals, NU * NV, self.surface, self.normal)
        self._launch(laminate, NU * NV, self.surface, self.seated, self.blanch, self.layers)

    def bed_response(self, reaction, plate):
        # Advance the contact field on the next committed tick. Do not
        # integrate a second time when a sensor frame is requested.
        if reaction.bed.ever or self.plate_revision != plate.revision:
            self.plate_revision = plate.revision
            self.bed_offset = 0.38 * reaction.bed.converted + plate.sink
            self.shrink.assign(self.bed_offset)
        if reaction.wall.ever:
            self.wall_set.assign(reaction.wall_image("converted").ravel())

    def _bed_flow(self):
        self._launch(spread, (LOCAL, LOCAL), self.film, self.g_height, self.grain, self.temp)
        self._launch(spread, (LOCAL, LOCAL), self.temp, self.g_height, self.grain, self.film)
