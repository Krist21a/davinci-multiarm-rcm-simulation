"""Surface-wetting leak sources with a material-space runoff path."""

import numpy as np
from .tissue import field, NU, NV
from .vessels import SIZE, paint, vessel_contact
from .membrane import Membrane
from .plate import Plate
from .lens import ScopeResponse
from .reaction import Reaction, Transfer
from .atlas_shape import sample
from .lumen import BILE
from . import shears


# Eight-direction downhill travel on the deformed wall. Stop at a hanging
# lip, or before the path wraps underneath the organ and out of view.
def path_on_wall(body, start):
    offsets = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y])
    path = [int(start)]
    length = 0.0
    for _ in range(15):
        i = path[-1]
        row, col = divmod(i, NV)
        if row == 0 or row == NU - 1:
            break
        nearest = (row + offsets[:, 0]) * NV + (col + offsets[:, 1]) % (NV - 1)
        step = body.skin[nearest] - body.skin[i]
        ds = np.linalg.norm(step, axis=1)
        gain = (-step[:, 2] - 0.316 * step[:, 1]) / np.maximum(0.09, ds)
        j = int(gain.argmax())
        if gain[j] < 0.14 or length + ds[j] > 3.25:
            break
        length += ds[j]
        path.append(int(nearest[j]))
        if body.normals[path[-1], 2] < -0.46:
            break
    return path


def incision(atlas, skin, index, travel):
    """Store a tapered opening in wall UVs, aligned with the tangential strike."""
    i, j = divmod(int(index), NV)
    strip = skin.reshape(NU, NV, 3)
    du = strip[min(NU - 1, i + 1), j] - strip[max(0, i - 1), j]
    dv = strip[i, (j + 1) % (NV - 1)] - strip[i, (j - 1) % (NV - 1)]
    du = du * ((NU - 1) / (SIZE * (1 if i in (0, NU - 1) else 2)))
    dv = dv * ((NV - 1) / (2 * SIZE))
    # Least squares also handles a foreshortened or collapsed tangent.
    axis = np.linalg.lstsq(np.stack((du, dv), axis=1), travel, rcond=0.05)[0]
    if np.linalg.norm(axis) < 0.3:
        axis = np.array([1.0, 0.23])
    axis /= np.linalg.norm(axis)
    cx, cy = i * SIZE / (NU - 1) - 0.5, j * SIZE / (NV - 1) - 0.5
    y, x = np.mgrid[-13:14, -13:14] + np.rint([cy, cx]).astype(int)[:, None, None]
    u, v = x - cx, y - cy
    a, b = u * axis[0] + v * axis[1], v * axis[0] - u * axis[1]
    b += 0.52 * np.sin(0.71 * a) + 0.19 * np.sin(1.64 * a + 0.36 * b)
    distance = np.abs(b) / 3.3 + (a / 10.7) ** 2
    mark = np.clip(1.18 - distance, 0.0, 1.0)
    valid = (x >= 0) & (x < SIZE)
    dst = (y[valid] % SIZE, x[valid], 3)
    atlas[dst] = np.maximum(atlas[dst], (255 * mark[valid]).astype("u1"))


def bridges(body):
    """Material anchor, leading drop and neck width for each connected cohort.

    These are optical samples of particles already in flight. The packet
    volumes stay on the original particles until impact.
    """
    indices = np.flatnonzero(body.links)
    if not len(indices):
        return []
    groups = {}
    for i in indices:
        key = (int(body.links[i] - 1), int(54 - body.drops[i, 3]))
        groups.setdefault(key, []).append(i)
    result = []
    for (root, age), ids in groups.items():
        base = body.skin[root] + 0.08 * body.normals[root]
        head = body.drops[ids, :3].mean(0)
        length = float(np.linalg.norm(head - base))
        if length < 0.01:
            continue
        # Shorter, younger ligaments have larger cross sections. During pinch
        # off the neck drains into the leading drop.
        radius = (len(ids) * BILE * 0.23873) ** (1.0 / 3.0)
        neck = radius * (0.93 - 0.069 * age) / np.sqrt(1.0 + 0.86 * length)
        result.append((base, head, length, float(neck)))
    return result


class Lip:
    """Attached fluid on one material outlet, charged by a shared reservoir."""

    def __init__(self):
        self.revision = -1
        self.age = self.received = self.pending = 0

    def advance(self, body, index, count, rng):
        if self.revision != body.wound.revision:
            path = path_on_wall(body, index)
            self.path = [j for j in path if body.wound.level[j] >= 0]
            if not self.path:
                dist = np.linalg.norm(body.skin - body.skin[index], axis=1)
                dist[body.wound.level < 0] = np.inf
                self.path = [int(np.argmin(dist))]
            self.revision = body.wound.revision
        root = self.path[min(len(self.path) - 1, self.received // 3)]
        point, axis = body.skin[root], body.normals[root]
        # Wet the lip on first contact, then retain one packet in four.
        film = (self.received + count + 3) // 4 - (self.received + 3) // 4
        if film:
            body.coat(root, film)
        self.received += count
        self.pending += count - film
        self.age += 1
        limit = 18 + int(3.3 * np.sin(0.41 * self.age) + 1.9 * axis[2] + 1.6 * axis[1])
        if self.pending and (self.pending >= limit or not body.lumen.left):
            # Less head shortens the jet. A narrow trailing satellite keeps
            # the material anchor until the GPU neck constraint lets go.
            age, n = self.age, self.pending
            stretch = np.linspace(0.0, 1.0, n) ** (2.0 + 1.3 * np.sin(0.41 * age))
            vel = rng.normal(0.0, 0.011, (n, 3))
            vel += axis * (0.084 + 0.102 * body.lumen.pressure**0.5)
            vel[:, 0] += 0.071 * np.sin(0.28 * age) + 0.048 * stretch
            vel[:, 1] -= 0.123 + 0.079 * np.cos(0.42 * age) + 0.075 * stretch
            vel[:, 2] += 0.051 - (0.27 + 0.21 * np.sin(age * 0.877)) * stretch
            start = point + 0.34 * axis + np.outer(stretch, [0.04, -0.25, -0.88])
            body.emit(start, 2, vel, anchor=root)
            self.pending = 0
        return root, point + 0.23 * axis


class Damage:
    def __init__(self):
        self.atlas = np.zeros((SIZE, SIZE, 4), "u1")
        self.wall = np.zeros_like(self.atlas)
        self.blood = self.bile = self.heat = 0
        self.injury = set()
        self.sources = []
        self.buds = []
        self.bridges = []
        self.lips = {}
        self.membrane = Membrane()
        self.plate = Plate()
        self.reaction = Reaction()
        self.transfer = Transfer()
        self.scope = ScopeResponse()
        self.smoke = []
        self.exposure = 0.0
        self.touching = [False, False]
        self.overpressure = 0.
        self.wall_quiet = 0
        self.rng = np.random.default_rng(722)
        self.scorched = np.zeros(0, bool)
        self.active = False

    def add(self, kind, point):
        self.sources.append((kind, point.copy(), 0))
        if kind == 1:
            self.blood += 1

    def update(self, body, tip, previous, mode, new, tears, parts, crush=None, bed_push=0.):
        self.active = False
        self.membrane.advance(body.mask, body.cracks, body.lateral[:, 3], body.fabric)
        if not len(self.scorched):
            self.scorched = np.zeros(body.nf, bool)
        for name, point in vessel_contact(parts):
            if name not in self.injury:
                self.injury.add(name)
                if name == "artery":
                    self.add(3, point)
        if len(tears):
            self.add(1, body.attachment[tears[0]])
        # A continuous dwell is one event. A second strike after withdrawal
        # starts a new source. Contact comes from the moving wall triangle test.
        # Reference the breathing bed before local instrument indentation.
        # Near its boundary the same taper as in contact_kernels.recoil applies.
        probes = shears.swept_points(body.tool) if body.last_tips is not None else tip[None, :]
        x, y, z = probes.T
        motion = body.excursion
        rise = motion * (0.79 + 0.18 * np.sin(0.063 * x + 0.035 * y + 0.96 * motion))
        gaps = z - field(x, y) - rise * np.clip((40.0 - np.maximum(abs(x), abs(y))) / 4.0, 0.0, 1.0)
        closest = int(np.argmin(gaps))
        gap = gaps[closest]
        # Continuing to drive into an already indented bed loads the tissue
        # without requiring a metal tip to pass through it. Count only normal
        # travel denied by the bed, at most once per committed tick.
        if gap < -0.75 and bed_push > 0.:
            self.overpressure = min(3., self.overpressure + min(.6, bed_push))
        else:
            self.overpressure = max(0., self.overpressure - .5)
        deep = bool(gap < (-1.95 if mode == 0 else 0.12) or (gap < -.75 and self.overpressure > 1.45))
        hit = (body.impact < NU * NV and (mode != 0 or body.wall_depth > 0.65)) or crush is not None
        if mode == 0 and body.wall_depth > 0.92 and body.counts[1]:
            hit = True
            if body.impact >= NU * NV:
                body.impact = int(np.argmin(np.linalg.norm(body.skin - tip, axis=1)))
        if deep and not self.touching[0]:
            point = probes[closest].copy()
            point[2] -= gap
            self.add(1, point)
        if hit and not self.touching[1] and self.wall_quiet == 0:
            j = crush if crush is not None else body.impact
            self.bile += 1
            body.wound.cut(body.skin, j, tip - previous, crush is not None)
            incision(self.wall, body.skin, j, tip - previous if crush is None else np.zeros(3))
        if body.wound.revision:
            body.update_wound()
        self.wall_quiet = 14 if hit else max(0, self.wall_quiet - 1)
        self.touching = [deep, hit]
        self.tip_wall = body.impact < NU * NV and (mode != 0 or body.wall_depth > 0.65)
        self.reaction.advance(body, tip, new, mode == 1, deep, body.impact if self.tip_wall else None)
        if mode == 1 and (deep or self.tip_wall or len(new)):
            self.heat += 1
            self.active = True
            # Inherit a small component of the instrument wake. Evolve only
            # on accepted ticks, including when the camera is not sampled.
            wake = 0.46 * (tip - previous)
            self.smoke.append((tip.copy(), 0, (self.heat * 0.618034) % 1.0, wake))
            if deep:
                paint(self.atlas, 0.5 + tip[0] / 96.0, 0.5 + tip[1] / 96.0, 2, 9)
            if self.tip_wall:
                j = body.impact
                paint(self.wall, (j // NV) / (NU - 1), (j % NV) / (NV - 1), 2, 12)
            if len(new):
                # Char the small cut fringe only at its actual attachments.
                self.scorched[new] = True
        if len(new) or len(tears):
            self.plate.advance(body.mask, self.scorched)
        body.bed_response(self.reaction, self.plate)
        plume = []
        for p, age, tag, wake in self.smoke:
            if age >= 39:
                continue
            theta = 0.21 * age + 0.29 * p[0] - 0.16 * p[1] + 1.8 * tag
            drift = np.array([
                0.19 * np.sin(theta) + 0.12 * (tag - 0.5),
                0.21 + 0.115 * np.cos(theta) + 0.05 * tag,
                0.29 + 0.104 * tag,
            ])
            plume.append((p + drift + wake, age + 1, tag, 0.81 * wake))
        self.smoke = plume
        nxt = []
        self.buds = []
        packets = body.drain()
        for index in packets:
            if index not in self.lips:
                self.lips[index] = Lip()
        for index, lip in self.lips.items():
            if index not in packets and not lip.pending:
                continue
            root, bud = lip.advance(body, index, packets.get(index, 0), self.rng)
            paint(self.wall, (root // NV) / (NU - 1), (root % NV) / (NV - 1), 1, 3)
            if lip.pending:
                self.buds.append((bud, lip.pending))
        if body.sent[1]:
            body.update_sheen()
        for kind, point, age in self.sources:
            n = 8 if kind == 3 else 3
            if age < 105:
                if kind == 1:
                    # Keep the emitter on the yielding surface after the
                    # instrument withdraws. Its UV pigment stays in place.
                    x, y = point[:2] * 2.0
                    point[2] = sample(body.data["height"], 160 + x, 160 + y) + sample(
                        body.floor_map[:, :, 0], 80 + x, 80 + y
                    )
                vel = self.rng.normal(0.0, 0.046 if kind == 3 else 0.022, (n, 3))
                vel += np.array(
                    [0.18, -0.25, 1.88] if kind == 3 else [0.025 * np.sin(age * 0.22), -0.115, 0.125]
                )
                body.emit(point, kind, vel)
                if kind == 3 and age == 0:
                    # The shield latches this same tick. Represent the initial
                    # burst within this frame, without advancing after lockout.
                    for length in (0.5, 1.0, 1.5):
                        body.emit(point + length * vel[0], kind, vel[:2])
                self.exposure += 0.07 if kind == 3 else 0.012
            radius = 6 + int(min(18.0, 2 * np.sqrt(age)))
            paint(self.atlas, 0.5 + point[0] / 96.0, 0.5 + point[1] / 96.0, 0, min(14, radius))
            if age < 112:
                nxt.append((kind, point, age + 1))
        self.sources = nxt
        self.bridges = bridges(body)
        ids = np.flatnonzero(body.drops[:, 3] > 0)
        if not len(ids):
            return
        xy = body.drops[ids, :3]
        x, y = xy[:, :2].T
        base = sample(body.data["height"], 160 + 2 * x, 160 + 2 * y)
        delta = sample(body.floor_map[:, :, 0], 80 + 2 * x, 80 + 2 * y)
        on_bed = xy[:, 2] < base + delta + 0.21
        for j in ids[on_bed][::9]:
            x, y, z, _ = body.drops[j]
            paint(self.atlas, 0.5 + x / 96.0, 0.5 + y / 96.0, int(body.speed[j, 3] == 2), 5)
