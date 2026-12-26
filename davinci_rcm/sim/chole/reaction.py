"""Contact history in material coordinates. All thermal parameters are dimensionless."""

import numpy as np
from .tissue import NU, NV
from .contact import LOCAL
from .hardware import transforms, sign

MAX_BUBBLES = 90


class Heat:
    """A cooling surface with a separate irreversible conversion fraction."""

    def __init__(self, shape, periodic=False):
        self.periodic = periodic
        self.temperature = np.zeros(shape, "f4")
        self.converted = np.zeros_like(self.temperature)
        self.direct = np.zeros_like(self.temperature)
        self.ever = False
        self.idle = True

    def add(self, points, strength, direct=False):
        if not len(points):
            return
        self.ever = True
        self.idle = False
        # A short footprint around each actual intersection. Cap the input
        # from overlapping sub-resolution strands at one saturating pulse.
        rr, cc = np.mgrid[-3:4, -3:4]
        ij = points[:, None, None, :]
        r = ij[..., 0] + rr
        c = ij[..., 1] + cc
        rows, cols = self.temperature.shape
        if self.periodic:
            c %= cols
        valid = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
        power = np.asarray(strength).reshape(-1, 1, 1) * np.exp(-0.36 * (rr**2 + cc**2))
        if direct:
            np.maximum.at(self.direct, (r[valid], c[valid]), np.minimum(1.0, 1.5 * power[valid]))
        np.add.at(self.temperature, (r[valid], c[valid]), power[valid])
        np.minimum(self.temperature, 1.0, out=self.temperature)

    def step(self):
        if self.idle:
            return
        t = self.temperature
        # Explicit four-neighbour transfer, insulated ends and a wrapped wall.
        flux = np.zeros_like(t)
        a = t[1:] - t[:-1]
        flux[:-1] += a
        flux[1:] -= a
        a = t[:, 1:] - t[:, :-1]
        flux[:, :-1] += a
        flux[:, 1:] -= a
        if self.periodic:
            a = t[:, 0] - t[:, -1]
            flux[:, -1] += a
            flux[:, 0] -= a
        t += 0.076 * flux
        t *= 0.913
        # Indirect heat at a stump may whiten a small patch. A charred
        # core requires direct sustained contact at that material point.
        limit = 0.43 + 0.57 * self.direct
        self.converted += 0.57 * np.maximum(t - 0.085, 0.0) * (limit - self.converted)
        if t.max() < 0.001:
            t.fill(0.0)
            self.idle = True


class Reaction:
    def __init__(self):
        self.bed = Heat((LOCAL, LOCAL))
        self.wall = Heat((NU, NV - 1), True)
        self.bubbles = []
        self.rng = np.random.default_rng(63277)
        self.contact_pulses = 0

    def advance(self, b, tip, new, power, bed_hit, wall_id):
        bubbles = [(p, age + 1, r) for p, age, r in self.bubbles if age < 9]
        if power and (len(new) or bed_hit or wall_id is not None):
            self.contact_pulses += 1
            if len(new):
                # Conduct down only the short residual portion of each strand.
                root = b.attachment[new]
                point = root + (b.edge[new] - root) * b.cracks[new, :1]
                dist = np.linalg.norm(point - root, axis=1)
                self.bed.add(np.rint(80 + 2 * root[:, :2]).astype(int), 0.093 * np.exp(-dist / 5.7))
                origin = point[:: max(1, len(point) // 3)][:3]
            else:
                origin = tip[None]
            if bed_hit:
                self.bed.add(np.rint(80 + 2 * tip[None, :2]).astype(int), 0.78, direct=True)
            if wall_id is not None:
                self.wall.add(np.array([divmod(wall_id, NV)]), 0.81, direct=True)
                origin = b.skin[[wall_id]]
            for p in origin:
                if self.rng.random() < 0.23:
                    continue
                q = p + self.rng.normal([0.0, 0.0, 0.11], [0.26, 0.22, 0.11])
                bubbles.append((q, 0, self.rng.uniform(0.084, 0.231)))
        self.bubbles = bubbles[-MAX_BUBBLES:]
        for area in (self.bed, self.wall):
            area.step()

    def wall_image(self, field):
        a = getattr(self.wall, field)
        return np.concatenate((a, a[:, :1]), axis=1)


class Transfer:
    """Independent 96 x 48 material maps per moving part, dry protein, blood,
    bile and dark cautery residue. Only real simulated contacts can write."""

    def __init__(self):
        self.atlas = np.zeros((16, 48, 96, 4), "f4")
        self.rng = np.random.default_rng(77102)
        self.sites = np.zeros((16, 4), "f4")
        self.foot = np.stack(np.mgrid[-6:7, -7:8], axis=-1).reshape(-1, 2)
        self.weight = np.exp(-np.sum((self.foot / [2.64, 3.6]) ** 2, 1)).astype("f4")
        self.hook = np.exp(-np.sum((self.foot / [4.2, 4.8]) ** 2, 1)).astype("f4")
        self.decay = np.array([0.998, 0.994, 0.979, 0.999], "f4")

    def stamp(self, slot, local, dye):
        # Matches the oblique local projection in the steel shader.
        row = np.rint(23.5 + 5.25 * (local[:, 2] + 0.39 * local[:, 0])).astype(int)
        col = np.rint((local[:, 1] - 6.0) * 5.5).astype(int)
        y = row[:, None] + self.foot[:, 0]
        x = col[:, None] + self.foot[:, 1]
        inside = (y >= 1) & (y < 47) & (x >= 1) & (x < 95)
        if not inside.any():
            return
        footprint = self.hook if slot == 7 else self.weight
        stain = np.asarray(dye, "f4")[None, None, :] * footprint[None, :, None]
        stain = stain * self.rng.uniform(0.45, 1.0, (*x.shape, 1)).astype("f4")
        np.maximum.at(self.atlas[slot], (y[inside], x[inside]), stain[inside])
        self.sites[slot] = np.maximum(self.sites[slot], stain[inside].max(0))

    def drain(self, slots):
        """Move the wet stain down the current tool, leaving dry residue fixed."""
        for slot in np.flatnonzero(self.sites[:, 1:3].max(1) > 0.003):
            # Project the same down vector as wall runoff onto the two atlas
            # axes. Transport only a mobile fraction, with an open boundary.
            x, y, z = -slots[slot, 2, :3] - 0.316 * slots[slot, 1, :3]
            film = self.atlas[slot, :, :, 1:3]
            for axis, speed in enumerate((z + 0.39 * x, y)):
                plane = film.swapaxes(0, axis)
                if speed < 0.0:
                    plane = plane[::-1]
                moved = plane * (np.array([0.069, 0.162], "f4") * abs(speed))
                plane -= moved
                plane[1:] += moved[:-1]
                plane[[0, -1]] = 0.0
            self.sites[slot, 1:3] = film.max(axis=(0, 1))

    def advance(self, b, d, poses, jaws, mode, new):
        for slot in np.flatnonzero(self.sites.any(1)):
            self.atlas[slot] *= self.decay
        self.sites *= self.decay
        slots = transforms(poses, b.codes, jaws).transpose(0, 2, 1)
        if d.bile or d.blood or d.injury:
            self.drain(slots)

        def local(slot, points):
            return (points - slots[slot, :3, 3]) @ slots[slot, :3, :3]

        # The tooth IDs resolve physical +/- faces. The mesh naming order
        # differs across instruments, so determine it from each neutral tip.
        if b.frame % 4 == 1 or d.touching[1]:
            for arm, start in ((0, 1), (2, 3)):
                for leaf in (1, 2):
                    slot = 5 * arm + 2 + leaf
                    actor = start + int(sign(b.codes[arm], leaf) < 0.0)
                    idx = np.flatnonzero(b.jaw_contact == actor)
                    if not len(idx):
                        continue
                    # Sample only the fluid touching these material nodes.
                    bile = 1.0 - np.exp(-float(b.sheen.ravel()[idx].max()) * 3.0) if d.bile else 0.0
                    decay = 0.23 + 0.20 * b.jaw_load[arm // 2]
                    self.stamp(
                        slot,
                        local(slot, b.skin[idx[:: max(1, len(idx) // 8)][:8]]),
                        (decay, 0.0, bile, 0.0),
                    )
        tip = poses[1].tip
        x, y = np.rint(tip[:2] * 2.0 + 80).astype(int)
        blood, bile = float(d.touching[0]), float(d.tip_wall)
        if 0 <= x < LOCAL and 0 <= y < LOCAL:
            floor = b.data["height"][x + 80, y + 80] + b.floor_map[x, y, 0]
            if abs(floor - tip[2]) < 1.24:
                amounts = 1.0 - np.exp(-b.pools[x, y] * 6.0)
                blood = max(blood, amounts[0])
                bile = max(bile, amounts[1])
        if not (len(new) or blood or bile or b.counts[1]):
            return
        # Blade or hook material is marked at the intersection, never by the
        # screen position of a smoke sprite or an unrelated active wound.
        pts = tip[None, :]
        if len(new):
            root = b.attachment[new]
            hits = root + b.cracks[new, :1] * (b.edge[new] - root)
            pts = np.vstack((tip, hits[:: max(1, len(hits) // 9)][:9]))
        burn = 0.94 if mode == 1 and d.active else 0.0
        deposit = (0.79 if len(new) else 0.37, blood, bile, burn)
        for slot in (7,) if b.codes[1] == "183" else (8, 9):
            self.stamp(slot, local(slot, pts), deposit)
