"""Episode geometry and task constraints in the local liver frame (millimetres)."""

from dataclasses import dataclass
import numpy as np
from . import bite
from .distal import rotation
from .robot import HOME
from .tissue import template, NX, ROWS, field


CENTER = np.array([3.5, 8.5, 8.0])
OUTWARD = np.array([0.0, 0.8, 0.6])


@dataclass(frozen=True)
class Case:
    seed: int | None
    shift: tuple
    yaw: float
    scale: tuple
    lamp: tuple
    gain: float
    bonds_seed: int

    def organ(self, points):
        scaled = CENTER + (points - CENTER) * self.scale
        if self.seed is None:
            return scaled
        # The two grasp points do not determine the intervening anatomy.
        # Smooth transverse bends vanish at both cuffs. Use the same material
        # coordinate as the sheared cross sections of the resting lattice.
        u = np.clip((points[..., 0] + .118 * points[..., 1] + 18.) / 43., 0., 1.)
        rng = np.random.default_rng([self.bonds_seed, 327])
        knots = rng.uniform(-1., 1., (3, 2)) * [2.3, 1.45]
        k = np.minimum((u * 2).astype(int), 1)
        t = u * 2 - k
        blend = (.5 - .5 * np.cos(np.pi * t))[..., None]
        bend = knots[k] * (1 - blend) + knots[k + 1] * blend
        bend *= np.sin(np.pi * u)[..., None] ** 2
        # Stay tangent to each sheared slice, preserving its volume.
        scaled[..., 0] -= .118 * self.scale[0] / self.scale[1] * bend[..., 0]
        scaled[..., 1:] += bend
        return scaled

    def install(self, dock):
        """Change coordinates of the *whole* rigid rig, including its RCM.
        The controller always sees the same calibrated robot in the lab frame.
        """
        basis = rotation(self.yaw).T
        for i, cfg in enumerate(dock.config):
            dock.ports[i] = basis @ (dock.ports[i] - self.shift)
            cfg["rcm_world"] = dock.ports[i] * 0.001
            for axis in ("axis_home", "transverse_x", "transverse_y"):
                cfg[axis] = basis @ cfg[axis]
        for i in (0, 2):
            goal = self.organ(HOME[i])
            q = dock.solve(i, dock.initial[i], goal)
            if np.linalg.norm(dock.fk(i, q).tip - goal) > 0.05:
                return False
            dock.initial[i] = q
        return True

    def material(self, dock):
        d = template()
        if self.seed is None:
            return bite.preloaded(d, dock.codes, dock)
        data = dict(d)
        for name in ("x", "skin", "top"):
            data[name] = self.organ(d[name]).astype("f4")
        # Rebuild the stress-free tetrahedra after scaling and bending.
        a, b, c, e = data["x"][d["t"]].astype(float).transpose(1, 0, 2)
        dm = np.stack((b - a, c - a, e - a), axis=2)
        data["B"] = np.linalg.inv(dm).astype("f4")
        data["vol"] = np.linalg.det(dm) / 6.
        data["relax"] = (self.organ(d["skin"] + d["relax"]) - data["skin"]).astype("f4")
        data["rest"] = d["rest"] * (
            np.linalg.norm(data["top"] - d["bottom"], axis=1)
            / np.linalg.norm(d["top"] - d["bottom"], axis=1)
        )
        return bite.preloaded(data, dock.codes, dock)

    def bonds(self, n):
        values = bite.bonds(n)
        if self.seed is not None:
            rng = np.random.default_rng(self.bonds_seed)
            x = np.linspace(0, 8, n // ROWS)
            patch = np.interp(x, np.arange(9), rng.uniform(-1, 1, 9)).repeat(ROWS)
            values[:, 0] *= 1 + 0.19 * patch + rng.uniform(-0.04, 0.04, n)
            values[:, 1] *= 1 + 0.33 * patch
        return values


def prepare(kit, rig, seed):
    from .robot import Dock, capsules, clearance

    rng = np.random.default_rng(seed)
    for _ in range(48):
        dock = Dock(kit, rig)
        if seed is None:
            case = Case(None, (0., 0., 0.), 0., (1., 1., 1.), (5.4, 5.9), 1., 0)
        else:
            case = Case(
                seed, tuple(rng.uniform(-1, 1, 3) * [5.8, 5.4, 1.8]),
                np.deg2rad(rng.uniform(-10, 10)), tuple(rng.uniform(.92, 1.08, 3)),
                tuple(rng.uniform(2.0, 9.0, 2)), rng.uniform(.75, 1.22),
                int(rng.integers(2**32)),
            )
            # All four initial joint vectors vary. The two graspers are
            # re-seated by IK, not teleported after the first physics step.
            dock.initial[1] += rng.uniform(-1, 1, 6) * [.85, 1., .002, .21, .085, .09]
            if dock.initial[1][0] < dock.limits[1][0, 0]:
                continue
            dock.initial[3] += rng.uniform(-1, 1, 3) * [2.8, 2.1, .004]
            for i in (0, 2):
                dock.initial[i][3] = rng.uniform(-.085, .085)
        if not case.install(dock):
            continue
        poses = [dock.fk(i, q) for i, q in enumerate(dock.initial)]
        if clearance(capsules(poses, dock.default_jaws, dock.codes)) <= 0:
            continue
        data = case.material(dock)
        if data["vol"].min() <= 0:
            continue
        skin = data["skin"][::9]
        if (skin[:, 2] - field(*skin[:, :2].T)).min() < 0.65:
            continue
        # Reject an embedded start rather than let the first tick push the
        # tool through tissue. Never select on a policy or trial outcome.
        tip = poses[1].tip
        if tip[2] < field(*tip[:2]) + 2.5 or np.min(np.linalg.norm(skin - tip, axis=1)) < 4.1:
            continue
        if all(bite.patch(data["skin"], data["x"], data["exterior"], poses[i],
                          dock.default_jaws[i], dock.codes[i]).any() for i in (0, 2)):
            return dock, case, data
    raise RuntimeError("Unable to dock the sampled case")


class Traction:
    """Coarse longitudinal load transfer coupled to the tetrahedral solve."""

    def __init__(self, data):
        self.neutral = data["top"] - data["bottom"]
        self.unit = self.neutral / np.linalg.norm(self.neutral, axis=1)[:, None]
        self.rest = data["x"]
        # Stable material weights. Do NOT renormalize after a cut, which
        # would make the remaining strands magically replace a lost anchor.
        x = self.rest[:, 0]
        u = np.clip((x - HOME[0, 0]) / (HOME[2, 0] - HOME[0, 0]), 0, 1)
        self.blend = np.column_stack((1 - u, u)).astype("f4")
        # The ends already have the local tooth and tetrahedron constraints.
        self.transfer = np.clip(np.min(self.blend, axis=1) * 4, 0, 1)[:, None]
        self.axis = np.linspace(x.min(), x.max(), NX)
        diff = self.axis[:, None] - data["top"][:, 0]
        w = np.exp(-0.5 * (diff / 2.8) ** 2)
        self.weights = (w / np.maximum(33, w.sum(1, keepdims=True))).astype("f4")
        self.slabs = np.clip(np.rint((x - x.min()) / np.ptp(x) * (NX - 1)).astype(int), 0, NX - 1)
        self.ready = np.zeros(len(data["top"]), bool)
        self.lift = np.zeros(len(self.ready))
        self.ratio = 0.
        self.warning = False

    def evaluate(self, body):
        intact = body.mask == 0
        span = body.edge - body.attachment
        self.lift = (span - self.neutral) @ OUTWARD
        self.ratio = float(np.max((body.elastic / body.strength)[intact], initial=0))
        self.warning = self.ratio >= .64
        # Local separation, local tensile extension AND load transmitted
        # through the cuffs. Contact with the cutter alone cannot expose a plane.
        grip = []
        for label in (1, 3):
            on = body.hold == label
            grip.append(float(np.mean((body.p[on] - self.rest[on]) @ OUTWARD)) if on.any() else 0.)
        held = all(np.any(body.hold == label) for label in (1, 3)) and sum(grip) > 2.0
        self.ready = intact & held & (self.lift > .85) & (body.elastic > .045)

    def forces(self, body, targets):
        # Two elastic paths. The gripped ends load the compliant body and
        # intact bundles resist that displacement. Cutting a loaded patch
        # removes only its resistance. No kinematic release animation.
        support = (body.mask == 0) * np.maximum(body.elastic, 0.) * body.data["rest"]
        load = self.weights @ ((support * body.stiffness)[:, None] * self.unit)
        force = -0.00135 * load[self.slabs]
        on = [body.hold == label for label in (1, 3)]
        if all(group.any() for group in on):
            ends = np.array([(targets[g] - self.rest[g]).mean(0) for g in on])
            # Limit tangential load transfer. A sideways drag must still be
            # able to slide out of a cuff while a normal pull tensions the bed.
            normal = np.outer(ends @ OUTWARD, OUTWARD)
            tangent = ends - normal
            shear = np.linalg.norm(tangent, axis=1, keepdims=True)
            tangent *= np.minimum(1., 1.5 / np.maximum(1e-5, shear))
            delta = self.blend @ (normal + tangent) - (body.p - self.rest)
            force += .0015 * (delta * self.transfer)
        return force.astype("f4")
