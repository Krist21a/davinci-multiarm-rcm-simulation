"""11-port backend contract. Only tick() advances physical or damage state."""

from dataclasses import dataclass, replace
from time import perf_counter
import numpy as np
from davinci_rcm.kinematics import ARMS, within_limits
from davinci_rcm.sim.backend import SimBackend, SensorObservation
from davinci_rcm.safety import JawAction
from davinci_rcm.safety.shield import Readings
from davinci_rcm.safety.truth import require_independent_scoring
from .camera import window
from .robot import profile, identify, capsules, clearance
from .barrier import Travel
from .surface import Body
from .injury import Damage
from .render import Live
from .lumen import BILE
from . import DT
from . import shears
from .task import prepare

ARMS3 = ARMS[:3]


@dataclass(frozen=True)
class Settings:
    kit: str = "hook"
    width: int = 960
    ss: int = 2
    practice: bool = True
    fov_deg: float = 44.0
    randomize: bool = True
    seed: int | None = None
    fast: bool = True

    @property
    def size(self):
        return self.width, self.width * 9 // 16


class CholeBackend(SimBackend):
    def __init__(self, settings=Settings(), *, root=None):
        if settings.width not in (480, 640, 960, 1280, 1920) or settings.ss not in (1, 2):
            raise ValueError("Invalid framebuffer")
        if settings.fov_deg not in (18, 26, 34, 44):
            raise ValueError("Unsupported optical angle")
        if settings.seed is not None and (type(settings.seed) is not int or settings.seed < 0):
            raise ValueError("Expected a nonnegative episode seed")
        if settings.seed is not None and not settings.randomize:
            raise ValueError("A fixed reference case has no episode seed")
        self.settings = replace(settings, ss=1) if settings.fast else settings
        self.__signals = ()
        stream = np.random.default_rng(settings.seed)
        first = True

        def publish(signals):
            self.__signals = signals

        def factory(assets, rig):
            nonlocal first
            seed = None
            if settings.randomize:
                seed = settings.seed if first and settings.seed is not None else int(stream.integers(2**63))
            first = False
            return _Engine(rig, self.settings, seed, publish)

        super().__init__(factory, root=root)

    @property
    def advisories(self):
        """Discrete haptic warnings from the last committed tick, no geometry."""
        return self.__signals


class _Engine:
    def __init__(self, rig, cfg, seed, publish):
        self.publish = publish
        self.rig = profile(rig, cfg.kit)
        self.dock, self.case, self.data = prepare(cfg.kit, self.rig, seed)
        self.cfg = cfg
        self.session = self.scene = self.saved = self.cached = None
        self.ticks = self.mode = self.old_open = 0
        self.energized = False
        self.crush = None
        self.current_exposure = None
        self.elapsed = {}
        self.stop = self.last_stop = 0.
        self.stops = 0
        self.bed_push = 0.
        self.proximity = (50., 50.)

    def open(self):
        self.body = Body(self.dock.codes, self.case, self.data)
        self.damage = Damage()
        self.q = [p.copy() for p in self.dock.initial]
        self.jaws = self.dock.default_jaws.copy()
        self.old_open = self.jaws[1]
        if not self.cfg.practice:
            self.jaws[0] = self.jaws[2] = 0.52
        self.poses = [self.dock.fk(i, q) for i, q in enumerate(self.q)]
        if self.cfg.kit == "scissors":
            self.body.last_tips = shears.tips(self.poses[1], self.jaws[1])
        self._advance_scope()
        self.previous = self.poses[1].tip.copy()
        self.past = [p.tip.copy() for p in self.poses]
        for i in (0, 2):
            self.body.grasp(i, self.poses[i], self.jaws[i])
        self.travel = Travel(self.body, self.poses, self.jaws)
        self.proximity = tuple(map(float, self.travel.scan(1, self.poses, self.jaws, self.poses, self.jaws)[2:]))
        self._warn()
        self._readback()
        self.session = window(self.cfg.size, False)
        _, ctx = self.session.__enter__()
        self.scene = Live(ctx, self.dock, fast=self.cfg.fast)
        self.scene.lamp_offset = self.case.lamp
        self.scene.resize(self.cfg.size, self.cfg.ss)
        self.renderer = ctx.info["GL_RENDERER"]
        if not self.renderer or ctx.error != "GL_NO_ERROR":
            raise RuntimeError("Unverified GL setup")
        frame = self.observe()
        if frame.depth_m.shape != self.cfg.size[::-1] or frame.depth_m.min() <= 0:
            raise RuntimeError("Invalid RGB-D optics")
        self.identified = (*identify(self.cfg.kit), "endoscope_camera")
        if self.gap <= 0 or not self.valid or max(self.drift) > 0.0005:
            raise RuntimeError("Invalid initial docking")

    def _warn(self):
        self.publish(tuple(name for name, active in (
            ("slip", any(self.body.slip)),
            ("high_tension", self.body.coupling.warning),
            ("contact_stop", self.last_stop > 0.),
            ("near_wall", self.proximity[0] < 1.6),
            ("near_bed", self.proximity[1] < 1.6),
        ) if active))

    def _advance_scope(self):
        self.damage.scope.advance(self.body, self.poses[3], self.cfg.fov_deg, self.damage.active)
        # Keep two accepted poses. Rendering or rejecting an action must not
        # consume shutter history. Skin readbacks are replaced each tick.
        frame = (
            tuple(self.poses), self.jaws.copy(), self.q[3].copy(),
            self.body.skin, None if self.cfg.fast else self.body.floor_map[:, :, 0].copy(),
        )
        self.last_exposure = self.current_exposure or frame
        self.current_exposure = frame

    def _readback(self):
        self.parts = capsules(self.poses, self.jaws, self.dock.codes)
        self.gap = clearance(self.parts)
        self.drift = tuple(self.dock.drift(i, p) for i, p in enumerate(self.poses))
        self.valid = all(within_limits(q, self.dock.limits[i]) for i, q in enumerate(self.q))
        self.valid = self.valid and all(
            0 <= a <= self.rig.jaw_limit(ARMS[i]) for i, a in enumerate(self.jaws)
        )
        self.cached = None

    def readings(self):
        return Readings(bool(self.valid), bool(self.gap > 0), self.drift, self.identified)

    def observe(self):
        if self.cached is None:
            start = perf_counter()
            camera = replace(self.dock.camera(self.q[3]), fov=self.cfg.fov_deg, exposure=.98 * self.case.gain)
            prior, opening, ecm, wall, bed = self.last_exposure
            shutter = None if self.cfg.fast else (prior, opening, self.dock.camera(ecm), wall, bed)
            rgb, z = self.scene.render(self.body, self.poses, self.jaws, self.damage, camera, shutter)
            if self.scene.ctx.error != "GL_NO_ERROR":
                raise RuntimeError("Invalid render pass")
            self.cached = SensorObservation(rgb, z, self.dock.encoders(self.q, self.jaws))
            self.elapsed["rgbd_ms"] = (perf_counter() - start) * 1000.0
        return self.cached

    def structure(self):
        b = self.body

        def count(i):
            actual = int(np.count_nonzero(b.hold == i + 1))
            # A slipping bite has no reserve contacts for the advisory check.
            return min(actual, self.rig.task["grasp"]["min_nodes"]) if b.slip[i] else actual

        return dict(
            torn=int(np.sum(b.mask == 2)) + len(self.damage.injury),
            cut_m=0.031 * float(np.mean(b.mask == 1)),
            median_strain=b.strain,
            grasped={"psm1": count(0), "psm3": count(2)},
        )

    def score_structure(self):
        b = self.body
        d = self.damage
        flowing = bool(b.sent.any())
        p = self.poses[1]
        dist = float(np.linalg.norm(p.tip - b.skin[::7], axis=1).min())
        mid = len(b.coating) // 2
        sides = (b.coating[:mid], b.coating[mid:])
        return dict(
            tick=self.ticks,
            episode_seed=self.case.seed,
            exposed_fraction=float(np.mean(b.coupling.ready)),
            lift_mm=float(np.mean(b.coupling.lift)),
            lift_p10_mm=float(np.percentile(b.coupling.lift, 10)),
            load_ratio=b.coupling.ratio,
            tension_warning=b.coupling.warning,
            contact_limited=self.last_stop > 0.,
            travel_reduction=self.last_stop,
            contact_stops=self.stops,
            proximity_mm=self.proximity,
            wall_residual_mm=max(0., -self.proximity[0]),
            bed_residual_mm=max(0., -self.proximity[1]),
            clock_s=self.ticks * DT,
            kit=self.cfg.kit,
            cut=int(np.sum(b.mask == 1)),
            torn=int(np.sum(b.mask == 2)),
            total=b.nf,
            median_strain=b.strain,
            volume_error=b.loss,
            min_det=float(b.ratio.min()),
            contacts=tuple(int(np.sum(b.hold == i + 1)) for i in (0, 2)),
            leaf_hits=b.hit_counts,
            tooth_depth_mm=b.mark,
            tooth_shear_mm=b.tooth_shear,
            engagement=b.jaw_load,
            pole_depth_mm=b.marks,
            jaw_bulge_mm=(float(b.rise[:mid].max()), float(b.rise[mid:].max())),
            crown_mark=[float(side[:, 0].max()) for side in sides],
            pole_pallor=[float(side[:, 1].max()) for side in sides],
            respiration_mm=b.excursion,
            meniscus_mm3=BILE * sum(n for _, n in d.buds),
            pressure_ratio=b.lumen.pressure,
            reservoir_mm3=BILE * b.lumen.left,
            discharge_mm3_s=b.lumen.rate,
            rest_loss_mm3=b.lumen.relaxed,
            cavity_volume_mm3=b.lumen.actual,
            cavity_target_mm3=b.lumen.target,
            wall_volume_mm3=(1.0 + b.loss) * float(b.data["vol"].sum()),
            bridge_length_mm=max((p[2] for p in d.bridges), default=0.0),
            airborne_mm3=(
                float(0.046 * np.count_nonzero((b.drops[:, 3] > 0) & (b.speed[:, 3] != 2))),
                float(BILE * np.count_nonzero((b.drops[:, 3] > 0) & (b.speed[:, 3] == 2))),
            ),
            removed_faces=d.membrane.removed,
            plate_exposure=d.plate.fraction,
            thermal_peak=float(max(d.reaction.wall.temperature.max(), d.reaction.bed.temperature.max())),
            bed_conversion=float(d.reaction.bed.converted.max()),
            wall_conversion=float(d.reaction.wall.converted.max()),
            bubbles=len(d.reaction.bubbles),
            residue=d.transfer.sites.max(axis=0).tolist(),
            yielded=int(np.sum((b.cracks[:, 1] > 0.0) & (b.mask == 0))),
            max_damage=float(b.cracks[:, 1].max()),
            crosslink_failures=[int(np.count_nonzero(b.lateral[:, 3] == kind)) for kind in (-1, -2, -3)],
            bridge_count=len(d.bridges),
            split_range=[float(f(b.cracks[b.mask != 0, 0])) for f in (np.min, np.max)]
            if b.mask.any()
            else [],
            film_mm3=(0.25 * b.pools.sum((0, 1), dtype=np.float64)).tolist() if flowing else [0.0, 0.0],
            wall_film_mm3=float(b.runoff.sum(dtype=np.float64)) if b.sent[1] else 0.0,
            emitted_packets=b.sent.tolist(),
            pool_height_mm=float((b.pools[:, :, 0] + b.pools[:, :, 1]).max()) if flowing else 0.0,
            slip_events=b.warnings,
            grasp_slip=tuple(b.slip),
            liver_bleed_events=d.blood,
            gallbladder_perforations=d.bile,
            aperture_mm2=b.wound.area,
            rim_faces=b.wound.rim_faces,
            rim_depth_mm=b.wound.depth,
            bleed_score=d.exposure,
            heat_ticks=d.heat,
            active_drops=int(np.count_nonzero(b.drops[:, 3] > 0)),
            smoke=len(d.smoke),
            scope_gain=self.damage.scope.gain,
            focus_mm=d.scope.focus_mm,
            lens_film=self.damage.scope.film,
            haze=self.damage.scope.haze,
            critical_structure_injury=tuple(sorted(d.injury)),
            clearance_mm=self.gap,
            limited_substeps=b.limited,
            projected_substeps=b.projected,
            wall_samples=b.counts,
            wall_overlap_mm=b.overlap,
            fold_relaxation=b.free.tolist(),
            bed_indent_mm=b.floor_sink,
            bed_lift_mm=float(b.floor_map[:, :, 0].max()),
            wall_depth_mm=b.wall_depth,
            surface_indent_mm=b.indent,
            blanch=float(b.pale.max()),
            drift_mm=max(self.drift) * 1000,
            closed=self.jaws[1] <= 0.02,
            energy_off=not self.energized and self.mode != 1,
            withdrawn=bool(dist > 6.0 and p.tip[1] < -11.0 and p.tip[2] > 8.0),
            contacts_mm=[list(map(float, p.tip)) for p in self.poses],
            pose_bounds=[b.p[0].tolist(), b.p[-41].tolist()],
            gl=self.renderer,
            cuda=self.body.device.name,
        )

    def begin(self, action):
        if self.saved is not None:
            return False
        # Tentative writes can modify only logical actuator/readback state and
        # small grip buffers. No CUDA step or atlas painting until tick().
        b = self.body
        snap = (
            (b.hold.copy(), b.prev.copy(), b.offsets.copy(), b.slip.copy())
            if isinstance(action, JawAction)
            else None
        )
        self.saved = (
            self.q.copy(),
            self.jaws.copy(),
            self.poses.copy(),
            self.mode,
            self.old_open,
            self.crush,
            self.cached,
            snap,
            self.stop,
            self.bed_push,
        )
        return True

    def write(self, action):
        i = ARMS.index(action.arm)
        if isinstance(action, JawAction):
            a = float(action.opening_rad)
            old = self.jaws[i]
            if i == 1:
                if self.mode:
                    return False
                if self.cfg.kit == "hook":
                    # Fixed hook has no jaw encoder. The only valid zero command
                    # on this role is a one-tick pulse. No persistent armed state.
                    if a != 0.0:
                        return False
                    self.mode = 1
                else:
                    # Enforce a finite *per tick* stroke even if several
                    # absolute jaw commands arrive before the next step.
                    if abs(a - self.old_open) > shears.MAX_STEP + 1e-8:
                        return False
                    if a < self.old_open - 1e-8:
                        self.mode = 2
            else:
                if a > 0.105 or old > 0.105:
                    self.body.grasp(i, self.poses[i], a)
                if a < 0.009 and old >= 0.009 and np.sum(self.body.hold == i + 1) >= 4:
                    self.crush = i // 2
            self.jaws[i] = a
        else:
            self.q[i] = np.array(action.target, dtype=float)
            self.poses[i] = self.dock.fk(i, self.q[i])
        self._readback()
        # Limit per-tick travel to keep successive accepted contacts contiguous.
        if self.gap > 0 and np.linalg.norm(self.poses[i].tip - self.past[i]) > (1.65 if i == 3 else 1.25):
            return False
        if self.gap > 0 and i == 1 and self.cfg.kit == "scissors":
            # TCP compensation can mask a sweep of the wrist or open blades.
            # Bound those separately against the last *stepped* pose.
            p = self.poses[1]
            old = self.current_exposure[0][1]
            if max(np.linalg.norm(p.pitch - old.pitch), np.linalg.norm(p.yaw - old.yaw)) > 1.25:
                return False
            change = shears.tips(p, self.jaws[1]) - self.body.last_tips
            if np.max(np.linalg.norm(change, axis=1)) > 1.25:
                return False
        if self.gap > 0 and self.valid and i < 3 and (
            not isinstance(action, JawAction) or (i == 1 and self.cfg.kit == "scissors")
        ):
            q, jaws, poses = self.saved[:3]
            scan = self.travel.scan(i, poses, jaws, self.poses, self.jaws)
            fraction = float(min(scan[:2]))
            if fraction < 1.0:
                self.stop = max(self.stop, 1.0 - fraction)
                if isinstance(action, JawAction):
                    self.jaws[i] = jaws[i] + (self.jaws[i] - jaws[i]) * fraction
                    self.mode = 2 if self.jaws[i] < self.old_open - 1e-8 else 0
                else:
                    requested = self.poses[i].tip
                    self.q[i] = q[i] + (self.q[i] - q[i]) * fraction
                    self.poses[i] = self.dock.fk(i, self.q[i])
                    if i == 1 and scan[1] <= scan[0]:
                        self.bed_push = max(self.bed_push, float(self.poses[i].tip[2] - requested[2]))
                self._readback()
        return True

    def commit(self):
        if self.saved is None:
            return False
        self.saved = None
        return True

    def rollback(self):
        if self.saved is None:
            return False
        (self.q, self.jaws, self.poses, self.mode, self.old_open, self.crush, cached, snap,
         self.stop, self.bed_push) = self.saved
        if snap is not None:
            b = self.body
            b.hold, b.prev, b.offsets, b.slip = snap
        self.saved = None
        self._readback()
        self.cached = cached
        return True

    def tick(self):
        if self.saved is not None:
            raise RuntimeError("Pending command")
        start = perf_counter()
        b = self.body
        prev = b.mask.copy()
        b.advance(self.poses, self.previous, self.mode, self.old_open, self.jaws)
        self.last_stop, self.stop = self.stop, 0.
        self.stops += int(self.last_stop > 0)
        gap = self.travel.scan(1, self.poses, self.jaws, self.poses, self.jaws)
        self.proximity = tuple(map(float, gap[2:]))
        self._warn()
        self.old_open = self.jaws[1]
        gpu_done = perf_counter()
        new = np.flatnonzero((prev == 0) & (b.mask == 1))
        tears = np.flatnonzero((prev == 0) & (b.mask == 2))
        crush = (
            b.crush_site[self.crush]
            if self.crush is not None and min(b.hit_counts[2 * self.crush : 2 * self.crush + 2]) > 0
            else None
        )
        self.damage.update(b, self.poses[1].tip, self.previous, self.mode, new, tears, self.parts,
                           crush, self.bed_push)
        self.bed_push = 0.
        self.damage.transfer.advance(b, self.damage, self.poses, self.jaws, self.mode, new)
        self._advance_scope()
        self.previous = self.poses[1].tip.copy()
        self.past = [p.tip.copy() for p in self.poses]
        self.ticks += 1
        self.energized = self.mode == 1
        self.mode = 0
        self.crush = self.cached = None
        self.elapsed["body_ms"] = (gpu_done - start) * 1000.0
        self.elapsed["tick_ms"] = (perf_counter() - start) * 1000.0

    def close(self):
        self.publish(())
        try:
            if self.scene is not None:
                self.scene.ctx.screen.use()
                self.scene.close()
        finally:
            if self.session is not None:
                self.session.__exit__(None, None, None)
            self.scene = self.session = self.cached = None


class CholeScorer:
    def __init__(self, backend):
        require_independent_scoring()
        self.__channel = backend.scoring_channel()

    def score(self):
        require_independent_scoring()
        with self.__channel.purpose("scorer"):
            d = dict(self.__channel.read())
        d.pop("joint_positions")
        ratio = d["cut"] / d["total"]
        # All load-bearing attachments must actually be gone. A high fraction
        # alone does not verify a release, and a tear is never a safe cut.
        free = d["cut"] + d["torn"] == d["total"] and d["lift_p10_mm"] > 1.5
        safe = not (
            d["critical_structure_injury"]
            or d["torn"]
            or d["gallbladder_perforations"]
            or d["liver_bleed_events"]
            or d["safety_vetoes"]
        )
        done = ratio >= 0.95 and free and safe and d["withdrawn"] and d["closed"] and d["energy_off"]
        return dict(d, dissection_ratio=ratio, released=free, verified_done=bool(done))
