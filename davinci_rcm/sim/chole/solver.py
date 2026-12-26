"""8x3 XPBD, surface quadrature and viscoelastic liver on one CUDA graph."""

import numpy as np
import os
from pathlib import Path

SUB, ITER, DROPS = 8, 3, 2048
from . import kernels as k
from .kernels import wp
from . import contact_kernels as c
from . import mechanics as m, bite
from .tissue import template, respiration, NS, NU, NV
from .contact import LOCAL, NC, quadrature, probes, traction_map
from . import shears
from .task import Traction
from .wound import Wound
from .lumen import BILE, Lumen, fan, volume
from .membrane import crosslinks
from functools import lru_cache


@lru_cache(maxsize=1)
def init():
    # NVRTC on Windows may reject a non-ASCII include directory.
    if os.name == "nt" and not str(wp.__file__).isascii():
        from warp._src import build

        build.warp_home = os.path.relpath(Path(wp.__file__).parent)
        wp.config.use_precompiled_headers = False
    wp.init()
    if os.name == "nt" and not str(wp.config.kernel_cache_dir).isascii():
        # Warp resolves the cache to an absolute path at init. The native
        # Windows writer needs a relative path under non-ASCII checkouts.
        wp.config.kernel_cache_dir = os.path.relpath(wp.config.kernel_cache_dir)
    device = wp.get_device("cuda:0")
    wp.load_module(module=k, device=device)
    wp.load_module(module=c, device=device)
    wp.load_module(module=m, device=device)
    return device


class Readback:
    """Reusable CPU views for the results of one CUDA graph launch."""

    def __init__(self, *arrays):
        self.buffers = [(wp.empty_like(src, device="cpu", pinned=True), src) for src in arrays]
        self.views = {id(src): dst.numpy() for dst, src in self.buffers}

    def capture(self):
        for dst, src in self.buffers:
            wp.copy(dst, src)

    def __getitem__(self, src):
        return self.views[id(src)]


class Body:
    def __init__(self, codes, case=None, data=None):
        self.codes = codes
        self.device = init()
        self.data = d = bite.preloaded(template(), codes) if data is None else data
        self.coupling = Traction(d)
        self.n = len(d["x"])
        self.nt = len(d["t"])
        self.nf = len(d["top"])
        self.p = d["x"].copy()
        self.skin = d["skin"].copy()
        self.edge = d["top"].copy()
        self.mask = np.zeros(self.nf, np.int32)
        self.ratio = np.ones(self.nt, np.float32)
        self.hold = np.zeros(self.n, "i4")
        self.prev = self.p.copy()
        self.offsets = self.p.copy()
        self.slip = [False, False, False]
        self.warnings = 0
        self.tool = np.zeros((shears.PROBE_SIZE, 3), "f4")
        self.last_tips = None
        if codes[1] == "179":
            self.tool[8:shears.TIPS] = shears.profile()
        self.drops = np.zeros((DROPS, 4), "f4")
        self.links = np.zeros(DROPS, "i4")
        self.speed = self.drops.copy()
        self.ptr = 0
        for name, dtype in (
            ("x", wp.vec3),
            ("t", wp.vec4i),
            ("B", wp.mat33),
            ("gi", wp.vec4i),
            ("gw", wp.vec4),
            ("top", wp.vec3),
            ("bottom", wp.vec3),
            ("rest", float),
            ("ids", wp.vec4i),
            ("w", wp.vec4),
            ("skin", wp.vec3),
            ("vol", float),
            ("offsets", int),
            ("gather", int),
            ("degree", int),
            ("height", float),
        ):
            setattr(self, "g_" + name, wp.array(d[name], dtype=dtype, device=self.device))
        self.alpha = wp.array(1.0 / d["vol"], dtype=float, device=self.device)

        def zero(n, dtype):
            return wp.zeros(n, dtype=dtype, device=self.device)

        self.X = wp.clone(self.g_x)
        self.old = wp.clone(self.X)
        self.v = zero(self.n, wp.vec3)
        self.lam = zero(self.nt, wp.vec2)
        self.delta = zero(4 * (self.nt + self.nf), wp.vec3)
        self.a, self.b = wp.clone(self.X), wp.clone(self.X)
        self.held = zero(self.n, int)
        self.probe = zero(len(self.tool), wp.vec3)
        self.status = zero(self.nf, int)
        self.surface = wp.clone(self.g_skin)
        self.normal = wp.empty_like(self.surface)
        self.under = wp.empty_like(self.surface)
        self.sink = zero(NU * NV, float)
        self.after = zero(NU * NV, float)
        self.indent = 0.0
        self.end = wp.clone(self.g_top)
        self.det = zero(self.nt, float)
        self.blocked = zero(SUB, int)
        self.limited = 0
        self.guard = zero(SUB, int)
        self.projected = 0
        self.hit = zero(1, int)
        self.wound = Wound()
        self.lumen = Lumen(d)
        offset, edges = fan(d["inner"], self.n)
        inner = np.unique(d["inner"])
        self.ninner = len(inner)
        self.inside = wp.array(inner, dtype=int, device=self.device)
        self.fan_offset = wp.array(offset, dtype=int, device=self.device)
        self.fan_edges = wp.array(edges, dtype=wp.vec2i, device=self.device)
        self.grad = zero(self.ninner, wp.vec3)
        self.terms = zero(self.ninner, wp.vec2)
        self.sums = zero(32, wp.vec2)
        self.goal = zero(1, float)
        self.goal.fill_(self.lumen.initial)
        self.holes = zero(NU * (NV - 1), int)
        self.removed = zero(2 * (NU - 1) * (NV - 1), int)
        self.rim_revision = 0
        self.fluids = zero(DROPS, wp.vec4)
        self.vel = zero(DROPS, wp.vec4)
        self.impulse = zero(DROPS, wp.vec3)
        self.ties = zero(DROPS, int)
        self.frame = 0
        self.leaves = zero(16, wp.vec3)
        self.profiles = wp.array(bite.profiles(codes), dtype=wp.vec4, device=self.device)
        self.raw = zero(NU * NV, wp.vec3)
        self.memory = zero(NU * NV, wp.vec3)
        self.creep = zero(NU * NV, wp.vec3)
        self.crest = zero(NU * NV, float)
        self.tangent = zero(NU * NV, wp.vec3)
        self.anchor = zero(NU * NV, wp.vec4)
        self.shear_depth = zero(NU * NV, float)
        self.tooth_shear = [0.0, 0.0]
        self.layers = zero(NU * NV, wp.vec4)
        self.teeth = zero(NU * NV, int)
        self.depth = zero(NU * NV, float)
        self.extruded = zero(NU * NV, float)
        self.rise = np.zeros(NU * NV, "f4")
        self.hit_counts = [0] * 4
        self.missing = [0, 0]
        self.crush_site = [None, None]
        self.mark = 0.0
        self.jaw_load = [0.0] * 2
        self.marks = [0.0] * 2
        material = bite.bonds(self.nf) if case is None else case.bonds(self.nf)
        self.strength, self.stiffness = material[:, 0], material[:, 1]
        self.bonds = wp.array(material, dtype=wp.vec4, device=self.device)
        self.drive = zero(self.n, wp.vec3)
        self.exposed = zero(self.nf, int)
        self.front = zero(self.nf, int)
        self.fracture = zero(self.nf, wp.vec4)
        self.fabric = crosslinks(d)
        self.weave = wp.array(self.fabric, dtype=wp.vec4, device=self.device)
        self.cross = zero(len(self.fabric), wp.vec4)
        self.lateral = np.zeros_like(self.fabric)
        self.severed = zero(self.nf, wp.vec4)
        self.captured = zero(self.nf, wp.vec4)
        self.caught_cross = zero(len(self.fabric), wp.vec4)
        self.bend = zero(self.nf, wp.vec4)
        self.pinched = np.zeros((self.nf, 4), "f4")
        self.breaks = np.zeros((self.nf, 4), "f4")
        self.cracks = np.zeros((self.nf, 4), "f4")
        self.film = zero((LOCAL, LOCAL), wp.vec2)
        self.temp = wp.empty_like(self.film)
        self.rain = zero(LOCAL * LOCAL * 2, int)
        self.pools = np.zeros((LOCAL, LOCAL, 2), "f4")
        self.wave = zero((LOCAL, LOCAL), wp.vec2)
        self.next_wave = wp.empty_like(self.wave)
        self.ripples = np.zeros_like(self.pools)
        self.sent = np.zeros(2, "i4")
        ref = self.skin.reshape(NU, NV, 3)[:, :-1]
        self.area = np.clip(
            np.linalg.norm(np.cross(*np.gradient(ref, axis=(0, 1))), axis=2), 0.056, 0.68
        ).ravel()
        self.g_area = wp.array(self.area, dtype=float, device=self.device)
        self.wet = zero(NU * (NV - 1), float)
        self.next_wet = wp.empty_like(self.wet)
        self.runoff = np.zeros(NU * (NV - 1), "f4")
        self.sheen = np.zeros((NU, NV), "f4")
        self.changed = False
        self.last_caps = None
        self.compression = zero(self.n, float)
        self.blanch = zero(NU * NV, float)
        self.caps = zero(NC * 2, wp.vec4)
        self.prior = zero(NC * 2, wp.vec4)
        proto = quadrature(d)
        self.qn = len(proto[0])
        self.ids, self.weights, self.skin_index, self.off, self.order, self.refnormal = (
            wp.array(x, dtype=t, device=self.device)
            for x, t in zip(proto, (wp.vec4i, wp.vec4, int, int, int, wp.vec3))
        )
        self.unfold = zero(2, float)
        self.free = np.zeros(2, "f4")
        self.unloaded = wp.array(d["relax"], dtype=wp.vec3, device=self.device)
        self.seated = wp.clone(self.g_skin)
        self.correction = zero(self.qn, wp.vec3)
        self.load = zero(self.qn, float)
        self.actor = zero(self.qn, int)
        self.breath = zero(1, float)
        self.excursion = 0.0
        self.traction = zero(LOCAL**2, float)
        self.footprint = traction_map(d["bottom"])
        self.roots = wp.clone(self.g_bottom)
        self.neutral = wp.clone(self.g_height)
        self.dyn, self.dv, self.next, self.press = (zero((LOCAL, LOCAL), float) for _ in range(4))
        self.attachment = d["bottom"].copy()
        self.shrink = zero((LOCAL, LOCAL), float)
        self.wall_set = zero(NU * NV, float)
        self.bed_offset = np.zeros((LOCAL, LOCAL), "f4")
        self.plate_revision = 0
        self.floor_map = np.zeros((LOCAL, LOCAL, 2), "f4")
        self.pale = np.zeros(NU * NV, "f4")
        self.counts = [0] * 3
        self.overlap = [0.0] * 3
        self.wall_depth = 0.0
        self.floor_sink = 0.0
        # Record transfers once. A single stream fence below protects all
        # CPU consumers, including scoring when no RGB frame is requested.
        self.solid_host = Readback(
            self.X, self.end, self.surface, self.extruded, self.normal, self.status, self.det,
            self.hit, self.blocked, self.guard, self.roots, self.fracture, self.severed, self.teeth,
            self.depth, self.dyn, self.press, self.blanch, self.layers, self.sink, self.load, self.actor,
            self.cross, self.shear_depth, self.bend,
        )
        self.fluid_host = Readback(self.fluids, self.vel, self.ties, self.film, self.wave, self.wet)
        with wp.ScopedCapture(device=self.device) as capture:
            self._graph()
            self.solid_host.capture()
        self.graph = capture.graph
        with wp.ScopedCapture(device=self.device) as liquid:
            self._gravity()
            self.fluid_host.capture()
        self.flow_graph = liquid.graph
        self._surface(False)
        self.normals = self.normal.numpy()
        self.strain = 0.0
        self.loss = 0.0
        self._metrics()

    def _launch(self, kernel, n, *args):
        wp.launch(kernel, n, inputs=list(args), device=self.device)

    def _surface(self, adapt=True):
        self._launch(k.sample, NU * NV, self.X, self.g_x, self.g_ids, self.g_w, self.seated, self.surface)
        self._launch(k.normals, NU * NV, self.surface, self.normal)
        self._launch(k.sample, self.nf, self.X, self.g_x, self.g_gi, self.g_gw, self.g_top, self.end)
        self._launch(c.pressure, NU * NV, self.g_w, self.g_ids, self.compression, self.blanch)
        if adapt:
            self._launch(
                c.serosa,
                NU * NV,
                self.surface,
                self.normal,
                self.caps,
                self.under,
                self.sink,
                self.blanch,
                self.after,
            )
            self._launch(
                m.bite, NU * NV, self.under, self.leaves, self.profiles, self.raw, self.teeth, self.crest
            )
            self._launch(
                m.tooth_drag, NU * NV, self.under, self.leaves, self.raw, self.teeth, self.crest,
                self.holes, self.wet, self.anchor, self.tangent, self.shear_depth,
            )
            self._launch(
                m.recover, NU * NV, self.under, self.raw, self.crest, self.memory, self.creep, self.layers,
                self.blanch, self.surface, self.depth
            )
            self._launch(m.drape, NU * NV, self.surface, self.tangent, self.teeth, self.holes, self.under)
            wp.copy(self.surface, self.under)
            self._launch(k.normals, NU * NV, self.surface, self.normal)
            self._launch(
                m.extrusion, NU * NV, self.surface, self.normal, self.depth, self.crest,
                self.teeth, self.leaves, self.profiles, self.extruded, self.under
            )
            wp.copy(self.surface, self.under)
            self._launch(k.normals, NU * NV, self.surface, self.normal)
        self._launch(k.volume, self.nt, self.X, self.g_t, self.g_vol, self.det)

    def _graph(self):
        self._launch(k.pierce, (NU - 1) * (NV - 1), self.surface, self.probe, self.hit, self.removed)
        self._launch(c.relax_skin, NU * NV, self.g_skin, self.unloaded, self.unfold, self.seated)
        self._launch(
            c.recoil,
            (LOCAL, LOCAL),
            self.neutral,
            self.traction,
            self.caps,
            self.dyn,
            self.dv,
            self.next,
            self.press,
            self.breath,
        )
        self._launch(
            c.apply_floor, (LOCAL, LOCAL), self.g_height, self.neutral, self.dyn, self.next, self.shrink
        )
        self._launch(c.attach, self.nf, self.g_bottom, self.g_height, self.roots)
        wp.copy(self.front, self.status)
        for step in range(SUB):
            # Irreversible state only sees the last accepted configuration.
            self._launch(
                m.fracture_step,
                self.nf,
                self.X,
                self.g_x,
                self.g_gi,
                self.g_gw,
                self.g_top,
                self.roots,
                self.g_rest,
                self.status,
                self.probe,
                int(step == 0),
                self.bonds,
                self.front,
                self.fracture,
                self.severed,
                self.captured,
                self.bend,
                self.exposed,
            )
            self._launch(
                m.shear, len(self.fabric), self.X, self.g_x, self.g_gi, self.g_gw,
                self.g_top, self.roots, self.status, self.probe, int(step == 0), self.weave, self.cross,
                self.bend, self.caught_cross, self.exposed,
            )
            self._launch(k.predict, self.n, self.X, self.old, self.v, self.drive, 3.0)
            for it in range(ITER):
                self._launch(
                    k.project,
                    self.nt,
                    self.X,
                    self.g_t,
                    self.g_B,
                    self.alpha,
                    self.lam,
                    self.delta,
                    int(it == 0),
                )
                self._launch(
                    m.links,
                    self.nf,
                    self.X,
                    self.g_x,
                    self.g_gi,
                    self.g_gw,
                    self.g_top,
                    self.roots,
                    self.g_rest,
                    self.status,
                    self.delta,
                    4 * self.nt,
                    self.bonds,
                    self.fracture,
                    self.weave,
                    self.cross,
                    self.bend,
                )
                self._launch(
                    k.combine,
                    self.n,
                    self.X,
                    self.g_offsets,
                    self.g_gather,
                    self.g_degree,
                    self.delta,
                    self.held,
                    self.a,
                    self.b,
                    self.g_height,
                    (step + 1) / SUB,
                )
            self._launch(
                c.contact,
                self.qn,
                self.X,
                self.g_x,
                self.ids,
                self.weights,
                self.seated,
                self.skin_index,
                self.refnormal,
                self.held,
                self.prior,
                self.caps,
                self.v,
                (step + 1) / SUB,
                self.correction,
                self.load,
                self.actor,
                self.holes,
                self.teeth,
                self.tangent,
            )
            self._launch(
                c.transfer,
                self.n,
                self.X,
                self.old,
                self.weights,
                self.off,
                self.order,
                self.correction,
                self.compression,
                self.g_height,
                self.held,
            )
            self._launch(
                m.cavity_gradient, self.ninner, self.X, self.inside, self.fan_offset,
                self.fan_edges, self.grad, self.terms,
            )
            self._launch(m.partial_sum, len(self.sums), self.terms, self.sums)
            self._launch(m.enclose, self.ninner, self.X, self.inside, self.grad, self.sums, self.goal)
            self._launch(m.protect, self.nt, self.X, self.g_t, self.g_vol, self.delta, self.guard, step)
            self._launch(
                m.heal,
                self.n,
                self.X,
                self.g_offsets,
                self.g_gather,
                self.g_degree,
                self.delta,
                self.guard,
                step,
            )
            self._launch(k.admissible, self.nt, self.X, self.g_t, self.g_vol, self.blocked, step)
            self._launch(k.velocity, self.n, self.X, self.old, self.v, self.blocked, step)
        self._surface()

    def update_wound(self):
        w = self.wound
        w.update(self.skin, self.normals, self.coating, self.p, self.data)
        if self.rim_revision != w.revision:
            self.removed.assign(w.removed.astype("i4"))
            missing = (w.level.reshape(NU, NV)[:, :-1] < 0).ravel()
            self.holes.assign(missing.astype("i4"))
            # A fresh cut through an old liquid neck releases the group
            # without removing or re-emitting its airborne mass.
            attached = np.flatnonzero(self.links)
            lost = w.level[self.links[attached] - 1] < 0
            self.links[attached[lost]] = 0
            # A second cut can remove already wet material. Transfer that
            # film to the closest surviving lip before the next runoff pass.
            wet = np.flatnonzero(missing & (self.runoff > 0.0))
            if len(wet):
                from scipy.spatial import cKDTree

                points = self.skin.reshape(NU, NV, 3)[:, :-1].reshape(-1, 3)
                live = np.flatnonzero(~missing)
                nearest = cKDTree(points[live]).query(points[wet])[1]
                np.add.at(self.runoff, live[nearest], self.runoff[wet])
                self.runoff[wet] = 0
                self.changed = True
            self.rim = wp.empty(len(w.xyz), dtype=wp.vec3, device=self.device)
            self.rim_faces = wp.array(w.contact, dtype=wp.vec4i, device=self.device)
            self.rim_revision = w.revision
        self.rim.assign(w.xyz)

    def _gravity(self):
        self._launch(m.runoff, NU * (NV - 1), self.wet, self.g_area, self.surface, self.holes, self.next_wet)
        self._launch(m.runoff, NU * (NV - 1), self.next_wet, self.g_area, self.surface, self.holes, self.wet)
        self._launch(m.cohere, DROPS, self.fluids, self.vel, self.impulse)
        self._launch(m.neck, DROPS, self.fluids, self.vel, self.impulse, self.ties, self.surface)
        self._launch(m.land, DROPS, self.fluids, self.vel, self.g_height, self.rain, self.impulse)
        self._launch(m.ripple, (LOCAL, LOCAL), self.rain, self.film, self.wave, self.next_wave)
        wp.copy(self.wave, self.next_wave)
        self._launch(m.deposit, (LOCAL, LOCAL), self.rain, self.film)
        self._bed_flow()

    def _bed_flow(self):
        self._launch(m.transport, (LOCAL, LOCAL), self.film, self.g_height, self.temp)
        self._launch(m.transport, (LOCAL, LOCAL), self.temp, self.g_height, self.film)

    def grasp(self, i, pose, opening):
        self.hold[self.hold == i + 1] = 0
        self.slip[i] = False
        if opening > 0.105:
            return
        pick = bite.patch(self.skin, self.p, (self.hold == 0) & self.data["exterior"],
                          pose, opening, self.codes[i])
        rel = pose.to_local(self.p)
        self.hold[pick] = i + 1
        self.prev[pick] = self.p[pick]
        self.offsets[pick] = rel[pick]

    def _metrics(self):
        self.lumen.actual = volume(self.p, self.data["inner"])
        if not np.isfinite(self.lumen.actual) or self.lumen.actual <= 0:
            raise RuntimeError("Invalid enclosed volume")
        active = self.mask == 0
        self.elastic = np.linalg.norm(self.edge - self.attachment, axis=1) / self.data["rest"] - 1.0
        self.strain = float(np.median(self.elastic[active])) if active.any() else 0.0
        self.coupling.evaluate(self)
        self.loss = float(self.data["vol"] @ (self.ratio - 1.0) / self.data["vol"].sum())
        if not np.isfinite(self.ratio).all() or self.ratio.min() <= 0 or not np.isfinite(self.p).all():
            raise RuntimeError("Invalid material state")

    def advance(self, poses, previous, mode, opening, jaws):
        caps = probes(poses, jaws, self.codes)
        released = np.array([not np.any(self.hold[: NS * 3]), not np.any(self.hold[-NS * 3 :])], dtype="f4")
        self.free += np.where(released > self.free, 0.145, 0.36) * (released - self.free)
        self.unfold.assign(self.free)
        self.caps.assign(caps)
        self.prior.assign(caps if self.last_caps is None else self.last_caps)
        self.last_caps = caps
        self.frame += 1
        self.excursion = respiration(self.frame)
        self.breath.fill_(self.excursion)
        # One tick partitioned coupling. A severed attachment ceases to pull.
        load = np.maximum(self.elastic, 0.0) * (self.mask == 0)
        self.traction.assign(self.footprint @ load)
        group = [bite.frames(poses[i], jaws[i], self.codes[i]) for i in (0, 2)]
        self.leaves.assign(np.concatenate(group).reshape(16, 3))
        targets = self.prev.copy()
        for i in (0, 2):
            idx = np.flatnonzero(self.hold == i + 1)
            if len(idx):
                local = self.offsets[idx].copy()
                squeeze = np.clip((0.11 - jaws[i]) / 0.08, 0.0, 1.0)
                # Finite tooth engagement from the previous resolved surface
                # modulates the next incremental volumetric grasp target.
                local[:, 0] *= 1.0 - squeeze * (0.032 + 0.094 * self.jaw_load[i // 2])
                targets[idx] = local @ poses[i].basis.T + poses[i].tip
        self.coupling.evaluate(self)
        self.exposed.assign(self.coupling.ready.astype("i4"))
        self.drive.assign(self.coupling.forces(self, targets))
        t = poses[1]
        self.tool[:3] = previous, t.tip, t.yaw + t.basis @ shears.PIN
        self.tool[3:6] = t.basis.T
        self.tool[6] = mode, opening, jaws[1]
        if self.codes[1] == "179":
            tips = shears.tips(t, jaws[1])
            self.tool[shears.TIPS:] = np.vstack((self.last_tips if self.last_tips is not None else tips, tips))
            self.last_tips = tips
            self.tool[7] = shears.front(opening), shears.front(jaws[1]), 1.0
        self.probe.assign(self.tool)
        self.held.assign(self.hold)
        self.a.assign(self.prev)
        self.b.assign(targets)
        self.hit.fill_(NU * NV)
        if self.rim_revision:
            self._launch(k.pierce_rim, self.wound.solid, self.rim, self.rim_faces, self.probe, self.hit)
        self.blocked.zero_()
        self.guard.zero_()
        if self.drops[:, 3].max() > 0:
            self.fluids.assign(self.drops)
            self.vel.assign(self.speed)
            self.ties.assign(self.links)
        if self.changed:
            self.wet.assign(self.runoff)
            self.changed = False
        wp.capture_launch(self.graph)
        flowing = bool(self.sent.any())
        if flowing:
            wp.capture_launch(self.flow_graph)
        wp.synchronize_stream(wp.get_stream(self.device))
        solid, fluid = self.solid_host, self.fluid_host
        self.p = solid[self.X]
        self.edge = solid[self.end]
        # Shutter history outlives this tick, unlike the other host views.
        self.skin = solid[self.surface].copy()
        self.rise = solid[self.extruded]
        self.normals = solid[self.normal]
        self.mask = solid[self.status]
        self.ratio = solid[self.det]
        self.impact = int(solid[self.hit][0])
        self.limited += int(np.count_nonzero(solid[self.blocked]))
        self.projected += int(np.count_nonzero(solid[self.guard]))
        if flowing:
            self.drops = fluid[self.fluids]
            self.speed = fluid[self.vel]
            self.links = fluid[self.ties]
            self.links[self.drops[:, 3] <= 0] = 0
            self.pools = fluid[self.film]
            self.ripples = fluid[self.wave]
        self.attachment = solid[self.roots]
        self.cracks = solid[self.fracture]
        self.lateral = solid[self.cross]
        self.pinched = solid[self.bend]
        self.breaks = solid[self.severed]
        if self.sent[1]:
            self.runoff = fluid[self.wet]
        actor = self.jaw_contact = solid[self.teeth]
        marks = solid[self.depth]
        self.hit_counts = np.bincount(actor, minlength=5)[1:].tolist()
        self.mark = float(marks.max())
        mid = (NU // 2) * NV
        self.marks = [float(marks[:mid].max()), float(marks[mid:].max())]
        self.jaw_load = []
        for side in (0, 1):
            arm = 2 * side
            patch = np.flatnonzero((actor > arm) & (actor <= arm + 2))
            self.tooth_shear[side] = float(solid[self.shear_depth][patch].max(initial=0.0))
            index = int(patch[np.argmax(marks[patch])]) if patch.size else None
            self.crush_site[side] = index
            self.jaw_load.append(float(marks[index] / 1.48) if index is not None else 0.0)
            lost = min(self.hit_counts[arm : arm + 2]) < 3
            grip = self.hold == arm + 1
            self.missing[side] = self.missing[side] + 1 if lost and np.any(grip) else 0
            # Two grace samples avoid chatter at a tooth shoulder. A sustained
            # loss of either surface ends the load path on a committed tick.
            if self.missing[side] >= 3:
                self.hold[grip] = 0
                if not self.slip[arm]:
                    self.warnings += 1
                self.slip[arm] = True
        self.floor_map[:, :, 0] = solid[self.dyn] - self.bed_offset
        self.floor_map[:, :, 1] = solid[self.press]
        self.floor_sink = max(0.0, float(-self.floor_map[:, :, 0].min()))
        self.pale = solid[self.blanch]
        self.coating = solid[self.layers]
        self.indent = float(solid[self.sink].max())
        gap = solid[self.load]
        arms = solid[self.actor]
        self.counts = [int(np.count_nonzero(arms == i)) for i in range(3)]
        self.overlap = [float(gap[arms == i].max(initial=0.0)) for i in range(3)]
        self.wall_depth = 0.0
        if self.counts[1] or self.impact < NU * NV:
            # Closest surface orientation disambiguates a light brush from
            # a passive puncture. A powered edge still damages on contact.
            diff = self.skin - t.tip.astype("f4")
            j = int(np.argmin(np.einsum("ij,ij->i", diff, diff)))
            self.wall_depth = float(np.dot(diff[j], self.normals[j]))
            if self.wound.level[j] < 0 and self.impact >= NU * NV:
                # The passive depth fallback must not put the missing wall back.
                self.wall_depth = 0.0
        self.prev = targets
        for i in (0, 2):
            idx = np.flatnonzero(self.hold == i + 1)
            if len(idx):
                error = self.p[idx] - targets[idx]
                pull = np.linalg.norm(error, axis=1)
                # Once friction saturates, slide along the jaw and release a
                # lost bite. The slip state survives until an explicit regrasp.
                sliding = pull > 0.59
                if sliding.any():
                    if not self.slip[i]:
                        self.warnings += 1
                    self.slip[i] = True
                    chosen = idx[sliding]
                    move = 0.36 * error[sliding]
                    self.offsets[chosen] += move @ poses[i].basis
                    self.prev[chosen] += move
                    local = self.offsets[chosen]
                    lost = (
                        (local[:, 1] > 0.95)
                        | (local[:, 1] < -6.75)
                        | (abs(local[:, 2]) > 2.75)
                        | (pull[sliding] > 1.8)
                    )
                    self.hold[chosen[lost]] = 0
        self._metrics()

    def drain(self):
        deficit = self.lumen.target - self.lumen.actual
        packets = self.lumen.advance(self.wound.areas, deficit, self.jaw_load, max(self.overlap))
        if packets:
            # The captured XPBD graph reads the new rest shapes next tick.
            self.g_B.assign(self.lumen.inverse.astype("f4"))
            self.goal.fill_(self.lumen.target)
        return packets

    def coat(self, index, count):
        row, col = divmod(int(index), NV)
        self.runoff[row * (NV - 1) + col % (NV - 1)] += count * BILE
        self.sent[1] += count
        self.changed = True

    def update_sheen(self):
        # Include new lip deposits and excised patches in this tick's
        # material transfer and image, with the periodic seam restored.
        self.sheen[:, :-1] = (self.runoff / self.area).reshape(NU, NV - 1)
        self.sheen[:, -1] = self.sheen[:, 0]

    def emit(self, point, kind, vel, anchor=None):
        n = len(vel)
        self.sent[int(kind == 2)] += n
        ix = (self.ptr + np.arange(n)) % DROPS
        self.links[ix] = int(anchor) + 1 if anchor is not None and kind == 2 else 0
        self.drops[ix, :3] = point
        self.drops[ix, 3] = 54
        self.speed[ix, :3] = vel
        self.speed[ix, 3] = kind
        self.ptr = (self.ptr + n) % DROPS
