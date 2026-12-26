"""M1 headlight, shadow and optical pass with live geometry and wet atlases."""

from functools import lru_cache
import numpy as np
import moderngl as gl
from . import camera as base
from .structures import build
from .mesh import xyz, FILM, FIBER, CLIP
from .hardware import transforms
from .materials import capsule, coat, tools
from . import plate
from .micro import tissue_maps
from . import HERE
from .optics import Optics
from .contact import LOCAL
from .tissue import NU, NV, BUNDLES, ROWS, template
from .vessels import SIZE
from .reaction import MAX_BUBBLES
from .membrane import LAYERS, SEGMENTS
from .solver import DROPS
from .wound import triangles


def fascicles():
    """Lateral draw towards irregular bundle centres, in local millimetres."""
    rng = np.random.default_rng(51208)
    delta = np.zeros((BUNDLES, ROWS), dtype="f4")
    for row in range(ROWS):
        i = 0
        while i < BUNDLES:
            j = min(BUNDLES, i + int(rng.integers(4, 18)))
            axis = i + (j - i - 1) * rng.uniform(0.23, 0.77)
            delta[i:j, row] = (axis - np.arange(i, j)) * rng.uniform(0.12, 0.22)
            i = j
    return delta.ravel()


def add_bridges(m):
    d = template()
    rng = np.random.default_rng(87623)
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial import cKDTree

    draw = fascicles()
    # A fixed collagen fraction per neighbourhood gives thinner strands
    # where more insertions share the same area in the reference material.
    middle = 0.45 * d["bottom"] + 0.55 * d["top"]
    spacing = cKDTree(middle).query(middle, k=[40])[0].ravel()
    gauge = np.clip((spacing / 0.87) ** 1.86, 0.31, 1.17)
    # A sheet spans several filaments. Interpolate across the fans so a
    # step at a cluster boundary cannot fold an entire quad back on itself.
    broad = gaussian_filter1d(draw.reshape(BUNDLES, ROWS), 1.65, axis=0, mode="nearest").ravel()
    # Independent strips meet at the measured intersection. Paired web cells
    # carry their neighbour ID so a live-to-cut triangle cannot cross a gap.
    for row in (-1, *LAYERS):
        film = row >= 0
        select = np.arange(max(row, 0), len(d["top"]), ROWS if film else 1)
        n = len(select)
        w = np.linspace(0, 0.5, SEGMENTS + 1)
        t = np.broadcast_to(np.r_[w, np.maximum(0.50001, 1.0 - w)], (n, 2, 20))
        f = select[:, None, None] + 2.0
        u = np.broadcast_to((select[:, None, None] // ROWS) / (BUNDLES - 1.0), t.shape)
        ids = np.arange(n * 40).reshape(n, 2, 20)
        roots = d["bottom"][select, None, None]
        color = rng.uniform(-0.84, 0.84, (n, 1, 1))
        if film:
            # A continuous, translucent web, with masked cells at cut boundaries.
            t = t[:, 0:1]
            u = u[:, 0:1]
            ids = np.arange(n * 20).reshape(n, 1, 20)
            width = 0.0
            x = ids[:-1, 0]
            y = ids[1:, 0]
            strength = 0.42 + 0.16 * np.sin(u * 32.0 + row) + 0.102 * np.cos(u * 19.0 + t * 2.0 + row * 0.7)
        else:
            width = (
                rng.lognormal(-3.96, 0.73, (n, 1, 1)).clip(0.006, 0.096)
                * np.array([-1.0, 1.0])[None, :, None]
            )
            width = width * (0.91 + 0.34 * np.cos(6.28 * t))
            x = ids[:, 0]
            y = ids[:, 1]
            strength = rng.uniform(0.024, 0.149, (n, 1, 1)) * (
                0.71 + 0.29 * np.sin(31.0 * u) + 0.25 * np.sin(91.0 * u + t)
            )
        a, b, c, e = x[:, :-1], y[:, :-1], y[:, 1:], x[:, 1:]
        faces = np.stack([a, b, c, a, c, e], -1)
        faces = np.delete(faces, 9, axis=1).reshape(-1, 3)
        offset = broad if film else draw
        norm = xyz(color, np.broadcast_to(offset[select, None, None], t.shape), width)
        alpha = strength * gauge[select, None, None] * np.minimum(1.0, 0.21 + 7.0 * np.minimum(t, 1 - t))
        pts = np.broadcast_to(roots, norm.shape)
        tex = xyz(u, t)
        if film:

            def pair(x):
                return np.concatenate([x[:-1], x[1:]], axis=1)

            idx = np.arange((n - 1) * 40).reshape(n - 1, 2, 20)
            a, b = idx[:, 0, :-1], idx[:, 1, :-1]
            faces = np.delete(np.stack([a, b, b + 1, a, b + 1, a + 1], -1), 9, axis=1).reshape(-1, 3)
            m.add(
                pair(pts), pair(norm), pair(tex), FILM, pair(f)[:, ::-1], pair(f), pair(alpha), faces=faces
            )
        else:
            m.add(pts, norm, tex, FIBER, 0.91, f, alpha, faces=faces)
            # Thin oblique ties precede the mutable sheet index range. The
            # second anchor is carried in the normal attribute of each strip.
            count = n - ROWS
            ids = np.arange(count * 14).reshape(count, 2, 7)
            a, b = ids[:, 0, :-1], ids[:, 1, :-1]
            faces = np.stack([a, b, b + 1, a, b + 1, a + 1], -1).reshape(-1, 3)
            tex = xyz(np.array([-1, 1])[None, :, None], np.broadcast_to(np.linspace(0, 1, 7), ids.shape))
            shape = ids.shape + (3,)
            opacity = np.random.default_rng(165).uniform(0.045, 0.19, (count, 1, 1))
            m.add(
                np.broadcast_to(roots[:-ROWS], shape), np.broadcast_to(roots[ROWS:], shape),
                tex, FIBER, -1.0, f[:-ROWS], opacity, faces=faces,
            )


@lru_cache(maxsize=1)
def anatomy():
    solid, film = build()
    add_bridges(film)
    # Metal clips need this frame's incident tissue field, just like the
    # instruments. Drawing them in the tissue pass sampled a stale reflection.
    vertices, idx = solid.arrays()
    clip = vertices[idx[:, 0], 8] == CLIP
    used, remap = np.unique(idx[clip], return_inverse=True)
    clips = vertices[used], remap.reshape(-1, 3).astype("u4")
    return (vertices, idx[~clip]), film.arrays(), clips


class CutSheets:
    """Keep static triangles and update only the live sheet element buffer."""

    def __init__(self, vao, buffer, indices):
        self.vao, self.buffer = vao, buffer
        self.count = int(indices.size)
        self.revision = 0
        n = len(LAYERS) * (BUNDLES - 1) * 2 * SEGMENTS * 2
        self.prefix = indices[:-n].nbytes
        self.sheets = indices[-n:]
        assert self.sheets.shape == (n, 3)

    def update(self, state):
        if self.revision == state.revision:
            return
        keep = self.sheets[state.faces.ravel()]
        if keep.size:
            self.buffer.write(keep, offset=self.prefix)
        self.count = self.prefix // 4 + keep.size
        self.revision = state.revision

    def render(self):
        self.vao.render(vertices=self.count)


class Blend:
    def __init__(self, scene, veil):
        self.scene = scene
        self.veil = veil

    def render(self):
        self.veil.render()
        if self.scene.liquid_count:
            self.scene.fluid_pass()
        if self.scene.instances > self.scene.liquid_count:
            self.scene.mist.render(gl.TRIANGLE_STRIP, vertices=4, instances=self.scene.instances)


class Live(Optics, base.Scene):
    def __init__(self, ctx, dock, *, fast=False):
        self.codes = dock.codes
        self.fast = fast
        self.lamp_offset = (5.4, 5.9)
        self.resources = []
        self.instances = 0
        self.ctx = ctx
        self.assets = {}
        self.targets = []
        self.maps = []
        self.sun = ctx.depth_texture((1024, 1024) if fast else (2048, 2048))
        self.sun.repeat_x = self.sun.repeat_y = False
        self.shadow = ctx.framebuffer(depth_attachment=self.sun)
        self.blit = ctx.program(vertex_shader=base.TRIANGLE, fragment_shader=base.BLIT_FRAG)
        self.display = ctx.vertex_array(self.blit, [])
        self.blit["monitor"].value = 6
        self.lens = ctx.program(
            vertex_shader=base.TRIANGLE, fragment_shader=(HERE / "lens.frag").read_text()
        )
        self.quad = ctx.vertex_array(self.lens, [])
        self.lens["hdr"].value = 4
        self.lens["zbuf"].value = 5
        for img in tissue_maps():
            tex = ctx.texture(img.shape[:2], 4, img)
            tex.build_mipmaps()
            tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
            tex.anisotropy = 2.0
            self.maps.append(tex)
        self.micro = self.keep(self.maps.pop())
        self.load("live")
        self.optics()

    def keep(self, resource):
        self.resources.append(resource)
        return resource

    def scope_fragment(self):
        src = (HERE / "scope.frag").read_text(encoding="utf8")
        src = src.replace(
            "uniform vec3 eye, lamp;", "uniform vec3 eye, lamp;\nuniform sampler2D wall_wet, bed_wet;"
        )
        src = src.replace("    // INSERT_STAIN", (HERE / "stain.glsl").read_text(encoding="utf8"))
        return src

    def load(self, mode, hook=False):
        vert = (HERE / "live.vert").read_text(encoding="utf8")
        src = self.scope_fragment()
        ctx = self.ctx
        self.pg = ctx.program(vertex_shader=vert, fragment_shader=src)
        self.pg["quick"].value = self.fast
        self.depthpg = ctx.program(
            vertex_shader=vert.replace("#version 330", "#version 330\n#define SHADOW"),
            fragment_shader="#version 330\nvoid main(){}",
        )
        for i, name in enumerate(("pattern", "capillary", "slopes", "shadow_map")):
            self.pg[name].value = i
        self.pg["micro"].value = 15
        img = coat()
        self.coating = self.keep(ctx.texture(img.shape[:2], 4, img))
        self.coating.build_mipmaps()
        self.coating.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        self.pg["collagen"].value = 16
        self.pg["residue"].value = 17
        chart = capsule()
        self.capsule = self.keep(ctx.texture(chart.shape[1::-1], 4, chart))
        self.capsule.repeat_x = self.capsule.repeat_y = False
        self.capsule.build_mipmaps()
        self.capsule.anisotropy = 2.0
        self.pg["capsule"].value = 19
        self.plate = self.keep(ctx.texture(plate.SIZE, 4, dtype="f4"))
        self.plate.repeat_x = self.plate.repeat_y = False
        details = plate.stroma()
        self.stroma = self.keep(ctx.texture(details.shape[1::-1], 4, details))
        self.stroma.repeat_x = self.stroma.repeat_y = False
        self.stroma.build_mipmaps()
        self.stroma.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        self.pg["stroma"].value = 24
        self.last_plate = None
        for pg in (self.pg, self.depthpg):
            if "insertion" in pg:
                pg["insertion"].value = 20
                pg["bounds"].value = (*plate.ORIGIN, *plate.EXTENT)
        self.steel = self.keep(ctx.texture((96, 48 * 16), 4, bytes(96 * 48 * 16 * 16), dtype="f4"))
        self.steel.repeat_x = self.steel.repeat_y = False
        self.prior_stains = np.zeros(16, bool)
        self.bed_channels = np.zeros((LOCAL, LOCAL, 4), "f4")
        self.wall_channels = np.zeros((NU, NV, 4), "f4")
        self.wall_channels[:, :, 1] = template()["lipid"]
        self.crack = self.keep(ctx.texture((BUNDLES * ROWS, 5), 4, dtype="f4"))
        self.fibres = np.zeros((5, BUNDLES * ROWS, 4), "f4")
        self.fibres[3, :, 0] = fascicles()
        self.fibres[3, :, 1] = np.random.default_rng(87623).uniform(-0.84, 0.84, BUNDLES * ROWS)
        self.coating_state = self.keep(ctx.texture((NV, NU), 4, dtype="f4"))
        self.pg["layers"].value = 18
        self.prior_wall = self.keep(ctx.texture((NV, NU), 4, dtype="f4"))
        self.prior_bed = self.keep(ctx.texture((LOCAL, LOCAL), 1, dtype="f4"))
        self.prior_bed.repeat_x = self.prior_bed.repeat_y = False
        self.wall_motion = np.zeros((NU * NV, 4), dtype="f4")
        self.pg["prior_wall"].value = 22
        self.pg["prior_bed"].value = 23
        self.flow_bed = self.keep(ctx.texture((LOCAL, LOCAL), 4, dtype="f4"))
        self.free_surface = np.zeros((LOCAL, LOCAL, 4), "f4")
        self.flow_sac = self.keep(ctx.texture((NV, NU), 1, dtype="f4"))
        for tex in (self.flow_sac, self.flow_bed):
            tex.repeat_x = tex.repeat_y = False
        self.pg["fracture"].value = 6
        self.pg["sac_layer"].value = 4
        self.pg["liver_layer"].value = 5
        self.floor = self.keep(ctx.texture((LOCAL, LOCAL), 4, dtype="f4"))
        self.blanch = self.keep(ctx.texture((NV, NU), 4, dtype="f4"))
        self.floor.repeat_x = self.floor.repeat_y = self.blanch.repeat_x = self.blanch.repeat_y = False
        for pg in (self.pg, self.depthpg):
            if "bed_state" in pg:
                pg["bed_state"].value = 13
            if "wall_state" in pg:
                pg["wall_state"].value = 14
        shapes = ((NV, NU), (NV, NU), (BUNDLES * ROWS, 1), (SIZE, SIZE), (SIZE, SIZE))
        self.dynamic = []
        for i, name in enumerate(("wall_pos", "wall_n", "strands", "bed_wet", "wall_wet")):
            tex = self.keep(ctx.texture(shapes[i], 3 if i < 2 else 4, dtype="f4" if i < 3 else "f1"))
            tex.repeat_x = False
            tex.repeat_y = name == "wall_wet"
            self.dynamic.append(tex)
            for pg in (self.pg, self.depthpg):
                if name in pg:
                    pg[name].value = 7 + i

        def batch(pair, sheets=False, wall=False):
            if pair is None:
                return None
            vertices, idx = pair
            buf = self.keep(ctx.buffer(vertices))
            ids = self.keep(ctx.buffer(idx))
            if wall:
                # Only the wall prefix of the opaque element buffer changes.
                self.wall_ids = ids
                self.wall_faces = idx[: len(triangles())]
                self.wall_material = vertices[: NU * NV, 9:11]
                if not np.array_equal(self.wall_faces, triangles()):
                    raise ValueError("Wall topology differs from contact chart")
            arrays = [
                self.keep(
                    ctx.vertex_array(
                        pg,
                        [(buf, "3f 3f 2f 4f", "in_pos", "in_n", "in_uv", "in_mat")],
                        ids,
                        skip_errors=True,
                    )
                )
                for pg in (self.pg, self.depthpg)
            ]
            if sheets:
                arrays[0] = CutSheets(arrays[0], ids, idx)
            return arrays

        solid, film, clips = anatomy()
        self.clips = batch(clips)
        self.solid, self.film = batch(solid, wall=True), batch(film, True)
        self.rim_revision = self.rim_count = 0
        self.rim_vbo = self.keep(ctx.buffer(reserve=48, dynamic=True))
        self.rim_ibo = self.keep(ctx.buffer(reserve=12, dynamic=True))
        self.rim_pass = [
            self.keep(ctx.vertex_array(
                pg, [(self.rim_vbo, "3f 3f 2f 4f", "in_pos", "in_n", "in_uv", "in_mat")],
                self.rim_ibo, skip_errors=True,
            ))
            for pg in (self.pg, self.depthpg)
        ]
        self.arms, self.cover = map(batch, tools(self.codes))
        self.film[0] = Blend(self, self.film[0])
        self.mpg = self.keep(
            ctx.program(
                vertex_shader=(HERE / "effects.vert").read_text(),
                fragment_shader=(HERE / "effects.frag").read_text(),
            )
        )
        self.mbuf = self.keep(ctx.buffer(reserve=(2 * DROPS + MAX_BUBBLES + 64) * 36, dynamic=True))
        self.mist = self.keep(
            ctx.vertex_array(
                self.mpg, [(self.mbuf, "3f 1f 1f 1f 12x /i", "center", "radius", "kind", "age")]
            )
        )
        self.mpg["grain"].value = 0
        self.deposit = self.keep(
            ctx.program(
                vertex_shader=(HERE / "liquid.vert").read_text(),
                fragment_shader=(HERE / "thickness.frag").read_text(),
            )
        )
        self.deposit["scene_z"].value = 5
        self.cloud = self.keep(
            ctx.vertex_array(
                self.deposit,
                [(self.mbuf, "3f 1f 1f 1f 3f /i", "center", "radius", "kind", "bridge", "velocity")],
            )
        )
        self.mix = self.keep(
            ctx.program(vertex_shader=base.TRIANGLE, fragment_shader=(HERE / "liquid.frag").read_text())
        )
        self.mix["thickness"].value = 12
        self.flow = self.keep(ctx.vertex_array(self.mix, []))
        self.mode = "live"
        self.history = np.zeros((BUNDLES * ROWS, 4), "f4")

    def resize(self, size, ss=1):
        self.ctx.screen.use()
        super().resize(size, ss)
        self.puddle = self.ctx.texture(size, 4, dtype="f2")
        self.puddle.repeat_x = self.puddle.repeat_y = False
        self.splat = self.ctx.framebuffer([self.puddle])
        self.targets.extend([self.splat, self.puddle])
        self.deposit["viewport"].value = size
        self.resize_optics()

    def fluid_pass(self):
        # Accumulate depth-tested thickness before shading the connected film.
        ctx = self.ctx
        self.splat.use()
        self.splat.clear(0, 0, 0, 0)
        self.z.use(5)
        ctx.enable_only(gl.BLEND)
        ctx.blend_func = gl.ONE, gl.ONE
        self.cloud.render(gl.TRIANGLE_STRIP, vertices=4, instances=self.liquid_count)
        self.raw.use()
        self.puddle.use(12)
        self.reflection.use(0)
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE_MINUS_SRC_ALPHA
        self.flow.render(vertices=3)
        self.maps[0].use(0)
        ctx.enable(gl.DEPTH_TEST)

    def update_rim(self, wound):
        if self.rim_revision != wound.revision:
            idx = self.wall_faces.copy()
            idx[wound.removed] = 0
            self.wall_ids.write(idx)
            self.rim_count = wound.faces.size
            self.rim_ibo.orphan(size=wound.faces.nbytes)
            self.rim_ibo.write(wound.faces)
            self.rim_data = np.empty((len(wound.xyz), 12), "f4")
            self.rim_vbo.orphan(size=self.rim_data.nbytes)
            self.rim_data[:, 6:8] = wound.uv[wound.source]
            self.rim_data[:, 8] = 19
            self.rim_data[:, 9:11] = wound.mix(self.wall_material)[wound.source]
            self.rim_data[:, 11] = wound.band
            self.rim_revision = wound.revision
        self.rim_data[:, :3] = wound.xyz
        self.rim_data[:, 3:6] = wound.normals
        self.rim_vbo.write(self.rim_data)

    def render(self, body, poses, jaw, damage, cam, shutter):
        if body.wound.revision:
            self.update_rim(body.wound)
        if not self.fast:
            prior, opening, camera, wall, floor = shutter
            self.wall_motion[:, :3] = wall
            self.prior_bed.write(floor)
            self.prior_bed.use(23)
            self.pg["prior_parts"].write(transforms(prior, self.codes, opening))
            base.write_uniform(
                self.pg, "previous_vp",
                base.project(camera.eye, camera.look, cam.fov, self.size[0] / self.size[1], camera.roll_deg),
            )
        self.wall_motion[:, 3] = body.rise
        self.prior_wall.write(self.wall_motion)
        self.prior_wall.use(22)
        self.capsule.use(19)
        revision = (damage.plate, damage.plate.revision)
        if self.last_plate != revision:
            self.plate.write(damage.plate.atlas)
            self.last_plate = revision
        self.plate.use(20)
        self.stroma.use(24)
        self.film[0].veil.update(damage.membrane)
        self.fibres[0] = body.cracks
        self.fibres[1] = body.breaks
        self.fibres[4] = body.pinched
        self.fibres[2, :-ROWS, :2] = body.fabric[:, :2]
        self.fibres[2, :-ROWS, 2] = body.lateral[:, 3]
        self.crack.write(self.fibres)
        self.crack.use(6)
        self.coating_state.write(body.coating)
        self.coating_state.use(18)
        spilled = bool(damage.bile or damage.blood or damage.injury)
        self.pg["spilled"].value = spilled
        if spilled:
            self.free_surface[:, :, :2] = body.pools
            self.free_surface[:, :, 2:] = body.ripples
            self.flow_bed.write(self.free_surface)
            self.flow_sac.write(body.sheen)
        self.flow_bed.use(5)
        self.flow_sac.use(4)
        reaction = damage.reaction
        self.bed_channels[:, :, :2] = body.floor_map
        self.bed_channels[:, :, 2] = reaction.bed.temperature
        self.bed_channels[:, :, 3] = reaction.bed.converted
        self.wall_channels[:, :, 0] = body.pale.reshape(NU, NV)
        for index, plane in enumerate((reaction.wall.temperature, reaction.wall.converted), 2):
            self.wall_channels[:, :-1, index] = plane
            self.wall_channels[:, -1, index] = plane[:, 0]
        # The hinge and shaft slots never receive a deposit. Upload only the
        # active local patches, including any previously wet parts now dry.
        transfer = damage.transfer
        active = transfer.sites.any(1)
        for slot in np.flatnonzero(active | self.prior_stains):
            self.steel.write(transfer.atlas[slot], viewport=(0, 48 * int(slot), 96, 48))
        self.prior_stains = active
        self.steel.use(17)
        self.floor.write(self.bed_channels)
        self.floor.use(13)
        self.blanch.write(self.wall_channels)
        self.blanch.use(14)
        self.micro.use(15)
        self.coating.use(16)
        self.lens["phase"].value = float(body.frame % 360)
        scope = damage.scope
        self.lens["focus_mm"].value = scope.focus_mm
        self.lens["history"].value = (scope.gain, scope.haze, scope.film, scope.drain)
        self.history[:, :3] = body.edge
        self.history[:, 3] = np.minimum(1.0, body.breaks[:, 3] * 0.21) * np.where(
            damage.scorched if len(damage.scorched) else False, 1.0, -1.0
        )
        for i, img in enumerate([body.skin, body.normals, self.history, damage.atlas, damage.wall]):
            if i < 3 or spilled:
                self.dynamic[i].write(img)
            self.dynamic[i].use(7 + i)
        matrices = transforms(poses, self.codes, jaw)
        for pg in (self.pg, self.depthpg):
            pg["parts"].write(matrices)
        ids = np.flatnonzero(body.drops[:, 3] > 0)
        necks = damage.bridges[: DROPS // 12]
        self.liquid_count = len(ids) + len(damage.buds) + 11 * len(necks)
        self.instances = self.liquid_count + len(damage.smoke) + len(reaction.bubbles)
        if self.instances:
            a = np.zeros((self.instances, 9), "f4")
            a[: len(ids), :3] = body.drops[ids, :3]
            a[: len(ids), 6:] = body.speed[ids, :3]
            a[: len(ids), 3] = 0.232 + 0.17 * (0.5 + 0.5 * np.sin(ids * 41.1))
            a[: len(ids), 3] *= np.where(body.speed[ids, 3] == 2.0, 1.09, 1.2)
            a[: len(ids), 4] = body.speed[ids, 3]
            for i, (point, n) in enumerate(damage.buds, len(ids)):
                a[i, :3] = point
                a[i, 3:5] = [0.25 + 0.26 * n ** (1.0 / 3.0), 2.0]
            if necks:
                t = np.linspace(0.0, 1.0, 11)[:, None]
                for j, (base_point, tip, length, radius) in enumerate(necks):
                    start = len(ids) + len(damage.buds) + 11 * j
                    neck = a[start : start + 11]
                    neck[:, :3] = base_point + t * (tip - base_point)
                    neck[:, 1:3] -= t * (1.0 - t) * length * [0.061, 0.098]
                    neck[:, 3] = radius * (1.0 + 2.1 * (t[:, 0] - 0.52) ** 2)
                    neck[:, 4:6] = [2.0, 1.0]
                    # Tangent is one sample interval. Project it in the
                    # vertex shader to keep even a thinning neck continuous.
                    neck[:, 6:] = np.gradient(neck[:, :3], axis=0)
            for i, (point, t, tag, _) in enumerate(damage.smoke, self.liquid_count):
                u = t / 40.0
                a[i, :3] = point
                a[i, 3:6] = [0.65 + (7.4 + 2.7 * tag) * u**0.84, 4.0 + 0.44 * tag, u]
            for i, (point, t, r) in enumerate(reaction.bubbles, self.liquid_count + len(damage.smoke)):
                u = t / 10.0
                a[i, :3] = point + [0.24 * u * np.sin(point[1]), 0.45 * u, 0.21 * u]
                a[i, 3:6] = [r * (0.51 + 1.09 * u), 5.0, u]
            self.mbuf.write(a)
            for pg in (self.mpg, self.deposit):
                base.write_uniform(
                    pg,
                    "vp",
                    base.project(cam.eye, cam.look, cam.fov, self.size[0] / self.size[1], cam.roll_deg),
                )
                pg["horiz"].value = tuple(poses[3].basis[:, 0])
                pg["vert"].value = tuple(-poses[3].basis[:, 1])
        self.draw(cam, lift=0.0)
        return self.read()

    def close(self):
        if self.ctx.screen is not None:
            self.ctx.screen.use()
        else:
            self.ctx.detect_framebuffer(0).use()
        for obj in reversed(self.resources):
            obj.release()
        self.resources.clear()
        super().close()
