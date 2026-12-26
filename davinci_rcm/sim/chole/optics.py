"""Tissue-only incident color pyramid, a moving lamp and the final scope pass."""

import numpy as np
import moderngl as gl
from .camera import project, write_uniform, TRIANGLE
from . import HERE
from .lens import glass_map


class Optics:
    def optics(self):
        ctx = self.ctx
        self.reducer = self.keep(
            ctx.program(
                vertex_shader=TRIANGLE, fragment_shader=(HERE / "guide.frag").read_text(encoding="utf8")
            )
        )
        self.reduce_quad = self.keep(ctx.vertex_array(self.reducer, []))
        self.reducer["frame"].value = 0
        self.pg["backing"].value = 21
        if self.cover:
            self.copy = self.keep(ctx.program(
                vertex_shader=TRIANGLE,
                fragment_shader="""#version 330
                in vec2 st;
                uniform sampler2D scene, z;
                out vec4 value;
                void main(){
                    float d=1900./(380.-375.*texture(z,st).r);
                    value=vec4(texture(scene,st).rgb,d);
                }""",
            ))
            self.copy["scene"].value = 0
            self.copy["z"].value = 1
            self.copy_quad = self.keep(ctx.vertex_array(self.copy, []))
        self.pg["surround"].value = 12
        self.lens["surround"].value = 12
        film = glass_map()
        self.glass = self.keep(ctx.texture(film.shape[1::-1], 4, film, dtype="f2"))
        self.glass.repeat_x = self.glass.repeat_y = False
        self.lens["glass"].value = 6
        self.lens["travel"].value = 7
        self.mix["field"].value = 0

    def resize_optics(self):
        # Only opaque surfaces write the motion attachment. The transparent
        # passes share their depth buffer and leave the motion field intact.
        self.travel = self.ctx.texture(self.hdr.size, 2, dtype="f2")
        self.travel.repeat_x = self.travel.repeat_y = False
        self.moving = self.ctx.framebuffer([self.hdr, self.travel], self.z)
        self.targets[0:0] = [self.moving, self.travel]
        size = tuple(max(1, a // 4) for a in self.size)
        self.reflection = self.ctx.texture(size, 4, dtype="f2")
        self.reflection.repeat_x = self.reflection.repeat_y = False
        self.reflect = self.ctx.framebuffer([self.reflection])
        self.targets.extend([self.reflect, self.reflection])
        if self.cover:
            self.backing = self.ctx.texture(self.size, 4, dtype="f2")
            self.backing.repeat_x = self.backing.repeat_y = False
            self.opaque = self.ctx.framebuffer([self.backing])
            self.targets.extend([self.opaque, self.backing])
        self.reducer["dx"].value = tuple(1.0 / a for a in size)
        self.pg["pixel"].value = tuple(1.0 / a for a in self.hdr.size)
        self.lens["last_level"].value = float(np.floor(np.log2(max(size))))

    def incident(self):
        # The sampler must never alias an active color attachment.
        self.reflect.use()
        self.ctx.enable_only(0)
        self.hdr.use(0)
        self.reduce_quad.render(vertices=3)
        self.reflection.build_mipmaps()
        (self.raw if self.fast else self.moving).use()
        self.maps[0].use(0)
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.reflection.use(12)

    def draw(self, cam, lift=0.0):
        ctx = self.ctx
        w, h = self.size
        self.pg["lift"].value = self.depthpg["lift"].value = 0.0
        eye = np.asarray(cam.eye)
        vp = project(eye, cam.look, cam.fov, w / h, cam.roll_deg)
        axis = vp[:2, :3] / np.linalg.norm(vp[:2, :3], axis=1, keepdims=True)
        dx, dy = self.lamp_offset
        lamp = eye - dx * axis[0] - dy * axis[1] - 2.8 * vp[3, :3]
        sun = project(lamp, cam.look, cam.fov + 9.0, w / h, cam.roll_deg)
        write_uniform(self.depthpg, "sun", sun)
        ctx.enable_only(gl.DEPTH_TEST)
        self.shadow.use()
        self.shadow.clear(depth=1.0)
        for obj in (self.solid, self.clips, self.arms):
            obj[1].render()
        if self.rim_count:
            self.rim_pass[1].render(vertices=self.rim_count)
        scene = self.raw if self.fast else self.moving
        scene.use()
        scene.clear(0., 0., 0., 1.0, depth=1.0)
        for i, tex in enumerate(self.maps):
            tex.use(i)
        self.sun.use(3)
        write_uniform(self.pg, "viewproj", vp)
        write_uniform(self.pg, "sun", sun)
        self.pg["eye"].value = tuple(eye)
        self.pg["lamp"].value = tuple(lamp)
        self.pg["cam_x"].value = tuple(axis[0])
        self.pg["cam_y"].value = tuple(axis[1])
        self.solid[0].render()
        if self.rim_count:
            self.rim_pass[0].render(vertices=self.rim_count)
        self.incident()
        self.clips[0].render()
        self.arms[0].render()
        if self.cover:
            # Freeze opaque colour and depth after inserting the wrist linkage.
            # Avoid sampling a framebuffer that is simultaneously being written.
            self.opaque.use()
            ctx.enable_only(0)
            self.hdr.use(0)
            self.z.use(1)
            self.copy_quad.render(vertices=3)
            self.maps[0].use(0)
            self.maps[1].use(1)
            self.backing.use(21)
            ctx.enable_only(gl.DEPTH_TEST)
        self.raw.use()
        ctx.enable(gl.BLEND)
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE_MINUS_SRC_ALPHA
        self.raw.depth_mask = False
        if self.cover:
            self.cover[0].render()
        self.film[0].render()
        self.raw.depth_mask = True
        ctx.enable_only(0)
        self.out.use()
        self.hdr.use(4)
        self.z.use(5)
        self.reflection.use(12)
        self.glass.use(6)
        self.travel.use(7)
        self.lens["focal"].value = 0.5 * w / np.tan(np.deg2rad(0.5 * cam.fov))
        self.lens["exposure"].value = cam.exposure
        self.lens["fast"].value = self.fast
        self.lens["distortion"].value = cam.distortion
        self.quad.render(vertices=3)
