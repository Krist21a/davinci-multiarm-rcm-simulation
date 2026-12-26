"""Perspective, RGB-D targets and the lifetime of the offscreen context."""

from contextlib import contextmanager
from dataclasses import dataclass
import glfw
import moderngl as gl
import numpy as np
from .mesh import unit

TRIANGLE = """#version 330
out vec2 st;
void main(){
    st=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);
    gl_Position=vec4(st*2.-1.,0.,1.);
}"""
BLIT_FRAG = """#version 330
in vec2 st;
out vec4 color;
uniform sampler2D monitor;
void main(){color=texture(monitor,vec2(st.x,1.-st.y));}
"""


@dataclass(frozen=True)
class Camera:
    eye: tuple = (0.0, 0.0, 146.0)
    look: tuple = (0.0, 0.0, 0.0)
    fov: float = 43.0
    exposure: float = 0.98
    distortion: float = 0.022
    roll_deg: float = 0.0


def project(eye, look, fov, aspect, roll_deg=0.0):
    z = unit(np.subtract(eye, look))
    x = unit(np.cross([0.0, 1.0, 0.0], z))
    y = np.cross(z, x)
    angle = np.deg2rad(roll_deg)
    c, s = np.cos(angle), np.sin(angle)
    x, y = c * x - s * y, s * x + c * y
    world = np.eye(4)
    world[:3, :3] = np.stack([x, y, z])
    world[:3, 3] = -world[:3, :3] @ eye
    f = 1.0 / np.tan(np.deg2rad(0.5 * fov))
    # Vertical inversion at capture, so the first row read is already the top row.
    projection = np.array(
        [[f, 0, 0, 0], [0, -f * aspect, 0, 0], [0, 0, -385.0 / 375.0, -3800.0 / 375.0], [0, 0, -1, 0.0]]
    )
    return projection @ world


def write_uniform(program, name, matrix):
    program[name].write(np.ascontiguousarray(matrix.T, dtype="f4"))


class Scene:
    def resize(self, size, ss=1):
        for obj in self.targets:
            obj.release()
        self.size = size
        self.ss = ss
        hi = tuple(i * ss for i in size)
        self.hdr = self.ctx.texture(hi, 4, dtype="f2")
        self.z = self.ctx.depth_texture(hi)
        self.z.compare_func = ""
        self.z.filter = (gl.NEAREST, gl.NEAREST)
        self.color = self.ctx.texture(size, 4)
        self.depth = self.ctx.texture(size, 1, dtype="f4")
        for tex in (self.hdr, self.z, self.color, self.depth):
            tex.repeat_x = tex.repeat_y = False
        self.raw = self.ctx.framebuffer([self.hdr], self.z)
        self.out = self.ctx.framebuffer([self.color, self.depth])
        self.targets = [self.raw, self.out, self.hdr, self.z, self.color, self.depth]
        self.lens["size_px"].value = size

    def read(self):
        w, h = self.size
        rgb = np.frombuffer(self.out.read(components=3, alignment=1), np.uint8).reshape(h, w, 3)
        depth = np.frombuffer(
            self.out.read(attachment=1, components=1, alignment=1, dtype="f4"), np.float32
        ).reshape(h, w)
        return rgb, depth

    def close(self):
        for items in self.assets.values():
            for geo, shadow, _, vbo, ibo, morph in filter(None, items):
                for obj in (geo, shadow, vbo, ibo, morph):
                    obj.release()
        for obj in (
            self.targets
            + self.maps
            + [self.shadow, self.sun, self.display, self.quad, self.pg, self.depthpg, self.lens, self.blit]
        ):
            obj.release()


@contextmanager
def window(size, visible):
    if not glfw.init():
        raise RuntimeError("GLFW could not initialize. Check the desktop session.")
    handle = None
    try:
        glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
        handle = glfw.create_window(*size, "Chole", None, None)
        if not handle:
            raise RuntimeError("No OpenGL 3.3 window available.")
        glfw.make_context_current(handle)
        glfw.swap_interval(1 if visible else 0)
        ctx = gl.create_context(require=330)
        try:
            yield handle, ctx
        finally:
            ctx.release()
    finally:
        if handle:
            glfw.destroy_window(handle)
        glfw.terminate()


def check_image(frame):
    rgb, d = frame
    if (
        rgb.dtype != np.uint8
        or d.dtype != np.float32
        or d.shape != rgb.shape[:2]
        or rgb.shape[-1] != 3
        or not np.isfinite(d).all()
        or d.min() <= 0
        or d.max() >= 0.3799
        or rgb.std() < 9.0
    ):
        raise ValueError("Empty image, depth hole, or invalid RGB-D format.")
    return dict(
        size=[rgb.shape[1], rgb.shape[0]],
        depth_range_m=[float(d.min()), float(d.max())],
        saturated_pixels_pct=float(np.mean((rgb >= 254).any(-1)) * 100),
    )
