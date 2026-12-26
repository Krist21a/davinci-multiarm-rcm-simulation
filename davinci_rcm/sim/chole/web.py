"""Reuse the installed localhost UI, CSRF checks, key handling and image store."""

from dataclasses import replace
from threading import Event
from time import perf_counter, sleep
import webbrowser
from davinci_rcm.teleop.controls import Keys
from davinci_rcm.teleop.web import WebConsoleServer, _SnapshotStore, _encode_image, serialize_display
from . import DT, SCENE_VERSION
from .console import Console
from .backend import CholeBackend


class Operator(Keys):
    def __init__(self, hook):
        self.hook = hook
        super().__init__()

    def press(self, key):
        super().press(key)
        # Keys normally treats H as an edge. Keep it active only while pressed
        # during this running segment, never across blur or pause.
        if key == "h" and self.hook:
            with self.lock:
                if "h" in self.events and not self.paused:
                    self.active.add("h")

    def poll(self):
        row = super().poll()
        if self.hook and "h" in row.held and "h" not in row.events:
            return replace(row, events=row.events + ("h",))
        return row


class Store(_SnapshotStore):
    def __init__(self):
        super().__init__(offline=True, paused=True)
        self.seen = perf_counter()

    def state_dict(self, *, paused_override=None):
        self.seen = perf_counter()
        with self._lock:
            # Keep the sequence number, arm data and independent score on
            # one tick even if a new image arrives during JSON encoding.
            row = serialize_display(
                self._frame,
                offline=self._offline,
                paused=self._paused if paused_override is None else bool(paused_override),
                error=self._error,
                seq=self._seq,
            )
            if self._frame:
                row["chole"] = self._frame["chole"]
        row["boundary"] = f"{SCENE_VERSION} · 虚拟 RCM · 仅供仿真研究"
        row["backend"] = "chole"
        return row

    def frame_bytes(self, *, force_jpeg=False):
        with self._lock:
            seq, rgb, cached = self._seq, self._rgb, self._jpeg
        if max(rgb.shape[:2]) <= 256:
            return super().frame_bytes(force_jpeg=force_jpeg)
        if cached is None:
            # The simulator publishes immutable RGB buffers. Release the
            # producer lock while compressing a full-size camera image.
            cached = _encode_image(rgb, "JPEG")
            with self._lock:
                if self._seq == seq:
                    self._jpeg = cached
        return cached, "image/jpeg"


def workstation(cfg, stop, port=0):
    hook = cfg.kit == "hook"
    server = WebConsoleServer(keys=Operator(hook), offline=True, port=port, on_shutdown=stop.set)
    server._store = Store()
    # Limit template changes to presentation. Keep network access and input
    # endpoints identical to the pinned application.
    name = "单极电钩" if hook else "单极弯剪"
    preset = "快速" if cfg.fast else "高画质"
    cases = "随机" if cfg.randomize else "固定"
    html = server._template
    substitutions = [
        ("四臂遥操作工作台", f"胆囊床剥离 · {SCENE_VERSION}"),
        ('state.offline ? "离线合成试片" : "CoppeliaSim 实景"', f'"Warp · {name} · {cfg.fov_deg:g}° · {preset} · {cases}"'),
        ("离线合成试片", "本地仿真"),
        ("评测参考 · Eval Reference", "纤维离断 · 独立评测"),
        ("/ 9.0 mm", "%"),
        ("let overlayOn = true;", "let overlayOn = false;"),
        ("仅显示层叠加 · 录制写入原始 RGB", "研究仿真 · 录制为无标注 RGB-D"),
        (
            '<div class="spark-box">',
            '<div id="chole-alert" role="status" style="font-weight:600"></div>'
            '<div id="chole-status" style="font-size:12px;color:#475569;line-height:1.6"></div><div class="spark-box">',
        ),
        (
            "elCutVal.textContent = cutMm.toFixed(1);",
            """const ch = state.chole || {};
    const labels = {slip:"钳口滑移",high_tension:"张力过高，请减小牵拉",
        contact_stop:"接触限位",near_wall:"靠近囊壁",near_bed:"靠近肝床"};
    const alerts = (ch.advisories || []).map(key => labels[key]);
    const plane = ch.released ? "已游离" : ch.exposed_fraction > 0 ? "局部张紧" : "牵拉不足";
    $("chole-alert").textContent = [...alerts, plane].join(" · ");
    $("chole-alert").style.color = alerts.length ? "#b45309" : "#0f766e";
    elCutVal.textContent = (100 * (ch.dissection_ratio || 0)).toFixed(1);
    const injury = (ch.critical_structure_injury || []).join(" · ");
    const verdict = injury || (ch.verified_done ? "已核实游离并撤回" : (ch.released ? "已游离 · 待核验" : "未完全游离"));
    $("chole-status").textContent = verdict + "  ·  " + (ch.cut || 0) + " / " + (ch.total || 1088)
        + "　出血 " + (ch.liver_bleed_events || 0) + "　穿孔 " + (ch.gallbladder_perforations || 0)
        + "　滑移 " + (ch.slip_events || 0)
        + "　肝床显露 " + (100 * (ch.plate_exposure || 0)).toFixed(1) + "%"
        + "　对焦 " + (ch.focus_mm || 0).toFixed(1) + " mm"
        + "　肝床下陷 " + (ch.bed_indent_mm || 0).toFixed(2) + " mm"
        + "　两端压痕 " + (ch.pole_depth_mm || [0,0]).map(x=>x.toFixed(2)).join(" / ") + " mm"
        + "　钳侧隆起 " + (ch.jaw_bulge_mm || [0,0]).map(x=>x.toFixed(2)).join(" / ") + " mm"
        + "　齿面切向位移 " + (ch.tooth_shear_mm || [0,0]).map(x=>x.toFixed(2)).join(" / ") + " mm"
        + (ch.cavity_volume_mm3 ? "　内腔 " + ch.cavity_volume_mm3.toFixed(1) + " mm³" : "")
        + (ch.bridge_length_mm > 0 ? "　液桥 " + ch.bridge_count + " 股，最长 " + ch.bridge_length_mm.toFixed(2) + " mm" : "")
        + (ch.aperture_mm2 > 0 ? "　开口 " + ch.aperture_mm2.toFixed(2) + " mm²" : "")
        + (ch.rim_depth_mm > 0 ? "　切缘深度 " + ch.rim_depth_mm.toFixed(2) + " mm" : "")
        + (ch.aperture_mm2 > 0 ? "　相对压力 " + ch.pressure_ratio.toFixed(2)
           + "　流量 " + ch.discharge_mm3_s.toFixed(2) + " mm³/s　可排液 " + ch.reservoir_mm3.toFixed(2) + " mm³" : "")
        + "　软化纤维 " + (ch.yielded || 0)
        + (ch.crosslink_failures?.[0] > 0 ? "　斜丝拉断 " + ch.crosslink_failures[0] : "")
        + "　肝床液膜 " + (ch.film_mm3 || [0,0]).reduce((x,y)=>x+y).toFixed(2) + " mm³"
        + "　膜片移除 " + (ch.removed_faces || 0) + "　热响应 " + (ch.thermal_peak || 0).toFixed(2)
        + "　微泡 " + (ch.bubbles || 0);""",
        ),
        ("elCutTarget.textContent = `/ ${targetMm.toFixed(1)} mm`;", 'elCutTarget.textContent = "%";'),
        ("connected ? 70 : 400", "connected ? (state.paused ? 70 : 12) : 400"),
        ("if (state.seq !== lastSeq) {", "if (state.seq !== lastSeq && elViewportImg.complete) {"),
        (
            '<div class="shortcut-item"><span>开合钳口</span><kbd>F</kbd></div>',
            '<div class="shortcut-item"><span>开合钳口</span><kbd>F</kbd></div>'
            '<div class="shortcut-item"><span>微合 / 微开左钳</span><kbd>Shift + F / G</kbd></div>',
        ),
        (
            '<div class="shortcut-item"><span>停止 / 夹持</span><kbd>0 / 1</kbd></div>',
            '<div class="shortcut-item"><span>停止 / 夹持</span><kbd>0 / 1</kbd></div>'
            '<div class="shortcut-item"><span>微合 / 微开右钳</span><kbd>Shift + 1 / 3</kbd></div>',
        ),
        ("轴向进退", "镜头深度进退"),
        ("靠近标定参考点", "返回初始抓取位置"),
        (
            "按 Space 或点击右上角按钮开始运行",
            "按 Space 运行 · F1 查看键位 · " + ("按住 H 激活电钩" if hook else "按 H 开合弯剪，再按反向"),
        ),
        (
            "const rect = elViewportImg.getBoundingClientRect();",
            "const rect = elViewportImg.parentElement.getBoundingClientRect();",
        ),
    ]
    if hook:
        substitutions.extend([("单极弯剪", "单极电钩"), ("开合弯剪", "按住激活电钩"), ("剪刀", "电钩")])
    for a, b in substitutions:
        if a not in html:
            raise RuntimeError("Unexpected version of the Web workstation: " + a)
        html = html.replace(a, b)
    server._template = html
    return server


def serve(cfg, args):
    stop = Event()
    backend = CholeBackend(cfg)
    console = None
    try:
        console = Console(backend, args.record, not args.no_depth)
        with workstation(cfg, stop, args.ui_port) as server:
            keys = server.keys
            keys.enable()
            server.update(console.display(), paused=True)
            print("Chole · " + server.url, flush=True)
            if not args.no_browser:
                webbrowser.open(server.url)
            try:
                deadline = perf_counter()
                while not stop.is_set():
                    start = perf_counter()
                    if not keys.paused and start - server._store.seen > 1.2:
                        keys.blur()
                    cmd = keys.poll()
                    if cmd.paused:
                        console.motion.stop()
                    if not cmd.paused or cmd.reset or cmd.events:
                        console.tick(cmd)
                        if cmd.reset:
                            keys.enable()
                        if console.fault:
                            keys.blur()
                        server.update(console.display(), paused=keys.paused)
                    # Windows Event.wait can round a short delay up by a
                    # scheduler quantum. Absorb small jitter on the next
                    # deadline, but discard backlog after a real stall.
                    now = perf_counter()
                    deadline += DT
                    if now - deadline > 0.5 * DT:
                        deadline = now
                    if deadline > now:
                        sleep(deadline - now)
            except KeyboardInterrupt:
                stop.set()
    finally:
        try:
            if console:
                console.close()
        finally:
            backend.close()
