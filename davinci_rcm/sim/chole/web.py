"""Reuse the installed localhost UI, CSRF checks, key handling and image store."""

from dataclasses import replace
from threading import Event
from time import perf_counter
import webbrowser
from davinci_rcm.teleop.controls import Keys
from davinci_rcm.teleop.web import WebConsoleServer, _SnapshotStore
from . import DT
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

    def state_dict(self, **kwargs):
        self.seen = perf_counter()
        row = super().state_dict(**kwargs)
        with self._lock:
            if self._frame:
                row["chole"] = self._frame["chole"]
        row["boundary"] = "M6 · 虚拟 RCM · 仅供仿真研究"
        row["backend"] = "chole"
        return row


def workstation(cfg, stop, port=0):
    hook = cfg.kit == "hook"
    server = WebConsoleServer(keys=Operator(hook), offline=True, port=port, on_shutdown=stop.set)
    server._store = Store()
    # Limit template changes to presentation. Keep network access and input
    # endpoints identical to the pinned application.
    name = "单极电钩" if hook else "单极弯剪"
    html = server._template
    substitutions = [
        ("四臂遥操作工作台", "胆囊床剥离 · M6"),
        ('state.offline ? "离线合成试片" : "CoppeliaSim 实景"', f'"Warp · {name} · {cfg.fov_deg:g}°"'),
        ("离线合成试片", "本地仿真"),
        ("评测参考 · Eval Reference", "纤维离断 · 独立评测"),
        ("/ 9.0 mm", "%"),
        ("let overlayOn = true;", "let overlayOn = false;"),
        ("仅显示层叠加 · 录制写入原始 RGB", "研究仿真 · 录制为无标注 RGB-D"),
        (
            '<div class="spark-box">',
            '<div id="chole-status" style="font-size:12px;color:#475569;line-height:1.6"></div><div class="spark-box">',
        ),
        (
            "elCutVal.textContent = cutMm.toFixed(1);",
            """const ch = state.chole || {};
    elCutVal.textContent = (100 * (ch.dissection_ratio || 0)).toFixed(1);
    const injury = (ch.critical_structure_injury || []).join(" · ");
    const verdict = injury || (ch.verified_done ? "已核实游离并撤回" : (ch.released ? "已游离 · 待核验" : "未完全游离"));
    $("chole-status").textContent = verdict + "  ·  " + (ch.cut || 0) + " / " + (ch.total || 1088)
        + "　出血 " + (ch.liver_bleed_events || 0) + "　穿孔 " + (ch.gallbladder_perforations || 0)
        + "　滑移 " + (ch.slip_events || 0)
        + "　肝床下陷 " + (ch.bed_indent_mm || 0).toFixed(2) + " mm"
        + "　两端压痕 " + (ch.pole_depth_mm || [0,0]).map(x=>x.toFixed(2)).join(" / ") + " mm"
        + "　软化纤维 " + (ch.yielded || 0)
        + "　肝床液膜 " + (ch.film_mm3 || [0,0]).reduce((x,y)=>x+y).toFixed(2) + " mm³"
        + "　膜片移除 " + (ch.removed_faces || 0) + "　热响应 " + (ch.thermal_peak || 0).toFixed(2)
        + "　微泡 " + (ch.bubbles || 0);""",
        ),
        ("elCutTarget.textContent = `/ ${targetMm.toFixed(1)} mm`;", 'elCutTarget.textContent = "%";'),
        ("connected ? 70 : 400", "connected ? 24 : 400"),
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
            "按 Space 运行 · F1 查看键位 · " + ("按住 H 激活电钩" if hook else "按 H 开合弯剪"),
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
                while not stop.is_set():
                    start = perf_counter()
                    if not keys.paused and start - server._store.seen > 1.2:
                        keys.blur()
                    cmd = keys.poll()
                    if not cmd.paused or cmd.reset or cmd.events:
                        console.tick(cmd)
                        if cmd.reset:
                            keys.enable()
                        if console.fault:
                            keys.blur()
                        server.update(console.display(), paused=keys.paused)
                    stop.wait(max(0.0, DT - (perf_counter() - start)))
            except KeyboardInterrupt:
                stop.set()
    finally:
        try:
            if console:
                console.close()
        finally:
            backend.close()
