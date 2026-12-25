"""Tk runs only on the main thread. RPC, recording and finalization stay on one worker."""

from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic

from PIL import Image

from .console import Console
from .controls import Keys, key_name
from .session import dedicated

# Warm-neutral obsidian/graphite workstation palette (zero navy-blue, zero neon-cyan).
THEME = {
    "bg": "#141517",
    "surface": "#1C1E21",
    "surface_alt": "#24272B",
    "surface_active": "#2F333A",
    "border": "#2E3238",
    "border_active": "#E5E7EB",
    "viewport": "#0B0C0D",
    "text": "#F3F4F6",
    "text_muted": "#9CA3AF",
    "text_subtle": "#6B7280",
    "accent": "#E5A93C",
    "ok": "#4ADE80",
    "ok_bg": "#14261C",
    "danger": "#F87171",
    "danger_bg": "#34181A",
    "warning": "#FBBF24",
    "warning_bg": "#332814",
}

FONT_UI = "Microsoft YaHei UI"
FONT_MONO = "Consolas"
GOAL_TILES = (("off", "0", "停止"), ("grip", "1", "夹持"), ("auto", "2", "补拉"), ("release", "3", "释放"))
FOLLOW_TILES = (("hands", "4", "双手"), ("cut", "5", "剪刀"), ("fixed", "6", "回中"))
FOLLOW_LABELS = {"hands": "跟随双手", "cut": "跟随剪刀", "fixed": "回中固定"}
TARGET_CUT_MM = 9.0


def worker(args, keys, stop, updates):
    def send(value):
        # Drop superseded display frames only. The recorder runs synchronously.
        if updates.full():
            try:
                updates.get_nowait()
            except Empty:
                pass
        updates.put_nowait(value)

    try:
        with dedicated(args, stop) as backend:
            console = Console(backend, record=args.record, depth=not args.no_depth)
            try:
                keys.enable()
                send(console.display())
                while not stop.is_set():
                    start = monotonic()
                    cmd = keys.poll()
                    if cmd.paused and not cmd.reset and not cmd.events:
                        console.recorder.break_segment()
                        stop.wait(.02)
                        continue
                    console.tick(cmd)
                    if cmd.reset:
                        keys.enable()
                    if console.fault:
                        keys.blur()
                    send(console.display())
                    stop.wait(max(0., .05 - (monotonic() - start)))
            finally:
                console.close()
    except InterruptedError as exc:
        if not stop.is_set():
            send(exc)
    except Exception as exc:
        send(exc)


class ConsoleWindow:
    """Reusable neutral-graphite workstation layout bound to a Tk root."""

    def __init__(self, root, *, offline=False):
        import tkinter as tk
        from PIL import ImageTk

        self._tk = tk
        self._ImageTk = ImageTk
        self.root = root
        self.offline = offline
        self.overlay = True
        self.zoom = 1.0
        self._last_frame = None
        self._last_state = (True, None, False)

        root.title("da Vinci RCM  /  四臂遥操作控制台")
        root.geometry("1360x860")
        root.minsize(1120, 720)
        root.configure(bg=THEME["bg"])

        self._build_header()
        self._build_footer()
        self._build_body()

    def _label(self, parent, text, size=10, color=None, bold=False, mono=False, **options):
        family = FONT_MONO if mono else FONT_UI
        weight = "bold" if bold else "normal"
        bg = options.pop("bg", parent["bg"])
        return self._tk.Label(
            parent,
            text=text,
            fg=color or THEME["text"],
            bg=bg,
            font=(family, size, weight),
            **options,
        )

    def _pill(self, parent, text, fg=None, bg=None, border=None, padx=10, pady=4, size=9, bold=False, mono=False):
        tk = self._tk
        outer = tk.Frame(
            parent,
            bg=bg or THEME["surface_alt"],
            highlightthickness=1,
            highlightbackground=border or THEME["border"],
            highlightcolor=border or THEME["border"],
            bd=0,
        )
        lbl = self._label(
            outer,
            text,
            size=size,
            color=fg or THEME["text_muted"],
            bg=bg or THEME["surface_alt"],
            bold=bold,
            mono=mono,
        )
        lbl.pack(padx=padx, pady=pady)
        return outer, lbl

    def _card(self, parent, title=None, caption=None):
        tk = self._tk
        outer = tk.Frame(
            parent,
            bg=THEME["surface"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
            highlightcolor=THEME["border"],
            bd=0,
        )
        inner = tk.Frame(outer, bg=THEME["surface"], padx=13, pady=7)
        inner.pack(fill="x")
        if title:
            row = tk.Frame(inner, bg=THEME["surface"])
            row.pack(fill="x", pady=(0, 4))
            self._label(row, title, size=9, color=THEME["text"], bold=True).pack(side="left")
            if caption:
                self._label(row, caption, size=7, color=THEME["text_subtle"]).pack(side="right")
        return outer, inner

    def _build_header(self):
        tk = self._tk
        header = tk.Frame(self.root, bg=THEME["surface"], padx=18, pady=7)
        header.pack(fill="x")
        divider = tk.Frame(self.root, bg=THEME["border"], height=1)
        divider.pack(fill="x")

        left = tk.Frame(header, bg=THEME["surface"])
        left.pack(side="left")
        self._label(left, "da Vinci RCM", size=14, color=THEME["text"], bold=True).pack(side="left")
        self._label(left, "  /  ", size=12, color=THEME["text_subtle"]).pack(side="left")
        self._label(left, "四臂遥操作控制台", size=11, color=THEME["text_muted"]).pack(side="left", padx=(0, 12))
        mode_text = "OFFLINE · SYNTHETIC" if self.offline else "COPPELIASIM · LIVE"
        mode_box, _ = self._pill(
            left,
            mode_text,
            fg=THEME["accent"],
            bg=THEME["warning_bg"],
            border="#524220",
            padx=8,
            pady=3,
            size=8,
            bold=True,
            mono=True,
        )
        mode_box.pack(side="left")

        right = tk.Frame(header, bg=THEME["surface"])
        right.pack(side="right")
        self.disp_box, self.disp_lbl = self._pill(
            right,
            "V 标注开  ·  1.0×",
            fg=THEME["text_muted"],
            bg=THEME["surface_alt"],
            border=THEME["border"],
            padx=9,
            pady=4,
            size=9,
        )
        self.disp_box.pack(side="right")

        self.rec_box, self.rec_lbl = self._pill(
            right,
            "录制待机 · 0000 帧",
            fg=THEME["text_muted"],
            bg=THEME["surface_alt"],
            border=THEME["border"],
            padx=10,
            pady=4,
            size=9,
            bold=True,
        )
        self.rec_box.pack(side="right", padx=(0, 8))

        self.run_box, self.run_lbl = self._pill(
            right,
            "● 已暂停",
            fg=THEME["warning"],
            bg=THEME["warning_bg"],
            border="#524220",
            padx=10,
            pady=4,
            size=9,
            bold=True,
        )
        self.run_box.pack(side="right", padx=(0, 8))

    def _build_footer(self):
        footer = self._tk.Frame(self.root, bg=THEME["bg"], padx=18, pady=5)
        footer.pack(side="bottom", fill="x")
        self._label(
            footer,
            "非解剖 PBD 试片  ·  模型应变非实测组织力  ·  M3 解剖定位受阻  ·  无临床安全宣称",
            size=8,
            color=THEME["text_subtle"],
        ).pack(side="left")
        self._label(
            footer,
            "v1.0.0  ·  中性暗灰工作台  ·  SafetyShield 护栏在线",
            size=8,
            color=THEME["text_subtle"],
        ).pack(side="right")

    def _build_body(self):
        tk = self._tk
        body = tk.Frame(self.root, bg=THEME["bg"], padx=14, pady=8)
        body.pack(fill="both", expand=True)

        # Right inspector sidebar (fixed width)
        side = tk.Frame(body, bg=THEME["bg"], width=396)
        side.pack(side="right", fill="y", padx=(12, 0))
        side.pack_propagate(False)

        self._build_eval_card(side)
        self._build_mode_card(side)
        self._build_keys_card(side)

        # Left main endoscope viewport
        stage = tk.Frame(
            body,
            bg=THEME["viewport"],
            highlightthickness=1,
            highlightbackground=THEME["border"],
            highlightcolor=THEME["border"],
            bd=0,
        )
        stage.pack(side="left", fill="both", expand=True)
        self.screen = tk.Canvas(stage, bg=THEME["viewport"], highlightthickness=0, bd=0)
        self.screen.pack(fill="both", expand=True)

    def _build_eval_card(self, side):
        tk = self._tk
        card, inner = self._card(side, "评测参考", "EVAL · 只读")
        card.pack(fill="x", pady=(0, 8))

        readout = tk.Frame(inner, bg=THEME["surface"])
        readout.pack(fill="x")
        self.cut_val = self._label(readout, "0.0", size=18, color=THEME["text"], bold=True)
        self.cut_val.pack(side="left")
        self._label(readout, f" / {TARGET_CUT_MM:.1f} mm 连续切口", size=8, color=THEME["text_muted"]).pack(
            side="left", anchor="s", pady=(0, 4), padx=(4, 0)
        )
        self.guard_box, self.guard_lbl = self._pill(
            readout, "ok", fg=THEME["ok"], bg=THEME["ok_bg"], border="#214A31",
            padx=7, pady=1, size=7, bold=True, mono=True,
        )
        self.guard_box.pack(side="right", anchor="s", pady=(0, 4))

        self.progress = tk.Canvas(inner, height=5, bg=THEME["surface_alt"], highlightthickness=0, bd=0)
        self.progress.pack(fill="x", pady=(4, 6))

        grid = tk.Frame(inner, bg=THEME["surface"])
        grid.pack(fill="x")
        for col in range(3):
            grid.columnconfigure(col, weight=1, uniform="metrics")

        def metric(col, name, default):
            box = tk.Frame(grid, bg=THEME["surface_alt"], padx=8, pady=4,
                           highlightthickness=1, highlightbackground=THEME["border"])
            box.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 5, 0))
            self._label(box, name, size=7, color=THEME["text_muted"], bg=THEME["surface_alt"]).pack(anchor="w")
            val = self._label(box, default, size=10, color=THEME["text"], bg=THEME["surface_alt"],
                              bold=True, mono=True)
            val.pack(anchor="w")
            return val

        self.strain_val = metric(0, "模型应变", "0.000")
        self.torn_val = metric(1, "撕裂数", "0")
        self.steps_val = metric(2, "已录帧数", "0000")

        self._label(
            inner,
            "仅供操作员参考  ·  录制 RGB 不含叠字与分数",
            size=7,
            color=THEME["text_subtle"],
        ).pack(anchor="w", pady=(4, 0))

    def _build_mode_card(self, side):
        tk = self._tk
        card, inner = self._card(side, "控制模式与辅助状态", "TAB 切换")
        card.pack(fill="x", pady=(0, 8))

        # Translation vs Wrist
        self._label(inner, "操作模式", size=7, color=THEME["text_muted"]).pack(anchor="w", pady=(0, 2))
        mode_row = tk.Frame(inner, bg=THEME["surface"])
        mode_row.pack(fill="x", pady=(0, 5))
        self.mode_tiles = {}
        for idx, (key, caption) in enumerate((("trans", "平移模式"), ("wrist", "腕部模式"))):
            mode_row.columnconfigure(idx, weight=1, uniform="mode")
            box, lbl = self._pill(mode_row, caption, padx=6, pady=2, size=8, bold=True)
            box.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 5, 0))
            self.mode_tiles[key] = (box, lbl)

        # PSM3 Assist
        self._label(inner, "辅助钳  PSM3", size=7, color=THEME["text_muted"]).pack(anchor="w", pady=(0, 2))
        goal_row = tk.Frame(inner, bg=THEME["surface"])
        goal_row.pack(fill="x", pady=(0, 5))
        self.goal_tiles = {}
        for idx, (key, hotkey, caption) in enumerate(GOAL_TILES):
            goal_row.columnconfigure(idx, weight=1, uniform="goal")
            box, lbl = self._pill(goal_row, f"{hotkey} {caption}", padx=2, pady=2, size=8)
            box.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 4, 0))
            self.goal_tiles[key] = (box, lbl)

        # ECM Camera
        self._label(inner, "内窥镜  ECM", size=7, color=THEME["text_muted"]).pack(anchor="w", pady=(0, 2))
        follow_row = tk.Frame(inner, bg=THEME["surface"])
        follow_row.pack(fill="x")
        self.follow_tiles = {}
        for idx, (key, hotkey, caption) in enumerate(FOLLOW_TILES):
            follow_row.columnconfigure(idx, weight=1, uniform="follow")
            box, lbl = self._pill(follow_row, f"{hotkey} {caption}", padx=2, pady=2, size=8)
            box.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 4, 0))
            self.follow_tiles[key] = (box, lbl)

    def _build_keys_card(self, side):
        tk = self._tk
        card, inner = self._card(side, "键盘速查", "SHIFT 精调")
        card.pack(fill="x")

        cols = tk.Frame(inner, bg=THEME["surface"])
        cols.pack(fill="x")
        cols.columnconfigure(0, weight=1, uniform="kc")
        cols.columnconfigure(1, weight=1, uniform="kc")

        def group(col, heading, rows):
            panel = tk.Frame(cols, bg=THEME["surface"])
            panel.grid(row=0, column=col, sticky="nw", padx=(0 if col == 0 else 6, 0))
            self._label(panel, heading, size=7, color=THEME["accent"], bold=True).pack(anchor="w", pady=(0, 2))
            for key_text, desc in rows:
                row = tk.Frame(panel, bg=THEME["surface"])
                row.pack(fill="x", pady=1)
                cap, _ = self._pill(
                    row, key_text, fg=THEME["text"], bg=THEME["surface_alt"], border=THEME["border"],
                    padx=4, pady=0, size=7, mono=True,
                )
                cap.pack(side="left")
                self._label(row, desc, size=7, color=THEME["text_muted"]).pack(side="left", padx=(4, 0))

        group(0, "左手 · PSM1", (
            ("WASD", "平面平移"),
            ("Q/E", "轴向进退"),
            ("F", "开合钳口"),
            ("G", "靠近参考"),
            ("R/T", "外拉回送"),
        ))
        group(1, "右手 · PSM2", (
            ("IJKL", "平面平移"),
            ("U/O", "轴向进退"),
            ("H", "开合剪刀"),
            ("方向键", "手动调镜"),
            ("Tab", "腕部切换"),
        ))

        divider = tk.Frame(inner, bg=THEME["border"], height=1)
        divider.pack(fill="x", pady=(4, 4))

        session_row = tk.Frame(inner, bg=THEME["surface"])
        session_row.pack(fill="x")
        for idx, (k_txt, desc) in enumerate((
            ("Space", "运行"),
            ("F9", "录制"),
            ("F5", "重置"),
            ("V/C", "标注缩放"),
        )):
            cap, _ = self._pill(
                session_row, k_txt, fg=THEME["text"], bg=THEME["surface_alt"], border=THEME["border"],
                padx=3, pady=0, size=7, mono=True,
            )
            cap.pack(side="left", padx=(0 if idx == 0 else 6, 0))
            self._label(session_row, desc, size=7, color=THEME["text_muted"]).pack(side="left", padx=(3, 0))

    def _style_tile(self, pair, active):
        box, lbl = pair
        bg = THEME["surface_active"] if active else THEME["surface_alt"]
        border = THEME["border_active"] if active else THEME["border"]
        fg = THEME["text"] if active else THEME["text_muted"]
        box.configure(bg=bg, highlightbackground=border, highlightcolor=border)
        lbl.configure(bg=bg, fg=fg, font=(FONT_UI, 9, "bold" if active else "normal"))

    def _draw_progress(self, cut_mm):
        self.progress.delete("all")
        self.progress.update_idletasks()
        pw = max(1, self.progress.winfo_width())
        ratio = max(0.0, min(1.0, cut_mm / TARGET_CUT_MM))
        self.progress.create_rectangle(0, 0, pw, 6, fill=THEME["surface_alt"], outline="")
        if ratio > 0:
            fill = THEME["ok"] if cut_mm >= TARGET_CUT_MM - 1e-6 else THEME["accent"]
            self.progress.create_rectangle(0, 0, pw * ratio, 6, fill=fill, outline="")

    def _draw_hud_badge(self, text):
        c = self.screen
        pad_x, pad_y = 10, 5
        tid = c.create_text(
            14 + pad_x, 14 + pad_y, text=text, anchor="nw",
            fill=THEME["text"], font=(FONT_MONO, 9),
        )
        x0, y0, x1, y1 = c.bbox(tid)
        rect = c.create_rectangle(
            x0 - pad_x, y0 - pad_y, x1 + pad_x, y1 + pad_y,
            fill="#141517", outline=THEME["border"], width=1,
        )
        c.tag_raise(tid, rect)

    def _draw_reticle(self, x, y, name):
        c = self.screen
        color = THEME["accent"]
        c.create_oval(x - 5, y - 5, x + 5, y + 5, outline=color, width=2)
        c.create_line(x - 10, y, x - 6, y, fill=color, width=1)
        c.create_line(x + 6, y, x + 10, y, fill=color, width=1)
        c.create_line(x, y - 10, x, y - 6, fill=color, width=1)
        c.create_line(x, y + 6, x, y + 10, fill=color, width=1)
        tid = c.create_text(
            x + 12, y - 12, text=name, anchor="w",
            fill=THEME["text"], font=(FONT_MONO, 9, "bold"),
        )
        bx0, by0, bx1, by1 = c.bbox(tid)
        bg = c.create_rectangle(
            bx0 - 4, by0 - 1, bx1 + 4, by1 + 1,
            fill="#141517", outline=color, width=1,
        )
        c.tag_raise(tid, bg)

    def _set_pill(self, box, lbl, text, fg, bg, border):
        box.configure(bg=bg, highlightbackground=border, highlightcolor=border)
        lbl.configure(text=text, fg=fg, bg=bg)

    def render(self, frame=None, *, paused=False, error=None, closing=False):
        """Render one frame and update all workstation telemetry cards."""
        if frame is not None:
            self._last_frame = frame
        else:
            frame = self._last_frame
        self._last_state = (paused, error, closing)

        self.disp_lbl.configure(text=f"V 标注{'开' if self.overlay else '关'}  ·  {self.zoom:.1f}×")

        c = self.screen
        c.delete("all")
        w, h = max(1, c.winfo_width()), max(1, c.winfo_height())

        if frame:
            img = Image.fromarray(frame["rgb"])
            scale = min(w / img.width, h / img.height) * self.zoom
            photo = self._ImageTk.PhotoImage(
                img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
            )
            c.photo = photo
            x0, y0 = (w - photo.width()) / 2, (h - photo.height()) / 2
            c.create_image(x0, y0, image=photo, anchor="nw")
            if self.overlay:
                for name, point in frame["marks"].items():
                    if point is None:
                        continue
                    self._draw_reticle(x0 + scale * point[0], y0 + scale * point[1], name)

            follow_txt = FOLLOW_LABELS.get(frame["follow"], frame["follow"])
            self._draw_hud_badge(f"ECM VIEW  ·  {self.zoom:.1f}×  ·  {follow_txt}")

            # Header status pills
            if frame["fault"]:
                self._set_pill(self.run_box, self.run_lbl, "● 护栏锁止", THEME["danger"], THEME["danger_bg"], "#662A2E")
            elif paused:
                self._set_pill(self.run_box, self.run_lbl, "● 已暂停", THEME["warning"], THEME["warning_bg"], "#524220")
            else:
                self._set_pill(self.run_box, self.run_lbl, "● 运行中", THEME["ok"], THEME["ok_bg"], "#214A31")

            if frame["recording"]:
                self._set_pill(
                    self.rec_box, self.rec_lbl,
                    f"● REC · {frame['steps']:04d} 帧",
                    THEME["danger"], THEME["danger_bg"], "#662A2E",
                )
            else:
                self._set_pill(
                    self.rec_box, self.rec_lbl,
                    f"录制待机 · {frame['steps']:04d} 帧",
                    THEME["text_muted"], THEME["surface_alt"], THEME["border"],
                )

            # Eval reference card
            score = frame["score"]
            self.cut_val.configure(text=f"{score.cut_mm:.1f}")
            self.strain_val.configure(text=f"{score.median_strain:.3f}")
            self.torn_val.configure(
                text=str(score.torn),
                fg=THEME["danger"] if score.torn else THEME["text"],
            )
            self.steps_val.configure(text=f"{frame['steps']:04d}")
            self._draw_progress(score.cut_mm)

            code = frame["decision"]
            if code == "ok" and not frame["fault"]:
                self._set_pill(self.guard_box, self.guard_lbl, "ok", THEME["ok"], THEME["ok_bg"], "#214A31")
            else:
                self._set_pill(self.guard_box, self.guard_lbl, code, THEME["danger"], THEME["danger_bg"], "#662A2E")

            # Mode & assist tiles
            self._style_tile(self.mode_tiles["trans"], not frame["wrist"])
            self._style_tile(self.mode_tiles["wrist"], bool(frame["wrist"]))
            for key, pair in self.goal_tiles.items():
                self._style_tile(pair, frame["goal"] == key)
            for key, pair in self.follow_tiles.items():
                self._style_tile(pair, frame["follow"] == key)
        else:
            self._draw_progress(0.0)

        # Floating status overlay card when inactive
        notice = (
            "正在加载专用仿真场景…" if not frame
            else "护栏已锁止 · 按 F5 重置会话" if frame["fault"]
            else "已暂停 · 按空格键继续" if paused
            else ""
        )
        accent = THEME["danger"] if (error or (frame and frame["fault"])) else THEME["accent"]
        if error or closing:
            notice = str(error) if error else "正在保存录制并安全退出…"
        if notice:
            cw = min(max(260, w - 80), 460)
            ch = 68
            cx, cy = w / 2, h / 2
            c.create_rectangle(
                cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2,
                fill=THEME["surface"], outline="#3F444C", width=1,
            )
            c.create_rectangle(
                cx - cw / 2, cy - ch / 2, cx - cw / 2 + 3, cy + ch / 2,
                fill=accent, outline="",
            )
            c.create_text(
                cx + 4, cy, text=notice, fill=THEME["text"],
                width=cw - 40, font=(FONT_UI, 12, "bold"),
            )


def launch(args):
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("Tk display unavailable. Use --offline --smoke --record DIR") from exc

    view = ConsoleWindow(root, offline=args.offline)
    keys, stop, updates = Keys(), Event(), Queue(maxsize=2)
    thread = Thread(target=worker, args=(args, keys, stop, updates))
    frame = error = None
    switches = set()

    def redraw():
        view.render(frame, paused=keys.paused, error=error, closing=stop.is_set())

    def press(event):
        k = key_name(event.keycode)
        if k in ("v", "c"):
            if k not in switches:
                switches.add(k)
                if k == "v":
                    view.overlay = not view.overlay
                else:
                    view.zoom = {1.0: 1.5, 1.5: 2.0, 2.0: 1.0}[view.zoom]
                redraw()
        else:
            keys.press(k)
            if k in ("space", "escape"):
                redraw()

    def release(event):
        k = key_name(event.keycode)
        switches.discard(k)
        keys.release(k)

    def blur(event):
        switches.clear()
        keys.blur()
        redraw()

    def close():
        keys.blur()
        stop.set()
        redraw()

    def refresh():
        nonlocal frame, error
        try:
            while True:
                value = updates.get_nowait()
                if isinstance(value, Exception):
                    error = value
                else:
                    frame = value
                redraw()
        except Empty:
            pass
        if stop.is_set() and not thread.is_alive():
            root.destroy()
        else:
            root.after(30, refresh)

    root.bind("<KeyPress>", press)
    root.bind("<KeyRelease>", release)
    root.bind("<FocusOut>", blur)
    view.screen.bind("<Configure>", lambda event: redraw())
    root.protocol("WM_DELETE_WINDOW", close)
    thread.start()
    try:
        refresh()
        root.mainloop()
    finally:
        stop.set()
        thread.join()
    if error:
        raise RuntimeError(str(error)) from error
    return 0
