"""Tk runs only on the main thread. RPC, recording and finalization stay on one worker."""

from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic

from PIL import Image

from .console import Console
from .controls import Keys, key_name
from .session import dedicated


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


def launch(args):
    import tkinter as tk
    from PIL import ImageTk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("Tk display unavailable. Use --offline --smoke --record DIR") from exc
    root.title("da Vinci RCM   /   双手遥操作训练台")
    root.geometry("1160x760")
    root.minsize(960, 660)
    root.configure(bg="#0d1923")
    keys, stop, updates = Keys(), Event(), Queue(maxsize=2)
    thread = Thread(target=worker, args=(args, keys, stop, updates))
    frame = error = None
    overlay, zoom = True, 1.
    switches = set()

    def label(parent, text, size=11, color="#c6d5df", **options):
        return tk.Label(parent, text=text, fg=color, bg=parent["bg"], justify="left",
                        font=("Microsoft YaHei UI", size), **options)

    top = tk.Frame(root, bg="#122634", padx=18, pady=12)
    top.pack(fill="x")
    label(top, "RCM    /    双手遥操作", 15, "#f4f9fc").pack(side="left")
    label(top, "合成轨道 · 离线" if args.offline else "CoppeliaSim · 练习", 11, "#8ee8d2").pack(side="left", padx=24)
    rec = label(top, "准备中")
    rec.pack(side="right")
    bottom = label(root, "非解剖试片  ·  模型应变非实测组织力  ·  M3 解剖定位受阻  ·  无临床安全宣称", 10)
    bottom.pack(side="bottom", pady=10)
    side = tk.Frame(root, bg="#122634", padx=18, pady=16)
    side.pack(side="right", fill="y", padx=(0, 16), pady=(16, 0))
    mode = label(side, "等待场景", 13, "#80e7d0")
    mode.pack(anchor="w")
    stats = label(side, "", 11)
    stats.pack(anchor="w", pady=12)
    for title, guide in (
        ("双手", "WASD / IJKL    平移\nQE / UO    进退      F / H    开合\nG    左钳靠近参考点      R / T    牵拉\nTab    腕部切换      Shift    精调"),
        ("辅助钳与镜头", "0 停止   1 夹持   2 补拉   3 释放\n方向键移动      4 双手   5 剪刀   6 回中\nV 标注开关      C 显示缩放"),
        ("会话", "空格 运行 / 暂停      Esc 暂停\nF9 录制 / 暂停录制      F5 暂停后重置"),
    ):
        label(side, title, 11, "#8cafce").pack(anchor="w", pady=(12, 4))
        label(side, guide, 10).pack(anchor="w")
    screen = tk.Canvas(root, bg="#050d15", highlightthickness=0)
    screen.pack(fill="both", expand=True, padx=16, pady=(16, 0))

    def draw():
        screen.delete("all")
        w, h = screen.winfo_width(), screen.winfo_height()
        if frame:
            img = Image.fromarray(frame["rgb"])
            scale = min(w / img.width, h / img.height) * zoom
            photo = ImageTk.PhotoImage(img.resize((max(1, int(img.width * scale)),
                                                   max(1, int(img.height * scale)))))
            screen.photo = photo
            x0, y0 = (w - photo.width()) / 2, (h - photo.height()) / 2
            screen.create_image(x0, y0, image=photo, anchor="nw")
            if overlay:
                for name, point in frame["marks"].items():
                    if point is None:
                        continue
                    x, y = x0 + scale * point[0], y0 + scale * point[1]
                    screen.create_oval(x-6, y-6, x+6, y+6, outline="#ffe493", width=2)
                    screen.create_text(x+10, y-12, text=name, anchor="w", fill="#ffe493")
            score = frame["score"]
            rec.configure(text=("● 录制" if frame["recording"] else "录制暂停") + f"    {frame['steps']} 帧",
                          fg="#ff988a" if frame["recording"] else "#c6d5df")
            mode.configure(text=f"{'腕部' if frame['wrist'] else '平移'}   /   {frame['goal']}   /   {frame['follow']}")
            stats.configure(text=f"评测参考   {score.cut_mm:.1f} mm     撕裂 {score.torn}\n"
                                 f"应变 {score.median_strain:.3f}     护栏 {frame['decision']}\n"
                                 f"标注 {'开' if overlay else '关'}  ·  仅供操作员参考")
        notice = ("加载专用场景…" if not frame else "护栏锁止 · F5 重置" if frame["fault"]
                  else "已暂停 · 空格继续" if keys.paused else "")
        if error or stop.is_set():
            notice = str(error) if error else "正在保存并关闭…"
        if notice:
            screen.create_rectangle(0, h/2-50, w, h/2+50, fill="#102434", outline="")
            screen.create_text(w/2, h/2, text=notice, fill="#f5cf96", width=max(100, w-50),
                               font=("Microsoft YaHei UI", 13))

    def press(event):
        nonlocal overlay, zoom
        k = key_name(event.keycode)
        if k in ("v", "c"):
            if k not in switches:
                switches.add(k)
                if k == "v":
                    overlay = not overlay
                else:
                    zoom = {1.: 1.5, 1.5: 2., 2.: 1.}[zoom]
                draw()
        else:
            keys.press(k)
            if k in ("space", "escape"):
                draw()

    def release(event):
        k = key_name(event.keycode)
        switches.discard(k)
        keys.release(k)

    def blur(event):
        switches.clear()
        keys.blur()
        draw()

    def close():
        keys.blur()
        stop.set()
        draw()

    def refresh():
        nonlocal frame, error
        try:
            while True:
                value = updates.get_nowait()
                if isinstance(value, Exception):
                    error = value
                else:
                    frame = value
                draw()
        except Empty:
            pass
        if stop.is_set() and not thread.is_alive():
            root.destroy()
        else:
            root.after(30, refresh)

    root.bind("<KeyPress>", press)
    root.bind("<KeyRelease>", release)
    root.bind("<FocusOut>", blur)
    screen.bind("<Configure>", lambda event: draw())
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
