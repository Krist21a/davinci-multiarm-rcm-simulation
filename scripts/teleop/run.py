"""Launch a local keyboard-only CoppeliaSim console, isolated from all benchmark runs."""
import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import time
import tkinter as tk
import traceback

from console import Console
from controls import Keys
from panel import Panel
from session import DEFAULT_EXE, dedicated, load


def worker(args, keys, stop, updates):
    try:
        with dedicated(args.exe, args.port, stop.is_set) as session:
            while not stop.is_set():
                updates.put(('loading', '正在加载四臂场景与校验器械'))
                w = load(session)
                if stop.is_set():
                    break
                updates.put(('loading', '正在对准片边和内窥镜'))
                console = Console(w)
                keys.enable()
                updates.put(('frame', console.last))
                while not stop.is_set():
                    cmd = keys.poll()
                    if cmd.reset:
                        break
                    if cmd.paused or console.fault:
                        stop.wait(.02)
                        continue
                    if 'h' in cmd.events and console.opened['psm2']:
                        updates.put(('busy', '合剪中，正在计算薄片形变'))
                    previous = console.last
                    frame = console.tick(cmd)
                    if frame is previous:
                        stop.wait(.02)
                    else:
                        if frame.fault:
                            keys.blur()
                        updates.put(('frame', frame))
    except InterruptedError:
        if not stop.is_set():
            updates.put(('error', '仿真被中断'))
    except Exception as exc:
        traceback.print_exc()
        updates.put(('error', f'{type(exc).__name__}  {exc}'))


class App:
    def __init__(self, root, args):
        self.root = root
        self.updates = SimpleQueue()
        self.stop = Event()
        self.keys = Keys()
        self.panel = Panel(root, self.keys, self.close)
        self.thread = Thread(target=worker, args=(args, self.keys, self.stop, self.updates))
        self.thread.start()
        self.busy = False
        self.refresh()

    def close(self):
        self.keys.blur()
        self.stop.set()
        self.root.withdraw()

    def refresh(self):
        p = self.panel
        if self.stop.is_set():
            if not self.thread.is_alive():
                self.root.destroy()
                return
            self.root.after(40, self.refresh)
            return
        while True:
            try:
                kind, value = self.updates.get_nowait()
            except Empty:
                break
            if kind == 'frame':
                if self.busy:
                    p.message = ''
                self.busy = False
                p.accept(value)
            elif kind == 'busy':
                p.message, p.until, p.dirty = value, float('inf'), True
                self.busy = True
            elif kind == 'error':
                p.error = value
                p.dirty = True
            elif kind == 'loading':
                if p.frame:
                    p.started = time.monotonic()
                p.frame, p.status, p.dirty = None, value, True
        if p.message and time.monotonic() > p.until:
            p.message, p.dirty = '', True
        if p.paused != self.keys.paused:
            p.paused, p.dirty = self.keys.paused, True
        if p.dirty or not p.frame:
            p.draw()
        self.root.after(30 if p.frame else 150, self.refresh)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, default=DEFAULT_EXE)
    parser.add_argument('--port', type=int, default=25670)
    return parser.parse_args()


def main():
    args = arguments()
    root = tk.Tk()
    app = App(root, args)
    try:
        root.mainloop()
    finally:
        app.stop.set()
        app.thread.join()
    return int(bool(app.panel.error))


if __name__ == '__main__':
    raise SystemExit(main())
