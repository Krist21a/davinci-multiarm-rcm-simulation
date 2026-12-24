"""Private CoppeliaSim process and a disposable copy of the verified scene."""
from contextlib import contextmanager
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for sub in ('build', 'task'):
    sys.path.insert(0, str(ROOT / 'scripts' / sub))
from simtools import ARTICULATED_SCENE, connect, read_json, stop_simulation
from sim_world import SimWorld

DEFAULT_EXE = Path(os.environ.get('COPPELIASIM_ROOT',
                                  r'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu')) / 'coppeliaSim.exe'


def listening(port):
    with socket.socket() as s:
        s.settimeout(.15)
        return s.connect_ex(('127.0.0.1', port)) == 0


@contextmanager
def dedicated(exe=DEFAULT_EXE, port=25670, cancelled=lambda: False):
    if not Path(exe).is_file():
        raise FileNotFoundError(f'找不到 CoppeliaSim，请指定 --exe。{exe}')
    if not 1024 <= port <= 65515 or any(listening(p) for p in (port, port + 20)):
        raise RuntimeError(f'端口 {port} 或 {port+20} 不可用，请更换 --port')
    with tempfile.TemporaryDirectory(prefix='scope-') as stage:
        args = SimpleNamespace(host='127.0.0.1', port=port, timeout=15, stage_dir=stage,
                               scene=ARTICULATED_SCENE)
        env = dict(os.environ, COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX=f'_teleop_{port}')
        # The simulator must be able to create its profile even on a read-only workstation.
        env['APPDATA'] = stage
        cmd = [str(exe), '-h', f'-GzmqRemoteApi.rpcPort={port}', f'-GwsRemoteApi.port={port+20}']
        logfile = Path(stage) / 'sim.log'
        with logfile.open('wb') as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                    env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            client = sim = None
            try:
                deadline = time.monotonic() + 55
                while not listening(port):
                    if cancelled():
                        raise InterruptedError()
                    if proc.poll() is not None or time.monotonic() > deadline:
                        tail = logfile.read_bytes()[-1200:].decode('utf-8', errors='replace')
                        raise RuntimeError(f'CoppeliaSim 启动失败 (exit={proc.poll()})\n{tail}')
                    time.sleep(.2)
                client, sim = connect(args)
                yield client, sim, args
            finally:
                try:
                    if sim is not None and proc.poll() is None:
                        stop_simulation(client, sim)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                    try:
                        proc.wait(5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(5)
                    proc.stdin.close()
                    if client is not None:
                        client.socket.close(linger=0)
                        client.context.term()


def load(session):
    cfg = read_json(ROOT / 'config' / 'task' / 'cut_task.json')
    cfg['perception'].update(markers=False, exclude_tcp_marker=True)
    world = SimWorld(*session, cfg, mode='full')
    ok, msg = world.check_roles()
    if not ok or not world.home():
        raise RuntimeError(msg or '场景归位失败')
    return world


def optics(w, degrees):
    angle = math.radians(degrees)
    s = w.sim
    s.setObjectFloatParam(w.cam, s.visionfloatparam_perspective_angle, angle)
    w.f = .5 * w.W / math.tan(.5 * s.getObjectFloatParam(w.cam, s.visionfloatparam_perspective_angle))


def rgb(w):
    w.sim.handleVisionSensor(w.cam)
    raw, size = w.sim.getVisionSensorImg(w.cam)
    return Image.frombytes('RGB', tuple(size), bytes(raw)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
