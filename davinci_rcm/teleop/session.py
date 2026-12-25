"""Own a private headless simulator process. Never attach to an existing port."""

import os
import shutil
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from ..sim import CoppeliaBackend, OfflineBackend


def _listening(port):
    with socket.socket() as sock:
        sock.settimeout(.15)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def executable(explicit):
    if explicit:
        return Path(explicit).resolve(strict=True)
    for key in ("COPPELIASIM_ROOT", "COPPELIASIM_HOME"):
        if os.environ.get(key):
            return (Path(os.environ[key]) / "coppeliaSim.exe").resolve(strict=True)
    found = shutil.which("coppeliaSim")
    if not found:
        raise FileNotFoundError("Set COPPELIASIM_ROOT or pass --exe, or use --offline")
    return Path(found)


@contextmanager
def dedicated(args, stop, *, root=None):
    if args.offline:
        backend = OfflineBackend(root=root)
        try:
            yield backend
        finally:
            backend.close()
        return
    exe, port = executable(args.exe), args.port
    if not exe.is_file() or not 1024 <= port <= 65515:
        raise ValueError("Invalid simulator executable or port")
    if any(_listening(p) for p in (port, port + 20)):
        raise RuntimeError(f"Dedicated ports {port} and {port + 20} must both be free")
    with tempfile.TemporaryDirectory(prefix="davinci-") as stage:
        env = dict(os.environ, APPDATA=stage, COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX=f"_teleop_{port}")
        command = [str(exe), "-h", f"-GzmqRemoteApi.rpcPort={port}", f"-GwsRemoteApi.port={port+20}"]
        backend = CoppeliaBackend(host="127.0.0.1", port=port, timeout=15, stage_dir=stage,
                                  teleop=True, root=root)
        with (Path(stage) / "sim.log").open("wb") as log:
            proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                deadline = time.monotonic() + 55
                while not _listening(port):
                    if stop.wait(.15):
                        raise InterruptedError("Startup cancelled")
                    if time.monotonic() >= deadline or proc.poll() is not None:
                        raise RuntimeError(f"Dedicated simulator failed to start on port {port}")
                if proc.poll() is not None:
                    raise RuntimeError("Dedicated simulator exited")
                try:
                    yield backend
                finally:
                    backend.close()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                proc.stdin.close()
