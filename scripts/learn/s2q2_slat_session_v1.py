from contextlib import contextmanager
import os
from pathlib import Path
import socket
import subprocess
import time
from types import SimpleNamespace
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/build'))
from simtools import connect

EXE=Path('C:/Program Files/CoppeliaRobotics/CoppeliaSimEdu/coppeliaSim.exe')
PORT=24950


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(.2)
        return sock.connect_ex(('127.0.0.1',port))==0


@contextmanager
def stopped():
    ports=(PORT,PORT+20)
    if any(listening(p) for p in ports):raise RuntimeError('reserved port busy')
    proc=subprocess.Popen([str(EXE),'-h',f'-GzmqRemoteApi.rpcPort={PORT}',f'-GwsRemoteApi.port={PORT+20}'],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT,env=dict(os.environ,COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX='_s2diag_24950'))
    client=None
    try:
        until=time.monotonic()+120
        while not listening(PORT):
            if proc.poll() is not None or time.monotonic()>until:raise TimeoutError('stopped renderer startup')
            time.sleep(.25)
        client,s=connect(SimpleNamespace(host='127.0.0.1',port=PORT,timeout=30))
        assert proc.poll() is None and s.getSimulationState()==s.simulation_stopped
        tick=s.getSimulationTime()
        yield s,proc.pid
        assert s.getSimulationState()==s.simulation_stopped and s.getSimulationTime()==tick
    finally:
        try:
            if client is not None:
                client.socket.close(linger=0);client.context.term()
        finally:
            if proc.poll() is None:proc.terminate()
            try:proc.wait(12)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(12)
            proc.stdin.close()
            assert not any(listening(p) for p in ports)
