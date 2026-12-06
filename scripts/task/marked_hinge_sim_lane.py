from contextlib import contextmanager
import os
from pathlib import Path
import socket
import subprocess
import time


def listening(port):
    with socket.socket() as s:
        s.settimeout(.25)
        return s.connect_ex(('127.0.0.1',port))==0


@contextmanager
def dedicated(exe,port,logfile):
    assert port in range(24780,24784)
    pair=(port,port+20)
    if any(listening(p) for p in pair):raise RuntimeError('reserved port in use')
    env=dict(os.environ,COPPELIASIM_USER_SETTINGS_FOLDER_SUFFIX=f'_marked_m7_{port}')
    with Path(logfile).open('xb') as log:
        proc=subprocess.Popen([str(exe),'-h',f'-GzmqRemoteApi.rpcPort={port}',f'-GwsRemoteApi.port={port+20}'],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,env=env)
        record=dict(pid=proc.pid,ports=list(pair),exited=False,ports_free=False)
        try:
            deadline=time.monotonic()+120
            while not listening(port):
                if proc.poll() is not None or time.monotonic()>deadline:raise RuntimeError('dedicated simulator unavailable')
                time.sleep(.5)
            yield record
        finally:
            try:
                if proc.poll() is None:proc.terminate()
                try:proc.wait(12)
                except subprocess.TimeoutExpired:proc.kill();proc.wait(12)
            finally:
                proc.stdin.close();record['exited']=proc.poll() is not None
                record['ports_free']=not any(listening(p) for p in pair)
                if not record['exited'] or not record['ports_free']:raise RuntimeError('dedicated cleanup failed')
