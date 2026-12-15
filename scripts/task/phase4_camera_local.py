"""Single-frame local copy for the two registered markerless ECM resolutions (Windows)."""
from contextlib import contextmanager
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import secrets
import time

ROOT = Path(__file__).resolve().parents[2]
LUA = Path(__file__).with_suffix('.lua')
SOURCE = ROOT/'src/endoscope/phase4_camera_local.cpp'
DLL = 'phase4camera.dll'
SIZES = ((1920,1440),(2560,1920))


def check(ok):
    if not ok:
        raise ValueError('invalid local camera response')


class Buffer:
    def __init__(self,width,height):
        check((width,height) in SIZES)
        self.size = width*height
        self.key = secrets.token_hex(16)
        self.mapping = SharedMemory(name='P4_RGBD_'+self.key,create=True,size=64+7*self.size)
        self.pending = None

    def request(self):
        check(self.pending is None)
        nonce = secrets.token_hex(16)
        check(self.key != nonce)
        self.mapping.buf[:64] = (self.key+nonce).encode('ascii')
        self.pending = nonce
        return self.key,nonce

    def receive(self):
        check(self.pending is not None)
        nonce,self.pending = self.pending,None
        view = self.mapping.buf
        check(view[:64] == (nonce+self.key).encode('ascii'))
        split = 64+3*self.size
        return bytes(view[64:split]),bytes(view[split:64+7*self.size])

    def close(self):
        self.mapping.close()
        self.mapping.unlink()


class Camera:
    def __init__(self,sim,script):
        self.sim,self.script = sim,script
        self.buffers = {}
        self.sequence = 0
        self.failed = False

    def fetch(self,sensor,stamp,width,height):
        check(not self.failed)
        self.failed = True
        size = width,height
        if size not in self.buffers:
            self.buffers[size] = Buffer(*size)
        page = self.buffers[size]
        self.sequence += 1
        key,nonce = page.request()
        when,number = self.sim.callScriptFunction('localCameraRead',self.script,sensor,key,nonce,
                                                   self.sequence,width,height)
        check(when == stamp and number == self.sequence)
        pair = page.receive()
        check(self.sim.getSimulationTime() == stamp)
        self.failed = False
        return pair

    def close(self):
        self.failed = True
        for page in self.buffers.values():
            page.close()
        self.buffers.clear()


@contextmanager
def channel(sim,module,pin):
    from hashlib import sha256
    path = module.resolve().as_posix()
    check(module.name == DLL and path.isascii() and "'" not in path and '\n' not in path
          and sha256(module.read_bytes()).hexdigest() == pin
          and sim.getSimulationState() == sim.simulation_stopped)
    code = LUA.read_text(encoding='ascii').replace('@MODULE@',path)
    handle = sim.createScript(sim.scripttype_customization,code,0,'lua')
    reader = Camera(sim,handle)
    try:
        deadline = time.monotonic()+10.
        while True:
            try:
                ready = sim.callScriptFunction('localCameraReady',handle)
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.1)
        check(ready is True)
        yield reader
    finally:
        try:
            sim.removeObjects([handle])
        finally:
            reader.close()
