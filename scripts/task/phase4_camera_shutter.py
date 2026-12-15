"""Atomic, single-render ECM readout. Only the acquisition host handles native arrays."""
from contextlib import contextmanager
from hashlib import sha256
import math
from pathlib import Path
import time

import phase4_camera_local as local

LUA = Path(__file__).with_suffix('.lua')
VIEWS = {'work':(1920,1440,36),'review':(2560,1920,20)}


def require(ok):
    if not ok:
        raise ValueError('invalid or stale shutter')


def valid_lens(lens):
    return (type(lens) is dict and set(lens) == {'width','height','angle','omit'}
            and all(type(lens[k]) is int and lens[k] > 0 for k in ('width','height'))
            and type(lens['angle']) in (float,int) and 0 < lens['angle'] < math.pi
            and type(lens['omit']) is bool)


def matches(a,b):
    return (valid_lens(a) and valid_lens(b) and a['width'] == b['width'] and a['height'] == b['height']
            and a['omit'] is b['omit'] and abs(a['angle']-b['angle']) < 1.e-6)


def validate(reply,sensor,stamp,sequence,role):
    w,h,angle = VIEWS[role]
    require(type(reply) is dict and set(reply) == {'sensor','stamp','serial','before','during','after'}
            and type(reply['sensor']) is int and reply['sensor'] == sensor
            and type(reply['stamp']) in (int,float) and reply['stamp'] == stamp
            and type(reply['serial']) is int and reply['serial'] == sequence
            and matches(reply['before'],reply['after'])
            and matches(reply['during'],dict(width=w,height=h,angle=math.radians(angle),omit=True)))


class Shutter:
    def __init__(self,sim,script):
        self.sim,self.script = sim,script
        self.buffers = {}
        self.sequence = 0
        self.stamp = -1
        self.failed = False

    def capture(self,sensor,stamp,role):
        require(not self.failed)
        self.failed = True
        require(role in VIEWS and type(sensor) is int and sensor >= 0 and type(stamp) in (float,int)
                and math.isfinite(stamp) and stamp >= 0. and stamp > self.stamp)
        width,height,_ = VIEWS[role]
        if role not in self.buffers:
            self.buffers[role] = local.Buffer(width,height)
        page = self.buffers[role]
        key,nonce = page.request()
        sequence = self.sequence+1
        reply = self.sim.callScriptFunction('shutterCapture',self.script,sensor,stamp,key,nonce,
                                            sequence,width,height)
        validate(reply,sensor,stamp,sequence,role)
        rgb,z = page.receive()
        require(len(rgb) == width*height*3 and len(z) == width*height*4
                and self.sim.getSimulationTime() == stamp)
        self.sequence,self.stamp = sequence,stamp
        self.failed = False
        return (rgb,z),reply

    def close(self):
        self.failed = True
        for page in self.buffers.values():
            page.close()
        self.buffers.clear()


@contextmanager
def channel(sim,module,pin):
    path = module.resolve().as_posix()
    require(module.name == local.DLL and path.isascii() and "'" not in path and '\n' not in path
            and sha256(module.read_bytes()).hexdigest() == pin
            and sim.getSimulationState() == sim.simulation_stopped)
    source = local.LUA.read_text(encoding='ascii')
    require(source.count('@MODULE@') == 1)
    script = source.replace('@MODULE@',path)+'\n'+LUA.read_text(encoding='ascii')
    handle = sim.createScript(sim.scripttype_customization,script,0,'lua')
    reader = Shutter(sim,handle)
    try:
        until = time.monotonic()+10.
        while True:
            try:
                ready = sim.callScriptFunction('localCameraReady',handle)
                break
            except Exception:
                if time.monotonic() >= until:
                    raise
                time.sleep(.1)
        require(ready is True)
        yield reader
    finally:
        try:
            sim.removeObjects([handle])
        finally:
            reader.close()
