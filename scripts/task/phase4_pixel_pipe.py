"""Transfer unmodified native sensor buffers from a disposable local simulator."""
from contextlib import contextmanager
from pathlib import Path
import secrets
import time

SOURCE = Path(__file__).with_suffix('.lua')


def check(ok):
    if not ok:
        raise ValueError('invalid native camera transfer')


def unpack(parts,token,sequence,width,height):
    check(len(parts) == 3 and parts[0] == f'{token}/{sequence}/{width}/{height}'.encode('ascii')
          and all(type(p) is bytes for p in parts) and len(parts[1]) == width*height*3
          and len(parts[2]) == width*height*4)
    return parts[1],parts[2]


class Receiver:
    def __init__(self,sim,script,pull):
        self.sim,self.script,self.pull = sim,script,pull
        self.sequence = 0
        self.failed = False

    def fetch(self,sensor,stamp,width,height):
        check(not self.failed)
        self.failed = True
        self.sequence += 1
        token = secrets.token_hex(16)
        when,number = self.sim.callScriptFunction('pipeFetch',self.script,sensor,token,
                                                   self.sequence,width,height)
        check(when == stamp and number == self.sequence and self.pull.poll(3000))
        pair = unpack(self.pull.recv_multipart(),token,number,width,height)
        check(not self.pull.poll(0) and self.sim.getSimulationTime() == stamp)
        self.failed = False
        return pair


@contextmanager
def channel(sim):
    """Owned by one host and one isolated instance. No endpoints outside the local machine."""
    import zmq
    check(sim.getSimulationState() == sim.simulation_stopped)
    with zmq.Context() as ctx, ctx.socket(zmq.PULL) as pull:
        pull.setsockopt(zmq.LINGER,0)
        pull.setsockopt(zmq.RCVHWM,2)
        pull.setsockopt(zmq.MAXMSGSIZE,2560*1920*4)
        pull.setsockopt(zmq.RCVTIMEO,3000)
        port = pull.bind_to_random_port('tcp://127.0.0.1')
        script = sim.createScript(sim.scripttype_customization,SOURCE.read_text(encoding='utf8'),0,'lua')
        try:
            deadline = time.monotonic()+10.
            while True:
                try:
                    ready = sim.callScriptFunction('pipeReady',script)
                    break
                except Exception:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.1)
            check(ready is True and sim.callScriptFunction('pipeOpen',script,port) is True)
            yield Receiver(sim,script,pull)
        finally:
            sim.removeObjects([script])
