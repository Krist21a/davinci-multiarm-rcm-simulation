"""Measure a single native paired-buffer read at each passive unmarked WORK shutter."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import run_phase4_sag_settle as control
from run_phase4_sag_settle import camera, base, ROOT, DATA, SLOTS, KEYS, check, read, sha
import run_phase4_pixel_pipe_v2 as stepped
import phase4_pixel_pipe as pipe

ID = 'phase4_native_work_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '12f2229a9b44d388e79b3027b19ee8f3186eb54302a8b00c1a0700d4234a773e'
HOME = ROOT/'validation/task'/ID
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')


def registration():
    cfg = read(SPEC)
    parent,bench = control.HOME/'audit',stepped.HOME
    old,transfer = read(parent/'summary.json'),read(bench/'summary.json')
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['paired_control'] == control.ID
          and cfg['previous'] == sha(parent/'summary.json') and old['matched'] == old['spatial'] == 18
          and not old['passed'] and not old['qualification'] and cfg['transport'] == sha(bench/'summary.json')
          and transfer['transport_only'] and transfer['passed'] and transfer['matched'] == 20
          and transfer['start'] == sha(bench/'start.json') and transfer['pairs'] == sha(bench/'pairs.json')
          and read(bench/'start.json') == stepped.registration(), 'wrong baselines')
    start,batch = control.registration()
    check(start == read(control.HOME/'start.json')
          and all(cfg[k] == v for k,v in start['protocol'].items() if k not in ('id','previous')),
          'changed capture protocol')
    start['sources'].update(read(bench/'start.json')['sources'])
    for path in (SPEC,Path(__file__),control.HOME/'start.json',control.HOME/'finish.json',
                 control.HOME/'shadow-lock.json',parent/'summary.json',parent/'scores.json',
                 bench/'summary.json',bench/'start.json',bench/'pairs.json',
                 ROOT/'scripts/analysis/phase4_sag_settle.py'):
        start['sources'][path.relative_to(ROOT).as_posix()] = sha(path)
    start['protocol'] = cfg
    return start,batch


class NativeClock(control.OverlappedClock):
    """One synchronous call supplies both buffers to the unchanged camera converter."""
    def __init__(self,sim,receiver):
        super().__init__(sim)
        check(receiver.sim is sim and not receiver.failed,'wrong simulator')
        self.receiver = receiver
        self.pending = None

    def getVisionSensorImg(self,sensor):
        check('render' in self.times and self.pending is None,'missing render or pending exposure')
        width,height,_ = camera.packet.VIEWS['work']
        stamp = self.sim.getSimulationTime()
        rgb,depth = self.timed('rgb',self.receiver.fetch,sensor,stamp,width,height)
        self.pending = (sensor,depth,width,height)
        return rgb,[width,height]

    def getVisionSensorDepth(self,sensor,mode):
        def take():
            check(self.pending is not None and self.pending[0] == sensor and mode == 1,
                  'unmatched depth transfer')
            _,data,width,height = self.pending
            self.pending = None
            return data,[width,height]
        return self.timed('depth',take)


class Capture(camera.PassiveCapture):
    def __call__(self,t,log,role,rng,spec):
        reader = t.w.receiver
        idx = len(log['captures'])
        check(reader.sequence == idx and not reader.failed,'out of order shutter')
        with patch.object(camera,'CameraClock',lambda sim:NativeClock(sim,reader)):
            name = super().__call__(t,log,role,rng,spec)
        check(not reader.failed and reader.sequence == idx+1 and name == KEYS[idx],
              'missing native transfer')
        log.setdefault('native_serials',{})[name] = reader.sequence
        return name


@contextmanager
def instruments():
    """Install only on the new disposable scene, while stopped, and close before teardown."""
    owner = base.parent.joint.base
    stop = owner.stop_simulation
    sessions = {}

    class NativeWorld(base.UNCUT.UncutWorld):
        def start(self):
            key = id(self.sim)
            check(not sessions,'concurrent sensor')
            stack = sessions[key] = ExitStack()
            self.receiver = stack.enter_context(pipe.channel(self.sim))
            super().start()

    def finish(client,sim,*args,**kwargs):
        try:
            return stop(client,sim,*args,**kwargs)
        finally:
            stack = sessions.pop(id(sim),None)
            if stack is not None:
                stack.close()

    with patch.object(base.UNCUT,'UncutWorld',NativeWorld),patch.object(owner,'stop_simulation',finish):
        try:
            yield
        finally:
            for stack in sessions.values():
                stack.close()


def verify(pin):
    registered = registration()
    with patch.multiple(camera,OUT=OUT,registration=lambda:registered):
        lock = camera.verify(pin)
    for slot in SLOTS:
        serials = read(OUT/slot/'run.json')['native_serials']
        check(list(serials) == KEYS and list(serials.values()) == list(range(1,10)),
              'missing native sequence')
    return lock


def run(args):
    registered = registration()
    with (patch.multiple(control,SPEC=SPEC,PIN=PIN,OUT=OUT,STAGE=STAGE,HOME=HOME,
                         registration=lambda:registered),patch.object(camera,'PassiveCapture',Capture),
          instruments()):
        control.run(args)
    check(verify(sha(OUT/'finish.json')) == read(OUT/'shadow-lock.json'),'changed seal')
    print('verified native',sha(OUT/'shadow-lock.json'),flush=True)


if __name__ == '__main__':
    run(base.pilot.parser().parse_args())
