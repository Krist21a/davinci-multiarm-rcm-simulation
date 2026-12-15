"""Time an unmarked ECM observation and shadow solve. No optical result is applied to the scene."""
from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import phase4_work_crosscheck as cross
from phase4_work_crosscheck import (fast, pair, refresh, entry, sag, read, write, require, sha,
                                    ROOT, trial as previous)
from run_phase4_sag_refresh import base, DATA, SLOTS, KEYS
import phase4_camera_packet as packet

ID = 'phase4_work_exposure_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '9aa75dee5cdb3577f5be034728bb0e9b1fa17ff3431ac408a51ab0372a9db468'
HOME = ROOT/'validation/task'/ID
OUT = DATA/ID
STAGE = DATA/(ID+'_stage')
PHASES = ('initial','lens','render','rgb','depth','noise','sync','binding','estimate','final')


def registration():
    protocol = read(SPEC)
    require(sha(SPEC) == PIN and protocol['id'] == ID and protocol['n'] == 2
            and protocol['slots'] == SLOTS and protocol['seed_base'] == 4149540,'wrong exposure plan')
    with previous.layout():
        start,batch = previous.registration()
    prior = start['protocol']
    require(all(protocol[k] == prior[k] for k in ('reference','qualification_plan','spatial','range',
            'timing','hold','forecast','slots','n','levels_um','hold_ticks','follow_ticks','dt_s',
            'large_mm','mechanics','resources')), 'different passive motion')
    tests = [previous.HOME/'estimates/summary.json',fast.HOME/'summary.json',cross.HOME/'summary.json']
    for k,p in zip(('refresh','overlap','transfer'),tests,strict=True):
        require(sha(p) == protocol[k] and read(p)['passed'] and not read(p)['qualification'],
                'unverified predecessor')
    require(protocol['delay'] == read(fast.SPEC)['delay'] and
            read(tests[0])['capture'] == sha(previous.HOME/'finish.json'), 'different refresh baseline')
    sources = cross.setup()['sources']
    require(all(k not in sources or sources[k] == h for k,h in start['sources'].items()),'conflicting sources')
    files = [Path(__file__),SPEC,Path(cross.__file__),Path(packet.__file__),Path(base.parent.sensor.__file__),
             previous.HOME/'finish.json',previous.HOME/'start.json',*tests]
    start['sources'].update(sources)
    start['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    start['protocol'] = protocol
    require(all(sha(ROOT/k) == v for k,v in start['sources'].items()),'changed fixture')
    return start,batch


@contextmanager
def layout(registered):
    with patch.multiple(base, SPEC=SPEC, PIN=PIN, OUT=OUT, STAGE=STAGE, HOME=HOME,
                        registration=lambda:registered):
        yield


class CameraClock:
    """Observe RPC durations without substituting an image, range sample or camera setting."""
    def __init__(self, sim):
        self.sim = sim
        self.times = {}

    def __getattr__(self,name):
        return getattr(self.sim,name)

    def timed(self, key, func, *args):
        require(key not in self.times,'duplicate acquisition')
        start = perf_counter_ns()
        value = func(*args)
        self.times[key] = perf_counter_ns()-start
        return value

    def handleVisionSensor(self, camera):
        return self.timed('render',self.sim.handleVisionSensor,camera)

    def getVisionSensorImg(self, camera):
        return self.timed('rgb',self.sim.getVisionSensorImg,camera)

    def getVisionSensorDepth(self, camera, mode):
        return self.timed('depth',self.sim.getVisionSensorDepth,camera,mode)

    def acquire(self, camera, rng):
        convert = packet.sensor_arrays
        def measure(*args):
            return self.timed('noise',convert,*args)
        with patch.object(packet,'sensor_arrays',measure):
            return packet.acquire(self,camera,'work',rng)


def validate_clock(ns, timing):
    require(set(ns) == {*PHASES,'total'} and all(type(v) is int and v > 0 for v in ns.values())
            and sum(ns[k] for k in PHASES) == ns['total'],'clock gap')
    inner = timing['ns']
    require(set(inner) == {'wall','sensors','original','assisted'}
            and all(type(v) is int and v > 0 for v in inner.values())
            and inner['wall'] == inner['sensors']+inner['original']+inner['assisted']
            and inner['wall'] <= ns['estimate']
            and all(0. <= timing[k] <= inner['sensors']/1.e6 for k in ('edge_ms','blade_ms')),
            'unaccounted exposure time')


def infer(stream, camera, arrays, token, stamp, q):
    solve = pair.depth.estimate
    captured = {}
    def record(config,photo,joints,station,baseline):
        require(not captured,'repeated solve')
        result = solve(config,photo,joints,station,baseline)
        captured.update(photo=photo,baseline=baseline,estimate=result)
        return result
    with patch.object(pair.depth,'estimate',record):
        timing = fast.measure_overlap(stream,camera,arrays,token,stamp,q,token,stamp)
    require(timing['image'] == timing['pixels'] == token and timing['stamp'] == stamp
            and captured['photo']['digest'] == token, 'pixel mismatch')
    return dict(timing=timing,**captured)


def stationary(sim,port,stamp,q,jaws):
    current = sim.getSimulationTime()
    require(current == stamp and np.array_equal(q,port.q())
            and np.array_equal(jaws,port.grip()) and port.closed() and not port.closures,
            'camera or cutter advanced during observation')
    return current


def exposure(t, rng, stream, camera):
    start = perf_counter_ns()
    w,port = t.w,t.port
    sim = w.sim
    require(not w.markers and port.closed() and not port.closures and port.safe()
            and np.allclose(w.target_of(w.view),t.plan['views']['ecm_work'],rtol=0.,atol=1.e-6),
            'unverified closed WORK exposure')
    stamp,q,jaws = sim.getSimulationTime(),port.q().copy(),port.grip().copy()
    initial = perf_counter_ns()
    meter = CameraClock(sim)
    clock,arrays = meter.acquire(w.cam,rng)
    acquired = perf_counter_ns()
    require(clock == stamp,'asynchronous camera')
    stationary(sim,port,stamp,q,jaws)
    synced = perf_counter_ns()
    for a in arrays:
        a.flags.writeable = False
    token = entry.pixel_digest(arrays)
    bound = perf_counter_ns()
    observation = infer(stream,camera,arrays,token,stamp,q)
    solved = perf_counter_ns()
    final_stamp = stationary(sim,port,stamp,q,jaws)
    finish = perf_counter_ns()
    lens = acquired-initial-sum(meter.times.values())
    ns = dict(initial=initial-start,lens=lens,**meter.times,sync=synced-acquired,binding=bound-synced,
              estimate=solved-bound,final=finish-solved,total=finish-start)
    validate_clock(ns,observation['timing'])
    return arrays,stamp,q,jaws,dict(observation,host_ns=ns,stamp=stamp,finished_stamp=final_stamp,
                                   joints=q.tolist(),jaws=jaws.tolist())


class PassiveCapture:
    def __init__(self,batch,camera):
        self.camera = camera
        model = sag.reach.constants()
        calibration = read(cross.check.CAL)['stations']
        self.streams = {s:pair.Stream(model,calibration[str(batch['probes'][s]['yaw_deg'])],None,None)
                        for s in SLOTS}

    def __call__(self,t,log,role,rng,spec):
        w = t.w
        slot = w.args.challenge
        require(role == 'work' and tuple(spec['views'][role]) == packet.VIEWS[role]
                and w.far == packet.FAR and spec['sigma_m'] == packet.SIGMA and slot in self.streams
                and w.args.out.resolve() == OUT/slot,'wrong camera configuration')
        name = KEYS[len(log['captures'])]
        folder = w.args.out/'shadow'
        if not log['captures']:
            folder.mkdir(exist_ok=False)
            log['shadow'] = {}
        arrays,stamp,q,jaws,record = exposure(t,rng,self.streams[slot],self.camera)
        # Commit the measurement before obtaining camera transforms or physical audit arrays.
        dest = folder/(name+'.json')
        write(dest,dict(record,slot=slot,key=name))
        log['shadow'][name] = sha(dest)
        rgb,depth,valid = arrays
        path = w.args.out/(name+'.npz')
        with path.open('xb') as stream:
            np.savez_compressed(stream,rgb=rgb,depth=depth,valid=valid)
        pin = sha(path)
        rotation,translation = w.camera()
        width,_,angle = packet.VIEWS[role]
        log['captures'][name] = dict(sha256=pin,closed=True,stamp=stamp,role=role,
                                    focal=width*.5/np.tan(np.deg2rad(angle/2)),
                                    cam_R=rotation.tolist(),cam_t=translation.tolist())
        side = w.args.out/'scoring'/path.name
        with w.truth.purpose('scoring'), side.open('xb') as stream:
            np.savez_compressed(stream,nodes=w.nodes(),edges=w.call('tissueConstraints'),q=q,
                                tcp=base.parent.sensor.cut.grip.matrix(w,w.cutter+'_tcp'),grip=jaws,
                                frame_sha256=pin,stamp=stamp)
        log['scoring_sidecars'][name] = dict(sha256=sha(side))
        return name


def verify(pin):
    done = read(OUT/'finish.json')
    require(pin == sha(OUT/'finish.json') and sha(OUT/'start.json') == done['start']
            and list(done['slots']) == SLOTS and read(OUT/'start.json') == registration()[0],
            'changed live registration')
    files = {}
    for slot in SLOTS:
        folder = OUT/slot
        with base.first.layout():
            require(base.fixture.verify_slot(folder,slot) == done['slots'][slot], 'changed trial')
        records = read(folder/'run.json')['shadow']
        require(list(records) == KEYS and all(sha(folder/'shadow'/(k+'.json')) == v
                                              for k,v in records.items()),'incomplete shadow collection')
        files[slot] = records
    return dict(start=done['start'],capture=pin,files=files)


def run(args):
    require(base.fixture.capacity() > 512. and not OUT.exists() and not STAGE.exists(),
            'insufficient additional space or existing trial')
    registered = registration()
    with fast.overlap.channel(*entry.archive.constants()) as camera:
        shadow = PassiveCapture(registered[1],camera)
        with layout(registered), patch.object(base.parent.sensor,'capture',shadow):
            base.run(args)
    lock = verify(sha(OUT/'finish.json'))
    write(OUT/'shadow-lock.json',lock)
    print('shadow lock',sha(OUT/'shadow-lock.json'),flush=True)


if __name__ == '__main__':
    run(base.pilot.parser().parse_args())
