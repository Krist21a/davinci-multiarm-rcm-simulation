"""Matched shutter experiment after the current qualification process has finished."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import sys
from time import monotonic,perf_counter_ns,sleep

import numpy as np

import phase4_camera_shutter as shutter
from phase4_camera_shutter import local

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'/k) for k in ('analysis','vision')]
import phase4_shutter_check as paired
import phase4_camera_packet as packet

ID = 'phase4_camera_shutter_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = '49d284f5d9f5ab7b7345a8346822b0d4e5ac54a10af8f7847b368f3a7ce42010'
SCHEDULE = ROOT/'validation/task/phase4_projected_qualification_v3/schedule.json'
EVENTS = Path('F:/davinci_m5_learn/phase4_projected_run_v3/events.jsonl')


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(arrays):
    digest = sha256()
    for array in arrays:
        digest.update(array)
    return digest.hexdigest()


def supervisor(path):
    """Refuse early, before loading the simulator dependencies or creating a directory."""
    start = json.loads(path.with_name('start.json').read_bytes())
    source = Path(__file__).with_name('run_phase4_projected_cohort.py')
    schedule = sha256(SCHEDULE.read_bytes()).hexdigest()
    check(start['schedule'] == schedule == json.loads(SPEC.read_bytes())['cohort']
          and start['driver'] == sha256(source.read_bytes()).hexdigest(),'wrong supervisor')
    raw = path.read_bytes()
    paired.after_qualification([json.loads(s) for s in raw.splitlines()],schedule)
    return sha256(raw).hexdigest()


def registration():
    import run_phase4_camera_local as control
    from run_phase4_camera_local import read,sha
    plan = read(SPEC)
    meta = control.registration()
    previous = control.HOME/'summary.json'
    check(sha(SPEC) == PIN and plan['id'] == ID and plan['seed_base'] == paired.SEED
          and plan['positions'] == paired.COUNT and plan['sigma_m'] == packet.SIGMA
          and shutter.VIEWS == packet.VIEWS and plan['views'] == {k:list(v) for k,v in packet.VIEWS.items()}
          and plan['cohort'] == sha(SCHEDULE) and plan['control'] == sha(previous)
          and meta == read(control.HOME/'start.json') and read(previous)['passed']
          and read(previous)['pairs'] == sha(control.HOME/'pairs.json'),'changed shutter protocol')
    paths = [SPEC,Path(__file__),Path(control.__file__),Path(shutter.__file__),shutter.LUA,
             Path(paired.__file__),control.HOME/'start.json',previous,control.HOME/'pairs.json',SCHEDULE]
    for name in ('mapped','noise'):
        summary = control.HOME.parent/('phase4_'+name+'_work_v1')/'audit/summary.json'
        check(sha(summary) == plan[name] and not read(summary)['passed'],'changed host latency evidence')
        paths.append(summary)
    pins = dict(meta['sources'])
    pins.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    check(all(sha(ROOT/k) == h for k,h in pins.items()),'changed camera code')
    return dict(protocol=plan,module=meta['module'],sources=pins)


def lens(sim,sensor):
    w,h = sim.getVisionSensorRes(sensor)
    return dict(width=w,height=h,angle=sim.getObjectFloatParam(sensor,sim.visionfloatparam_perspective_angle),
                omit=sim.getBoolProperty(sensor,'omitPacket1'))


def baseline(reader,sensor,stamp,role):
    """Same mapped transfer, using the separate host-side setting and render calls."""
    sim = reader.sim
    w,h,angle = packet.VIEWS[role]
    key = sim.visionfloatparam_perspective_angle
    check(sim.getSimulationTime() == stamp,'late baseline')
    before = lens(sim,sensor)
    try:
        sim.setObjectFloatParam(sensor,key,math.radians(angle))
        sim.setIntArray2Property(sensor,'resolution',[w,h])
        try:
            sim.setBoolProperty(sensor,'omitPacket1',True)
            during = lens(sim,sensor)
            check(shutter.matches(during,dict(width=w,height=h,angle=math.radians(angle),omit=True))
                  and sim.getSimulationTime() == stamp,'wrong lens')
            output = sim.handleVisionSensor(sensor)
            count = output[0] if isinstance(output,(tuple,list)) else output
            check(type(count) is int and count >= 0,'failed render')
        finally:
            sim.setBoolProperty(sensor,'omitPacket1',before['omit'])
            check(sim.getBoolProperty(sensor,'omitPacket1') is before['omit'],'failed restoration')
        data = reader.fetch(sensor,stamp,w,h)
    finally:
        try:
            sim.setObjectFloatParam(sensor,key,before['angle'])
        finally:
            sim.setIntArray2Property(sensor,'resolution',[before['width'],before['height']])
    reply = dict(sensor=sensor,stamp=stamp,serial=reader.sequence,before=before,during=during,
                 after=lens(sim,sensor))
    shutter.validate(reply,sensor,stamp,reader.sequence,role)
    check(sim.getSimulationTime() == stamp,'clock advanced')
    return data,reply


class Draw:
    def __init__(self,pool,rng,role):
        w,h,_ = packet.VIEWS[role]
        self.shape = h,w
        self.sample = pool.submit(rng.standard_normal,self.shape,dtype=np.float32)
        self.used = False

    def standard_normal(self,shape,dtype):
        check(not self.used and shape == self.shape and dtype is np.float32,'invalid noise request')
        self.used = True
        return self.sample.result()


def capture(reader,method,sensor,role,stamp,rng):
    """Time from submission of the only depth draw through the normalized packet hash."""
    start = perf_counter_ns()
    with ThreadPoolExecutor(max_workers=1) as pool:
        noise = Draw(pool,rng,role)
        issued = perf_counter_ns()
        if method == 'mapped':
            data,reply = baseline(reader,sensor,stamp,role)
        else:
            check(method == 'shutter','unknown reader')
            data,reply = reader.capture(sensor,stamp,role)
        elapsed = perf_counter_ns()-issued
        arrays = packet.packet(role,packet.sensor_arrays(role,*data,noise))
        check(noise.used,'no depth noise')
    digest = fingerprint(arrays)
    host = perf_counter_ns()-start
    return data,arrays,dict(sensor_ns=elapsed,host_ns=host,reply=reply,noisy=digest)


def position(sim,readers,shape,sensor,role,i):
    seed = paired.SEED+2*i+int(role == 'review')
    state = paired.original(role,i)
    sim.setObjectFloatParam(sensor,sim.visionfloatparam_perspective_angle,state['angle'])
    sim.setIntArray2Property(sensor,'resolution',[state['width'],state['height']])
    sim.setBoolProperty(sensor,'omitPacket1',state['omit'])
    sim.setObjectPosition(shape,[.0011*(i-9.5),.001*(i%3-1),1.115+.0005*i])
    sim.step()
    stamp = sim.getSimulationTime()
    readings,native,packets = {},{},{}
    for method in paired.order(i):
        check(shutter.matches(lens(sim,sensor),state) and sim.getSimulationTime() == stamp,
              'changed starting lens or time')
        rng = np.random.default_rng(seed)
        data,arrays,result = capture(readers[method],method,sensor,role,stamp,rng)
        restored = lens(sim,sensor)
        check(shutter.matches(restored,state) and sim.getSimulationTime() == stamp,'lens or time drift')
        shutter.validate(result['reply'],sensor,stamp,seed-paired.SEED+1,role)
        random_state = json.dumps(rng.bit_generator.state,sort_keys=True,allow_nan=False).encode()
        readings[method] = dict(result,native=fingerprint(data),restored=restored,
                                rng=sha256(random_state).hexdigest())
        native[method],packets[method] = data,arrays
    check(native['shutter'] == native['mapped'] and all(
          a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
          for a,b in zip(packets['mapped'],packets['shutter'],strict=True))
          and readings['mapped']['rng'] == readings['shutter']['rng'],'camera comparison failed')
    depth = np.frombuffer(native['mapped'][1],'<f4')
    check(np.isfinite(depth).all(),'invalid raw depth')
    return dict(role=role,index=i,stamp=stamp,sensor=sensor,seed=seed,readings=readings,
                bytes_equal=True,depth_span_m=float(np.ptp(depth)),
                colour_span=int(np.ptp(packets['mapped'][0].reshape(-1,3)[::131],axis=0).max()))


def bench(sim,pin,out):
    from run_phase4_camera_local import BUILD,write
    check(sim.getSimulationState() == sim.simulation_stopped,'unexpected clock')
    shape = sim.createPrimitiveShape(sim.primitiveshape_cuboid,[.018,.014,.01],0)
    sim.setObjectInt32Param(shape,sim.shapeintparam_static,1)
    sensor = sim.createVisionSensor(1+2+4+64+128,[1920,1440,0,0],
                                  [.002,packet.FAR,math.radians(28),.01,0.,0.,.15,.25,.40,0.,0.])
    sim.setObjectPosition(sensor,[0.,0.,1.])
    rows = []
    module = BUILD/local.DLL
    with local.channel(sim,module,pin) as mapped,shutter.channel(sim,module,pin) as proposed:
        readers = dict(mapped=mapped,shutter=proposed)
        sim.setStepping(True)
        sim.setBoolParam(sim.boolparam_realtime_simulation,False)
        sim.startSimulation()
        try:
            for i in range(paired.COUNT):
                for role in ('work','review'):
                    row = position(sim,readers,shape,sensor,role,i)
                    write(out/(role+'_'+str(i)+'.json'),row)
                    rows.append(row)
                    print('paired',i,role,flush=True)
        finally:
            sim.stopSimulation()
            deadline = monotonic()+15.
            while sim.getSimulationState() != sim.simulation_stopped:
                check(monotonic()<deadline,'simulator not stopped')
                sleep(.03)
    return rows


def run(args):
    ledger = supervisor(EVENTS)
    from run_phase4_camera_local import DATA,old,read,sha,write
    OUT = DATA/ID
    check(args.host == '127.0.0.1' and args.port == old.PORTS[0] and args.workers == 1
          and args.launch_simulator.is_file() and args.out.resolve() == OUT and OUT.resolve() == OUT
          and not OUT.exists() and shutil.disk_usage(DATA).free > 12.5*2**30
          and not any(old.fixture.original.lane.listening(p) for p in old.PORTS),'occupied lane or storage')
    plan = registration()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',dict(plan,supervisor=ledger))
    with old.isolated(args.launch_simulator,args.port,OUT/'simulator.log') as instance:
        client,sim = old.base.connect(args)
        try:
            rows = bench(sim,plan['module'],OUT)
        finally:
            client.socket.close(linger=0)
            client.context.term()
    check(instance['exited'] and instance['ports_free'] and registration() == plan
          and supervisor(EVENTS) == ledger and read(OUT/'start.json') == dict(plan,supervisor=ledger),
          'incomplete cleanup or input change')
    check(rows == [read(OUT/(role+'_'+str(i)+'.json')) for i in range(paired.COUNT)
                   for role in ('work','review')],'changed comparison')
    write(OUT/'pairs.json',rows)
    report = dict(**paired.summarize(rows),instance=instance,start=sha(OUT/'start.json'),pairs=sha(OUT/'pairs.json'))
    write(OUT/'summary.json',report)
    print('summary',sha(OUT/'summary.json'),report['passed'])


if __name__ == '__main__':
    supervisor(EVENTS)
    from run_phase4_camera_local import pilot
    run(pilot.parser().parse_args())
