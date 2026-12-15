"""Compare native buffer transfer on the same render in a disposable simulator."""
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

import phase4_pixel_pipe as pipe
import run_phase4_entry_offset as fixture
from run_phase4_return_view import ROOT,DATA,PORTS,check,pilot,base,isolated,read,sha,write

sys.path.insert(0,str(ROOT/'scripts/vision'))
import phase4_camera_packet as packet

ID = 'phase4_pixel_pipe_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'affa346078b1e8ce57efdfb235d2fd4ebb404f059337c43fe21fa76f559d0784'
OUT = DATA/ID
HOME = ROOT/'validation/task'/ID
METHODS = ('ordinary','pipe')


def registration():
    cfg = read(SPEC)
    source = HOME.parent/'phase4_work_exposure_v2/audit/summary.json'
    check(sha(SPEC) == PIN and cfg['id'] == ID and cfg['source'] == sha(source)
          and cfg['qualification_plan'] == sha(fixture.PLAN)
          and cfg['views'] == {k:list(v) for k,v in packet.VIEWS.items()} and cfg['repeat'] == 10
          and not read(source)['passed'],'changed benchmark')
    files = [Path(__file__),SPEC,Path(pipe.__file__),pipe.SOURCE,Path(packet.__file__),
             Path(fixture.__file__),Path(fixture.original.__file__),Path(base.__file__),source]
    return dict(protocol=cfg,sources={p.relative_to(ROOT).as_posix():sha(p) for p in files})


def normal(sim,sensor,stamp,width,height):
    rgb,size = sim.getVisionSensorImg(sensor)
    depth,zsize = sim.getVisionSensorDepth(sensor,1)
    check(list(size) == list(zsize) == [width,height] and stamp == sim.getSimulationTime()
          and len(rgb) == width*height*3 and len(depth) == width*height*4,'bad ordinary frame')
    return bytes(rgb),bytes(depth)


def fingerprint(items):
    digest = sha256()
    for v in items:
        digest.update(v if isinstance(v,bytes) else np.ascontiguousarray(v))
    return digest.hexdigest()


def pair(sim,reader,shape,sensor,role,i):
    width,height,angle = packet.VIEWS[role]
    sim.setObjectPosition(shape,[.002*(i-4.5),.001*(i%3-1),1.12+.001*i])
    stamp = sim.getSimulationTime()
    start = perf_counter_ns()
    sim.handleVisionSensor(sensor)
    ns = dict(render=perf_counter_ns()-start)
    images = {}
    order = METHODS if i%2 == 0 else METHODS[::-1]
    for method in order:
        start = perf_counter_ns()
        images[method] = (normal(sim,sensor,stamp,width,height) if method == 'ordinary'
                          else reader.fetch(sensor,stamp,width,height))
        ns[method] = perf_counter_ns()-start
    check(sim.getSimulationTime() == stamp and sim.getSimulationState() == sim.simulation_stopped
          and abs(sim.getObjectFloatParam(sensor,sim.visionfloatparam_perspective_angle)
                  -math.radians(angle)) < 1.e-6 and images['ordinary'] == images['pipe'],'native mismatch')
    rgb,z = images['ordinary']
    depth = np.frombuffer(z,dtype='<f4')
    distinct = np.frombuffer(rgb,dtype=np.uint8).reshape(-1,3)
    check(np.isfinite(depth).all() and float(np.ptp(depth)) > .01
          and np.any(np.ptp(distinct[::131],axis=0) > 0),'uniform sensor')
    packed = {}
    seed = 4149560+2*i+int(role == 'review')
    for method in METHODS:
        arrays = packet.sensor_arrays(role,*images[method],np.random.default_rng(seed))
        packed[method] = fingerprint(packet.packet(role,arrays))
    check(packed['pipe'] == packed['ordinary'],'noisy packet mismatch')
    return dict(role=role,index=i,order=list(order),ns=ns,sequence=reader.sequence,
                depth_range_m=float(np.ptp(depth)),seed=seed,noisy=packed,
                native={m:fingerprint(images[m]) for m in METHODS})


def summarize(rows):
    expected = [(k,i) for i in range(10) for k in ('work','review')]
    check([(r['role'],r['index']) for r in rows] == expected,'incomplete trial')
    seen = set()
    for i,r in enumerate(rows):
        check(r['sequence'] == i+1 and r['seed'] == 4149560+i
              and r['order'] == list(METHODS if r['index']%2 == 0 else METHODS[::-1])
              and set(r['ns']) == {'render',*METHODS} and all(type(v) is int and v > 0 for v in r['ns'].values())
              and .01 < r['depth_range_m'] <= packet.FAR,'invalid observation')
        for label in ('native','noisy'):
            a,b = [r[label][m] for m in METHODS]
            check(len(a) == 64 and a == b and a not in seen,'missing, different or repeated pixels')
            seen.add(a)
    roles = {}
    for role in ('work','review'):
        times = [x['ns'] for x in rows if x['role'] == role]
        summary = {}
        for key in METHODS:
            transfers = [x[key]/1.e6 for x in times]
            shared = [(x['render']+x[key])/1.e6 for x in times]
            summary[key] = dict(first_ms=transfers[0],median_ms=median(transfers),max_ms=max(transfers),
                                with_render_median_ms=median(shared),with_render_max_ms=max(shared))
        faster = sum(t['pipe'] < t['ordinary'] for t in times)
        ok = faster >= 8 and summary['pipe']['median_ms'] < summary['ordinary']['median_ms']
        roles[role] = dict(n=len(times),faster=faster,passed=ok,**summary)
    return dict(roles=roles,matched=len(rows),passed=all(v['passed'] for v in roles.values()))


def bench(sim):
    check(sim.getSimulationState() == sim.simulation_stopped,'unexpected simulation')
    shape = sim.createPrimitiveShape(sim.primitiveshape_cuboid,[.018,.014,.01],0)
    sensors = {}
    for role,(width,height,angle) in packet.VIEWS.items():
        h = sim.createVisionSensor(1+2+4+64+128,[width,height,0,0],
                                   [.002,.30,math.radians(angle),.01,0.,0.,.15,.25,.40,0.,0.])
        sim.setObjectPosition(h,[0.,0.,1.])
        sensors[role] = h
    rows = []
    with pipe.channel(sim) as reader:
        for i in range(10):
            for role in ('work','review'):
                row = pair(sim,reader,shape,sensors[role],role,i)
                write(OUT/(role+'_'+str(i)+'.json'),row)
                rows.append(row)
                print('paired',role,i,flush=True)
    return rows


def run(args):
    check(args.host == '127.0.0.1' and args.port == PORTS[0] and args.workers == 1
          and args.launch_simulator.is_file() and args.out.resolve() == OUT and OUT.resolve() == OUT
          and not OUT.exists() and fixture.capacity() > 160.,'wrong lane or capacity')
    plan = registration()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',plan)
    with isolated(args.launch_simulator,args.port,OUT/'simulator.log') as instance:
        client,sim = base.connect(args)
        try:
            rows = bench(sim)
        finally:
            client.socket.close(linger=0)
            client.context.term()
    check(instance['exited'] and instance['ports_free'] and registration() == plan,'incomplete cleanup')
    check(rows == [read(OUT/(role+'_'+str(i)+'.json')) for i in range(10)
                   for role in ('work','review')],'changed pair')
    write(OUT/'pairs.json',rows)
    report = dict(**summarize(rows),instance=instance,start=sha(OUT/'start.json'),pairs=sha(OUT/'pairs.json'),
                  transport_only=True,qualification=False,online_control=False,real_time_claim=False)
    write(OUT/'summary.json',report)
    print('summary',sha(OUT/'summary.json'),report)


if __name__ == '__main__':
    run(pilot.parser().parse_args())
