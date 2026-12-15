"""Cross camera statistics and full RGB-D transfer methods at a fixed simulation stamp."""
import math
from pathlib import Path
from statistics import median
import sys
from time import monotonic,perf_counter_ns,sleep

import numpy as np

import phase4_camera_local as local
import run_phase4_pixel_pipe_v2 as earlier
from run_phase4_pixel_pipe_v2 import (ROOT,DATA,old,packet,pipe,check,pilot,read,sha,write,fingerprint)

sys.path.insert(0,str(ROOT/'scripts/analysis'))
import verify_phase4_camera_local as build
from verify_phase4_camera_local import ID,SPEC,PIN,BUILD

HOME = ROOT/'validation/task'/ID
OUT = DATA/ID
BINARY = 'b11cdd0f505b4a38480b88c8fca92cfbeab09ccf21d9355f7da23cd2f78bd69f'
METHODS = ['loopback','mapped']
MODES = ['statistics','omit']


def registration():
    cfg = read(SPEC)
    control = earlier.HOME/'summary.json'
    work = HOME.parent/'phase4_native_work_v1/audit/summary.json'
    snap = read(BUILD/'summary.json')
    start = read(BUILD/'start.json')
    check(sha(SPEC) == PIN and cfg['id'] == ID and sha(BUILD/'summary.json') == BINARY
          and snap['start'] == sha(BUILD/'start.json') and start['sources'] == build.sources()
          and start['protocol'] == PIN and snap['binary'] == sha(BUILD/local.DLL)
          and snap['cases'] == [dict(width=w,height=h,bytes=w*h*7,exact=True,rejected=4)
                                for w,h in local.SIZES],'build not verified')
    check(sha(control) == cfg['previous'] and read(control)['passed']
          and sha(work) == cfg['native'] and read(work)['comparison']['equivalent']
          and earlier.registration() == read(earlier.HOME/'start.json')
          and cfg['qualification_plan'] == sha(old.fixture.PLAN) and cfg['repeat'] == 10
          and cfg['views'] == {k:list(v) for k,v in packet.VIEWS.items()},'changed control')
    sources = dict(read(earlier.HOME/'start.json')['sources'],**build.sources())
    for f in (control,work,earlier.HOME/'start.json',Path(__file__)):
        sources[f.relative_to(ROOT).as_posix()] = sha(f)
    check(all(sha(ROOT/k) == v for k,v in sources.items()),'changed camera code')
    return dict(sources=sources,protocol=cfg,build=BINARY,module=snap['binary'])


def order(index,ordinal):
    return METHODS if (index//2+ordinal)%2 == 0 else METHODS[::-1]


def sample(sim,channels,sensor,role,index,mode,ordinal,stamp):
    width,height,angle = packet.VIEWS[role]
    flag = mode == 'omit'
    sim.setBoolProperty(sensor,'omitPacket1',flag)
    check(sim.getBoolProperty(sensor,'omitPacket1') is flag and
          abs(sim.getObjectFloatParam(sensor,sim.visionfloatparam_perspective_angle)
              -math.radians(angle)) < 1.e-6,'camera setting not applied')
    start = perf_counter_ns()
    sim.handleVisionSensor(sensor)
    ns = dict(render=perf_counter_ns()-start)
    frames,serial = {},{}
    methods = order(index,ordinal)
    for name in methods:
        reader = channels[name]
        start = perf_counter_ns()
        frames[name] = reader.fetch(sensor,stamp,width,height)
        ns[name] = perf_counter_ns()-start
        serial[name] = reader.sequence
    check(frames['loopback'] == frames['mapped'] and sim.getSimulationTime() == stamp
          and sim.getBoolProperty(sensor,'omitPacket1') is flag
          and list(sim.getVisionSensorRes(sensor)) == [width,height],'changed buffers or time')
    return dict(mode=mode,serial=serial,order=methods,ns=ns),frames


def pair(sim,channels,shape,sensor,role,index):
    sim.setObjectPosition(shape,[.0016*(index-4.5),.0011*(index%3-1),1.125+.0008*index])
    sim.step()
    stamp = sim.getSimulationTime()
    modes = MODES if index%2 == 0 else MODES[::-1]
    initial = sim.getBoolProperty(sensor,'omitPacket1')
    measurements,images = {},{}
    try:
        for i,mode in enumerate(modes):
            measurements[mode],images[mode] = sample(sim,channels,sensor,role,index,mode,i,stamp)
    finally:
        sim.setBoolProperty(sensor,'omitPacket1',initial)
    check(sim.getSimulationTime() == stamp and sim.getBoolProperty(sensor,'omitPacket1') is initial
          and images['statistics'] == images['omit'],'render changed pixels or clock')
    rgb,z = images['statistics']['loopback']
    depth = np.frombuffer(z,'<f4')
    span = float(np.ptp(depth))
    check(np.isfinite(depth).all() and .01 < span <= packet.FAR
          and np.any(np.ptp(np.frombuffer(rgb,np.uint8).reshape(-1,3)[::131],axis=0)>0),
          'flat or nonfinite image')
    seed = 4149580+2*index+int(role == 'review')
    for mode,record in measurements.items():
        native,noisy = {},{}
        for key,frame in images[mode].items():
            native[key] = fingerprint(frame)
            arrays = packet.sensor_arrays(role,*frame,np.random.default_rng(seed))
            noisy[key] = fingerprint(packet.packet(role,arrays))
        record.update(native=native,noisy=noisy)
    return dict(role=role,index=index,seed=seed,stamp=stamp,initial=initial,depth_range_m=span,
                measurements=measurements)


def bench(sim,pin):
    check(sim.getSimulationState() == sim.simulation_stopped,'unexpected clock')
    shape = sim.createPrimitiveShape(sim.primitiveshape_cuboid,[.018,.014,.01],0)
    sim.setObjectInt32Param(shape,sim.shapeintparam_static,1)
    sensors = {}
    for role,(width,height,angle) in packet.VIEWS.items():
        h = sim.createVisionSensor(1+2+4+64+128,[width,height,0,0],
                                   [.002,.30,math.radians(angle),.01,0.,0.,.15,.25,.40,0.,0.])
        sim.setObjectPosition(h,[0.,0.,1.])
        sensors[role] = h
    rows = []
    with pipe.channel(sim) as loopback, local.channel(sim,BUILD/local.DLL,pin) as mapped:
        readers = dict(loopback=loopback,mapped=mapped)
        sim.setStepping(True)
        sim.setBoolParam(sim.boolparam_realtime_simulation,False)
        sim.startSimulation()
        try:
            for i in range(10):
                for role in ('work','review'):
                    row = pair(sim,readers,shape,sensors[role],role,i)
                    write(OUT/(role+'_'+str(i)+'.json'),row)
                    rows.append(row)
                    print('compared',role,i,flush=True)
        finally:
            sim.stopSimulation()
            deadline = monotonic()+15.
            while sim.getSimulationState() != sim.simulation_stopped:
                check(monotonic()<deadline,'simulator not stopped')
                sleep(.03)
    return rows


def stats(left,right,minimum):
    def describe(series):
        return dict(first_ms=series[0]/1.e6,minimum_ms=min(series)/1.e6,
                    median_ms=median(series)/1.e6,maximum_ms=max(series)/1.e6,
                    within_100ms=sum(t <= 100_000_000 for t in series),
                    within_200ms=sum(t <= 200_000_000 for t in series))
    diff = [a-b for a,b in zip(left,right,strict=True)]
    faster = sum(x > 0 for x in diff)
    return dict(n=len(diff),before=describe(left),after=describe(right),faster=faster,
                paired_saving_ms=median(diff)/1.e6,passed=faster >= minimum and median(right)<median(left))


def summarize(rows):
    check([(r['role'],r['index']) for r in rows] == [(role,i) for i in range(10)
          for role in ('work','review')],'incomplete order')
    seen = set()
    for number,row in enumerate(rows):
        index = row['index']
        shots = row['measurements']
        check(row['seed'] == 4149580+number and type(row['initial']) is bool
              and .01 < row['depth_range_m'] <= packet.FAR
              and abs(row['stamp']-.05*(number+1)) < 1.e-8
              and list(shots) == (MODES if index%2 == 0 else MODES[::-1]),'bad capture')
        for i,(mode,m) in enumerate(shots.items()):
            check(m['mode'] == mode and m['order'] == order(index,i)
                  and m['serial'] == dict.fromkeys(METHODS,2*number+i+1)
                  and set(m['ns']) == {'render',*METHODS}
                  and all(type(ns) is int and ns > 0 for ns in m['ns'].values()),'unpaired times')
        for kind in ('native','noisy'):
            h = shots['statistics'][kind]['loopback']
            check(len(h) == 64 and len(bytes.fromhex(h)) == 32 and h not in seen
                  and all(m[kind] == dict.fromkeys(METHODS,h) for m in shots.values()),
                  'different or repeated camera pixels')
            seen.add(h)
    roles = {}
    for role in ('work','review'):
        groups = [r['measurements'] for r in rows if r['role'] == role]
        full,omit = [[g[k]['ns'] for g in groups] for k in MODES]
        all_times = [shot['ns'] for g in groups for shot in g.values()]
        values = dict(transfer=stats([t['loopback'] for t in all_times],[t['mapped'] for t in all_times],16),
                      render=stats([t['render'] for t in full],[t['render'] for t in omit],8),
                      combined=stats([t['render']+t['loopback'] for t in full],
                                     [t['render']+t['mapped'] for t in omit],8))
        roles[role] = dict(**values,passed=all(v['passed'] for v in values.values()))
    return dict(roles=roles,positions=len(rows),renders=2*len(rows),transfers=4*len(rows),
                passed=all(v['passed'] for v in roles.values()))


def run(args):
    check(args.host == '127.0.0.1' and args.port == old.PORTS[0] and args.workers == 1
          and args.launch_simulator.is_file() and args.out.resolve() == OUT and OUT.resolve() == OUT
          and not OUT.exists() and old.fixture.capacity() > 160.
          and not any(old.fixture.original.lane.listening(p) for p in old.PORTS),'occupied lane or storage')
    plan = registration()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',plan)
    with old.isolated(args.launch_simulator,args.port,OUT/'simulator.log') as instance:
        client,sim = old.base.connect(args)
        try:
            rows = bench(sim,plan['module'])
        finally:
            client.socket.close(linger=0)
            client.context.term()
    check(instance['exited'] and instance['ports_free'] and registration() == plan,'incomplete cleanup')
    check(rows == [read(OUT/(role+'_'+str(i)+'.json')) for i in range(10)
                   for role in ('work','review')],'changed comparison')
    write(OUT/'pairs.json',rows)
    report = dict(**summarize(rows),instance=instance,start=sha(OUT/'start.json'),pairs=sha(OUT/'pairs.json'),
                  camera_only=True,qualification=False,online_control=False,real_time_claim=False)
    write(OUT/'summary.json',report)
    print('summary',sha(OUT/'summary.json'),report['passed'])


if __name__ == '__main__':
    run(pilot.parser().parse_args())
