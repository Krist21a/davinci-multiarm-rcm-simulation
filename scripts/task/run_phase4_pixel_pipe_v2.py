"""Repeat the matched sensor transfer experiment in the actual stepped clock mode."""
import math
from pathlib import Path
from statistics import median
from time import monotonic,perf_counter_ns,sleep
from unittest.mock import patch

import numpy as np

import run_phase4_pixel_pipe as old
from run_phase4_pixel_pipe import (ROOT,DATA,check,read,sha,write,packet,pipe,normal,fingerprint,
                                   METHODS,pilot,summarize as original_summary)

ID = 'phase4_pixel_pipe_v2'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'b73643fa1ec3e65b989c295497f89670c696aa7dfc4eebeaf73c87f9ad896ac3'
OUT = DATA/ID
HOME = ROOT/'validation/task'/ID


def registration():
    cfg,earlier = read(SPEC),read(old.SPEC)
    summary = old.HOME/'summary.json'
    previous = read(summary)
    check(sha(SPEC) == PIN and sha(old.SPEC) == old.PIN and sha(summary) == cfg['previous']
          and previous['pairs'] == sha(old.HOME/'pairs.json') and not previous['passed']
          and previous['start'] == sha(old.HOME/'start.json') and cfg['id'] == ID
          and all(cfg[k] == earlier[k] for k in earlier if k not in ('id','scope')),
          'different benchmark')
    sources = read(old.HOME/'start.json')['sources']
    check(all(sha(ROOT/k) == pin for k,pin in sources.items()),'changed transport')
    for file in (SPEC,Path(__file__),summary,old.HOME/'start.json',old.HOME/'pairs.json'):
        sources[file.relative_to(ROOT).as_posix()] = sha(file)
    return dict(protocol=cfg,sources=sources)


def summarize(rows):
    result = original_summary(rows)
    for i,r in enumerate(rows):
        check(abs(r['stamp']-.05*(i+1)) < 1.e-8 and type(r['clock_ns']) is int and r['clock_ns'] > 0,
              'missing step or baseline clock')
    previous = {r['native']['pipe'] for r in read(old.HOME/'pairs.json')}
    check(not previous.intersection(r['native']['pipe'] for r in rows),'unchanged test images')
    return dict(result,clock_median_ms=median(r['clock_ns'] for r in rows)/1.e6)


def pair(sim,reader,shape,sensor,role,i):
    width,height,angle = packet.VIEWS[role]
    sim.setObjectPosition(shape,[.0018*(i-4.5),.001*(i%3-1),1.1205+.001*i])
    sim.step()
    start = perf_counter_ns()
    stamp = sim.getSimulationTime()
    clock_ns = perf_counter_ns()-start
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
    check(sim.getSimulationTime() == stamp and sim.getSimulationState() != sim.simulation_stopped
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
                stamp=stamp,clock_ns=clock_ns,depth_range_m=float(np.ptp(depth)),seed=seed,noisy=packed,
                native={m:fingerprint(images[m]) for m in METHODS})


def bench(sim):
    check(sim.getSimulationState() == sim.simulation_stopped,'unexpected simulation')
    shape = sim.createPrimitiveShape(sim.primitiveshape_cuboid,[.018,.014,.01],0)
    sim.setObjectInt32Param(shape,sim.shapeintparam_static,1)
    sensors = {}
    for role,(width,height,angle) in packet.VIEWS.items():
        h = sim.createVisionSensor(1+2+4+64+128,[width,height,0,0],
                                   [.002,.30,math.radians(angle),.01,0.,0.,.15,.25,.40,0.,0.])
        sim.setObjectPosition(h,[0.,0.,1.])
        sensors[role] = h
    rows = []
    with pipe.channel(sim) as reader:
        sim.setStepping(True)
        sim.setBoolParam(sim.boolparam_realtime_simulation,False)
        sim.startSimulation()
        try:
            for i in range(10):
                for role in ('work','review'):
                    row = pair(sim,reader,shape,sensors[role],role,i)
                    write(OUT/(role+'_'+str(i)+'.json'),row)
                    rows.append(row)
                    print('paired',role,i,flush=True)
        finally:
            sim.stopSimulation()
            deadline = monotonic()+15.
            while sim.getSimulationState() != sim.simulation_stopped:
                check(monotonic() < deadline,'simulator not stopped')
                sleep(.03)
    return rows


if __name__ == '__main__':
    with patch.multiple(old,OUT=OUT,registration=registration,bench=bench,summarize=summarize):
        old.run(pilot.parser().parse_args())
