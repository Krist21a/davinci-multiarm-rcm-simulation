"""Passive WORK shutter. Overlap only work on the current frame, never simulator calls."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
from time import perf_counter_ns

import numpy as np

from run_phase4_camera_shutter import Draw, check, packet, shutter

PHASES = ('initial','capture','conversion','sync','binding','estimate','final')


def readonly(a):
    a = np.ascontiguousarray(a)
    a.flags.writeable = False
    return a


def prefix(color):
    """Start the canonical RGB, metric depth, validity digest while depth is being formed."""
    w,h,_ = packet.VIEWS['work']
    rgb = readonly(np.frombuffer(color,np.uint8).reshape(h,w,3)[::-1])
    return rgb,sha256(memoryview(rgb).cast('B'))


def suffix(first,depth,valid):
    rgb,digest = first.result()
    for a in (depth,valid):
        digest.update(memoryview(a).cast('B'))
    return rgb,digest.hexdigest()


def convert(pool,raw,draw):
    color,meters = raw
    w,h,_ = packet.VIEWS['work']
    check(type(color) is type(meters) is bytes and len(color) == w*h*3 and len(meters) == w*h*4,
          'invalid native buffers')
    first = pool.submit(prefix,color)
    # Keep the original row order, float32 arithmetic and both validity tests unchanged.
    _,depth,valid = packet.sensor_arrays('work',color,meters,draw)
    check(draw.used,'missing depth noise')
    depth,valid = readonly(depth),readonly(valid)
    return first,depth,valid,pool.submit(suffix,first,depth,valid)


def validate_clock(ns,timing):
    check(set(ns) == {*PHASES,'total'} and all(type(n) is int and n > 0 for n in ns.values())
          and sum(ns[k] for k in PHASES) == ns['total'],'incomplete host clock')
    inner = timing['ns']
    check(set(inner) == {'wall','sensors','original','assisted'}
          and all(type(n) is int and n > 0 for n in inner.values())
          and inner['wall'] == inner['sensors']+inner['original']+inner['assisted']
          and inner['wall'] <= ns['estimate']
          and all(0. <= timing[k] <= inner['sensors']/1.e6 for k in ('edge_ms','blade_ms')),
          'unaccounted solver time')


def exposure(t,rng,stream,camera):
    """Same passive interface as run_phase4_work_exposure.exposure, with a separate clock schema."""
    import run_phase4_work_exposure as original
    return measure(t,rng,stream,camera,original)


def measure(t,rng,stream,camera,original):
    start = perf_counter_ns()
    w,port = t.w,t.port
    reader = w.receiver
    try:
        sim,sensor = w.sim,w.cam
        check(not camera.failed and not reader.failed and reader.sim is sim
              and w.far == packet.FAR and shutter.VIEWS['work'] == packet.VIEWS['work']
              and not w.markers and port.closed() and not port.closures and port.safe()
              and np.allclose(w.target_of(w.view),t.plan['views']['ecm_work'],rtol=0.,atol=1.e-6),
              'unverified WORK exposure')
        stamp,q,jaws = sim.getSimulationTime(),port.q().copy(),port.grip().copy()
        check(type(stamp) in (float,int) and math.isfinite(stamp) and stamp >= 0.
              and stamp > reader.stamp and stamp > stream.stamp and q.shape == (6,) and jaws.shape == (2,)
              and np.isfinite(q).all() and np.isfinite(jaws).all(),'invalid initial readback')
        q.flags.writeable = jaws.flags.writeable = False
        serial = reader.sequence+1
        initial = perf_counter_ns()
        with ThreadPoolExecutor(max_workers=1) as pool:
            draw = Draw(pool,rng,'work')
            raw,reply = reader.capture(sensor,stamp,'work')
            shutter.validate(reply,sensor,stamp,serial,'work')
            check(reader.sequence == serial and reader.stamp == stamp and not reader.failed,
                  'incomplete shutter')
            captured = perf_counter_ns()
            first,depth,valid,pending = convert(pool,raw,draw)
            del raw
            converted = perf_counter_ns()
            check(original.stationary(sim,port,stamp,q,jaws) == stamp and w.cam == sensor
                  and w.receiver is reader and not w.markers,'stale shutter')
            synced = perf_counter_ns()
            rgb,_ = first.result()
            arrays = packet.packet('work',(rgb,depth,valid))
            bound_rgb,token = pending.result()
            check(arrays[0] is bound_rgb and arrays[1] is depth and arrays[2] is valid
                  and all(not v.flags.writeable for v in arrays),'replaced packet')
        bound = perf_counter_ns()
        observation = original.infer(stream,camera,arrays,token,stamp,q)
        solved = perf_counter_ns()
        final_stamp = original.stationary(sim,port,stamp,q,jaws)
        timing = observation['timing']
        check(final_stamp == stamp == timing['stamp'] == stream.stamp
              and timing['image'] == timing['pixels'] == observation['photo']['digest'] == token
              and not camera.failed and not reader.failed and reader.sequence == serial
              and reader.stamp == stamp and w.cam == sensor and w.receiver is reader
              and not w.markers,'unbound observation')
        finish = perf_counter_ns()
        times = (start,initial,captured,converted,synced,bound,solved,finish)
        ns = {k:b-a for k,a,b in zip(PHASES,times[:-1],times[1:],strict=True)}
        ns['total'] = finish-start
        validate_clock(ns,timing)
        return arrays,stamp,q,jaws,dict(observation,host_ns=ns,shutter=reply,stamp=stamp,
                                      finished_stamp=final_stamp,joints=q.tolist(),jaws=jaws.tolist())
    except BaseException:
        reader.failed = camera.failed = True
        raise
