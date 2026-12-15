"""Compare complete, same-step endoscope exposures without re-opening any images."""
import math
from statistics import median

import phase4_camera_shutter as shutter
from phase4_camera_shutter import VIEWS,require

METHODS = ('mapped','shutter')
COUNT = 20
SEED = 4149640


def after_qualification(events,pin):
    """Allow the standalone bench only after the registered supervisor has terminated."""
    if not events or events[-1].get('phase') == 'started':
        raise ValueError('qualification is still active or its terminal record is missing')
    require(events and all(e['part'] == 'qualification' for e in events))
    require(all(type(e['time_ns']) is int and e['time_ns'] > 0 for e in events))
    require(all(a['time_ns'] < b['time_ns'] for a,b in zip(events,events[1:])))
    i = 0
    for action in ('verify','acquire','predict','audit'):
        require(len(events) >= i+2)
        begin,end = events[i:i+2]
        require(begin['action'] == end['action'] == action and begin['phase'] == 'started')
        i += 2
        if end['phase'] == 'error':
            require(len(events) == i and type(end['code']) is int and end['code'] != 0)
            return
        require(end['phase'] == 'finished' and end['schedule'] == pin)
    require(len(events) == i+1 and events[-1]['action'] == 'gate' and events[-1]['phase'] == 'finished'
            and len(bytes.fromhex(events[-1]['receipt'])) == 32)


def order(index):
    return METHODS if index//2%2 == 0 else METHODS[::-1]


def original(role,index):
    other = 'work' if role == 'review' else 'review'
    w,h,_ = VIEWS[other if index%2 else role]
    return dict(width=w,height=h,angle=math.radians(28),omit=False)


def host_budget(measurements):
    """Time left for a single sensor round trip if all other logged costs stay unchanged."""
    require(len(measurements) == 18)
    keys = {'initial','lens','render','rgb','depth','noise','sync','binding','estimate','final'}
    available = []
    for row in measurements:
        require(set(row) == keys | {'total'} and all(type(v) is int and v > 0 for v in row.values())
                and row['total'] == sum(row[k] for k in keys))
        remaining = row['total']-sum(row[k] for k in ('lens','render','rgb','depth'))
        available.append(100_000_000-remaining)
    return dict(insufficient_even_if_free=sum(x < 0 for x in available),
                median_left_ms=median(available)/1.e6,available_ns=available)


def compare(rows,clock):
    before,after = [[row['readings'][method][clock] for row in rows] for method in METHODS]
    def stats(ns):
        return dict(first_ms=ns[0]/1.e6,min_ms=min(ns)/1.e6,median_ms=median(ns)/1.e6,
                    max_ms=max(ns)/1.e6,within_100=sum(t <= 100_000_000 for t in ns),
                    within_200=sum(t <= 200_000_000 for t in ns))
    def difference(x,y):
        savings = [a-b for a,b in zip(x,y,strict=True)]
        return dict(n=len(x),faster=sum(s > 0 for s in savings),median_saving_ms=median(savings)/1.e6,
                    lower_median=median(y) < median(x),mapped=stats(x),shutter=stats(y))
    total = difference(before,after)
    sizes = {name:difference(before[i::2],after[i::2]) for i,name in enumerate(('same','changed'))}
    passed = total['faster'] >= 16 and total['lower_median'] and all(v['lower_median'] for v in sizes.values())
    return dict(**total,by_size=sizes,passed=passed)


def summarize(rows):
    require(len(rows) == COUNT*2)
    seen = set()
    sensor = rows[0]['sensor']
    require(type(sensor) is int and sensor >= 0)
    for i,row in enumerate(rows):
        role = ('work','review')[i%2]
        idx = i//2
        readings = row['readings']
        require(row['sensor'] == sensor and (row['role'],row['index'],row['seed']) == (role,idx,SEED+i)
                and tuple(readings) == order(idx) and abs(row['stamp']-(i+1)*.05) < 1.e-8
                and .01 < row['depth_span_m'] <= .30 and row['colour_span'] > 0
                and row['bytes_equal'] is True)
        for item in readings.values():
            reply = item['reply']
            shutter.validate(reply,sensor,row['stamp'],i+1,role)
            require(shutter.matches(reply['before'],original(role,idx))
                    and shutter.matches(reply['after'],item['restored'])
                    and all(type(item[k]) is int for k in ('sensor_ns','host_ns'))
                    and 0 < item['sensor_ns'] < item['host_ns'])
        for name in ('native','noisy','rng'):
            h = readings['mapped'][name]
            require(len(h) == 64 and len(bytes.fromhex(h)) == 32 and h not in seen
                    and h == readings['shutter'][name])
            seen.add(h)
    by_role = {}
    for role in VIEWS:
        subset = [r for r in rows if r['role'] == role]
        values = {k:compare(subset,k+'_ns') for k in ('sensor','host')}
        by_role[role] = dict(**values,passed=all(c['passed'] for c in values.values()))
    return dict(pairs=len(rows),exposures=len(rows)*2,views=by_role,
                passed=all(v['passed'] for v in by_role.values()),component_only=True,
                online_control=False,motion_authority=False,qualification=False,real_time_claim=False)
