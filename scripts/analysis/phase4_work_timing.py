"""Paired wall-clock comparison for a stationary WORK fixture on sealed exposures only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from math import ceil, isfinite
from pathlib import Path
from statistics import median

import phase4_sag_refresh as refresh
import phase4_refresh_latency as lag
import phase4_work_pair as pair
from phase4_sag_refresh import (trial, hold, sag, entry, check, lip, readers, read, write,
                                require, sha, SLOTS, KEYS)

ROOT = trial.ROOT
ID = 'phase4_work_timing_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = 'd3a7be9b5fc83c8e5fd365b793326efdca01f85a9b0cbac9825c8f48212b466f'
OUT = trial.DATA/ID
HOME = ROOT/'validation/task'/ID
METHODS = ('serial', 'parallel')


def setup():
    spec = read(SPEC)
    require(sha(SPEC) == PIN and spec['id'] == ID and spec['slots'] == SLOTS
            and spec['methods'] == list(METHODS) and spec['rounds'] == 4, 'changed experiment')
    source = refresh.HOME/'estimates/summary.json'
    old = read(source)
    require(sha(source) == spec['source'] and old['passed'] and not old['online']
            and old['spatial'] == 18 and old['capture'] == sha(refresh.OUT/'finish.json')
            and old['capture'] == sha(refresh.HOME/'finish.json')
            and sha(refresh.OUT/'start.json') == read(refresh.OUT/'finish.json')['start']
            and sha(refresh.OUT/'registration.json') == read(trial.SPEC)['reference']
            and sha(lag.HOME/'summary.json') == spec['delay'], 'different archive')
    start = read(refresh.OUT/'start.json')
    require(start['protocol'] == read(trial.SPEC) and start['slots'] == SLOTS and start['keys'] == KEYS
            and all(sha(ROOT/k) == v for k,v in start['sources'].items()), 'changed acquisition')
    for slot,record in read(refresh.OUT/'finish.json')['slots'].items():
        require(sha(refresh.OUT/slot/'run.json') == record['run'], 'changed shutter record')
    files = [Path(__file__), SPEC, source, check.CAL, trial.SPEC, sag.reach.CAL, sag.reach.DESIGN]
    for module in (pair, refresh, hold, sag, readers, entry, entry.archive, readers.seq, hold.sensor,
                   hold.sensor.bent, sag.direction, sag.direction.sensor, lip, check, check.depth,
                   pair.depth.rotation, pair.projection, pair.projection.tool_pose, hold.sensor.work,
                   hold.sensor.work.bridge, hold.sensor.work.bridge.optics, entry.seq.optics.packet, lag):
        files.append(Path(module.__file__))
    require(sha(check.CAL) == read(refresh.HOME/'optical/start.json')['calibration']
            and sha(refresh.HOME/'optical/start.json') == read(refresh.HOME/'optical/lock.json')['start']
            and sha(refresh.HOME/'optical/lock.json') == old['optical'], 'changed calibration')
    return dict(protocol=spec, sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                capture=old['capture'], optical=old['optical'], projections=old['lock'])


def order(repeat, index):
    return METHODS if (repeat+index)%2 == 0 else METHODS[::-1]


def run_slot(repeat, slot, config, edge, blade, pool):
    folder = refresh.OUT/slot
    station = lip.station(folder)
    log = read(folder/'run.json')
    streams = {name:pair.Stream(config,station,edge,blade,pool if name == 'parallel' else None)
               for name in METHODS}
    result = []
    for i,key in enumerate(KEYS):
        inputs = readers.seq.frame(folder,key,log['captures'])
        for array in inputs:
            array.flags.writeable = False
        photo = log['captures'][key]
        image = photo['sha256']
        # joint() reads only the frame binding, timestamp and q, and verifies their correspondence.
        joints = sag.reach.joint(folder,log,key,image)
        stamp = photo['stamp']
        for name in order(repeat,9*SLOTS.index(slot)+i):
            item = streams[name].measure(inputs,image,stamp,joints,image,stamp)
            result.append(dict(repeat=repeat, slot=slot, key=key, method=name, **item))
    return result


def measure(pin):
    require(pin == PIN and not OUT.exists(), 'wrong registration or existing measurement')
    registration = setup()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',registration)
    files = {}
    config = sag.reach.constants()
    with (sag.direction.sensor.channel(*entry.archive.constants()) as edge,
          hold.sensor.channel(*entry.archive.constants()) as blade, ThreadPoolExecutor(2) as pool):
        for repeat in range(4):
            for slot in SLOTS:
                rows = run_slot(repeat, slot, config, edge, blade, pool)
                dest = OUT/f'{repeat}_{slot}.json'
                write(dest, rows)
                files[dest.name] = sha(dest)
    require(registration == setup(), 'inputs changed during replay')
    write(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def verify(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json') == pin and sha(OUT/'start.json') == lock['start']
            and read(OUT/'start.json') == setup()
            and list(lock['files']) == [f'{i}_{s}.json' for i in range(4) for s in SLOTS]
            and all(sha(OUT/name) == h for name,h in lock['files'].items()), 'unsealed latency run')
    return [row for name in lock['files'] for row in read(OUT/name)]


def references():
    info = read(refresh.HOME/'estimates/summary.json')
    with refresh.layout():
        require(readers.verify(refresh.ESTIMATES,info['lock']) == dict(optical=info['optical'])
                and readers.verify(refresh.LIGHT,info['optical']) == hold.setup(info['capture']),
                'different predictions')
    reference = {}
    for slot in SLOTS:
        images, predicted = [read(folder/(slot+'.json')) for folder in (refresh.LIGHT,refresh.ESTIMATES)]
        photos = read(refresh.OUT/slot/'run.json')['captures']
        for key in KEYS:
            x,y = images[key],predicted[key]
            require(x['sha256'] == y['sha256'] == photos[key]['sha256'] and y['compatible'],
                    'different frame')
            reference[slot+'/'+key] = dict(image=x['sha256'], pixels=x['digest'], stamp=photos[key]['stamp'],
                                            signature=pair.signature(x,y))
    return reference


def matched(row, ref):
    times = row['ns']
    require(all(type(times[k]) is int and times[k] >= 0 for k in ('sensors','original','assisted','wall'))
            and times['wall'] == times['sensors']+times['original']+times['assisted'] > 0
            and all(isfinite(row[k]) and 0. <= row[k] <= times['sensors']/1.e6
                    for k in ('edge_ms','blade_ms')), 'inconsistent duration')
    require(all(row[k] == ref[k] for k in ('image','pixels','stamp')), 'different shutter')
    if not row['compatible']:
        require(row['issue'] and row['signature'] is None, 'unexplained refusal')
        return False
    require(row['issue'] is None and row['signature'] and max(row['edge_ms'],row['blade_ms']) <= 200.,
            'accepted invalid observation')
    return row['signature'] == ref['signature']


def interval(a,b,valid,cases):
    if not valid or max(a,b) > 200_000_000:
        return False
    tick = (b+49_999_999)//50_000_000
    return cases[tick]['passed']


def stats(samples):
    x = sorted(samples)
    return dict(median=median(x), p95=x[ceil(.95*len(x))-1], maximum=x[-1])


def summarize(rows, reference):
    expected = [(i,s,k,m) for i in range(4) for s in SLOTS for j,k in enumerate(KEYS)
                for m in order(i,9*SLOTS.index(s)+j)]
    require([(r['repeat'],r['slot'],r['key'],r['method']) for r in rows] == expected
            and len(rows) == 144 and len({r['image'] for r in rows}) == 18
            and len({r['pixels'] for r in rows}) == 18 and len(reference) == 18, 'incomplete comparison')
    require(sha(lag.HOME/'summary.json') == read(SPEC)['delay'] and sha(SPEC) == PIN, 'different latency data')
    windows = read(lag.HOME/'summary.json')['windows']
    methods = {}
    for name in METHODS:
        group = [r for r in rows if r['method'] == name]
        results = {}
        for row in group:
            ok = matched(row, reference[row['slot']+'/'+row['key']])
            results[row['repeat'],row['slot'],row['key']] = (ok, row['ns']['wall'])
        held = {}
        for tick,section in windows.items():
            counts = []
            for i in range(4):
                n = 0
                for item in section['items']:
                    (v1,t1),(v2,t2) = [results[i,item['slot'],item[k]] for k in ('first','second')]
                    n += interval(t1,t2, v1 and v2, item['cases'])
                counts.append(n)
            held[tick] = dict(per_pass=counts, held=sum(counts), n=24)
        timing = {k:stats([r['ns'][k]/1.e6 for r in group]) for k in ('sensors','original','assisted','wall')}
        timing.update({k:stats([r[k] for r in group]) for k in ('edge_ms','blade_ms')})
        valid = sum(x[0] for x in results.values())
        refusals = sum(not row['compatible'] for row in group)
        methods[name] = dict(n=len(group), matched=valid, refused=refusals, changed=len(group)-valid-refusals,
                             within_100ms=sum(t <= 100_000_000 for _,t in results.values()),
                             over_200ms=sum(t > 200_000_000 for _,t in results.values()),
                             timing_ms=timing, windows=held)
    a,b = [methods[m] for m in METHODS]
    passed = (a['matched'] == b['matched'] == b['within_100ms'] == 72
              and b['timing_ms']['wall']['median'] < a['timing_ms']['wall']['median']
              and all(v['held'] == 24 for v in b['windows'].values()))
    return dict(methods=methods,passed=passed,status='PASS' if passed else 'FAIL')


def compare(pin):
    rows = verify(pin)
    ref = references()
    report = summarize(rows,ref)
    require(verify(pin) == rows, 'record changed')
    write(OUT/'reference.json',ref)
    write(OUT/'summary.json',dict(**report,lock=pin,reference=sha(OUT/'reference.json'),
          new_families=0,online=False,motion_authority=False,qualification=False))
    print('summary',sha(OUT/'summary.json'),report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('measure','compare'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(measure=measure, compare=compare)[args.action](args.pin)
