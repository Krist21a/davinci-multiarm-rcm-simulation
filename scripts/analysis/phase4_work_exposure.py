"""Audit sealed passive camera measurements against unbatched replay and physical plateaus."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_work_exposure_v2 as live
from run_phase4_work_exposure_v2 import (cross, fast, pair, refresh, entry, sag, read, write,
                                         ensure as require, sha, OUT, ROOT, HOME, SLOTS, KEYS)
import phase4_refresh_latency as lag

AUDIT = OUT/'audit'
OPTICAL = AUDIT/'optical'
ESTIMATES = AUDIT/'estimates'


def registration(pin):
    lock = read(OUT/'shadow-lock.json')
    require(sha(OUT/'shadow-lock.json') == pin and lock == live.verify(lock['capture']),
            'unsealed observation')
    cfg = read(live.SPEC)
    require(cfg['delay'] == sha(lag.HOME/'summary.json') and cfg['dt_s'] == .05
            and sha(live.SPEC) == live.PIN, 'different delay study')
    return dict(lock=pin,capture=lock['capture'],plan=live.PIN,analysis=sha(Path(__file__)),
                latency=sha(Path(lag.__file__)),refresh=cfg['refresh'])


def linked(folder,key,log):
    """Verify the in-memory identity before giving a copy the archival container ID."""
    source = folder/'shadow'/(key+'.json')
    require(sha(source) == log['shadow'][key],'measurement changed')
    record = read(source)
    packet = log['captures'][key]
    photo,base,estimate,timing = [record[k] for k in ('photo','baseline','estimate','timing')]
    live.validate_clock(record['host_ns'],timing)
    image = packet['sha256']
    loaded = cross.readers.seq.frame(folder,key,log['captures'])
    token = entry.pixel_digest(loaded)
    q = sag.reach.joint(folder,log,key,image)
    with np.load(folder/'scoring'/(key+'.npz'),allow_pickle=False) as z:
        require(np.array_equal(z['grip'],record['jaws']),'different closed jaws')
    require(record['slot'] == folder.name and record['key'] == key and packet['closed']
            and record['stamp'] == record['finished_stamp'] == timing['stamp'] == packet['stamp']
            and token == photo['digest'] == timing['image'] == timing['pixels']
            and token == photo['sha256'] == base['sha256'] == estimate['sha256']
            and all(np.array_equal(q,value) for value in (record['joints'],base['joints'],estimate['joints']))
            and timing['edge_ms'] == photo['edge']['ms'] and timing['blade_ms'] == photo['blade']['ms']
            and timing['compatible'] == estimate['compatible']
            and timing['signature'] == (pair.signature(photo,estimate) if estimate['compatible'] else None),
            'different exposure or pose')
    copy = {k:dict(record[k],sha256=image) for k in ('photo','baseline','estimate')}
    witness = dict(shadow=sha(source),image=image,pixels=token,stamp=packet['stamp'],
                   finished_stamp=record['finished_stamp'],joints=record['joints'],
                   host_ns=record['host_ns'],timing=timing,candidate=cross.evidence(copy))
    return copy,witness


def replay(slot,edge,blade,config):
    folder = OUT/slot
    log = read(folder/'run.json')
    require(list(log['shadow']) == list(log['captures']) == KEYS,'different exposure sequence')
    photos,estimates,witnesses = {},{},[]
    for key in KEYS:
        actual,data = linked(folder,key,log)
        reference = cross.reference(edge,blade,config,folder,log,key)
        data.update(key=key,reference=cross.evidence(reference),
                    reference_ms=[reference['photo'][part]['ms'] for part in ('edge','blade')])
        witnesses.append(data)
        photos[key] = actual['photo']
        estimates[key] = actual['estimate']
    write(OPTICAL/(slot+'.json'),photos)
    write(ESTIMATES/(slot+'.json'),estimates)
    return witnesses


def delay_test(timing, first_ns, second_ns, eligible):
    """Discretise the second acquisition, with the initial result already in hand."""
    require(all(type(n) is int and n > 0 for n in (first_ns,second_ns)), 'invalid host duration')
    ticks = (second_ns+49_999_999)//50_000_000
    if max(first_ns,second_ns) > 200_000_000:
        return dict(ticks=ticks,over_budget=True,passed=False)
    return dict(ticks=ticks,over_budget=False,**lag.delayed(timing,eligible,ticks))


def audit_slot(slot,witnesses):
    group = refresh.score_slot(slot)
    group['measurements'] = witnesses
    by_key = {r['key']:r for r in group['rows']}
    by_clock = {r['key']:r for r in witnesses}
    for item in group['comparisons']:
        a,b = item['first'],item['second']
        item['delayed'] = delay_test(item['timing'],by_clock[a]['host_ns']['total'],
                                     by_clock[b]['host_ns']['total'],by_key[a]['ok'] and by_key[b]['ok'])
    return group


def summarize(data):
    fixed = refresh.summarize(data)
    stages = {key:[] for key in [*live.PHASES,'total','in_memory']}
    windows = {30:[],38:[]}
    seen = set()
    matched = 0
    for slot,group in data.items():
        records = group['measurements']
        require([v['key'] for v in records] == KEYS,'missing clock')
        last = -1.
        for record,row in zip(records,group['rows'],strict=True):
            ns,timing = record['host_ns'],record['timing']
            live.validate_clock(ns,timing)
            require(record['image'] == row['sha256'] and record['key'] == row['key']
                    and last < record['stamp'] == timing['stamp'] == record['finished_stamp']
                    and np.isfinite(record['stamp']) and len(record['reference_ms']) == 2
                    and record['pixels'] == timing['pixels'] == timing['image']
                    and timing['compatible'] == row['compatible']
                    and timing['edge_ms'] == row['angle']['ms'] and timing['blade_ms'] == row['blade_ms']
                    and record['pixels'] not in seen,'mixed or repeated photograph')
            seen.add(record['pixels'])
            last = record['stamp']
            for k,v in ns.items():
                stages[k].append(v)
            stages['in_memory'].append(timing['ns']['wall'])
            matched += (record['candidate'] == record['reference']
                        and max(timing['edge_ms'],timing['blade_ms']) <= 200.
                        and all(0. <= v <= 200. for v in record['reference_ms']))
        for item in group['comparisons']:
            i,j = (KEYS.index(item[k]) for k in ('first','second'))
            a,b = group['rows'][i],group['rows'][j]
            require(item['delayed'] == delay_test(item['timing'],records[i]['host_ns']['total'],
                    records[j]['host_ns']['total'],a['ok'] and b['ok']), 'latency result changed')
            windows[a['tick']].append(item['delayed'])
    require(len(seen) == 18 and all(len(v) == 6 for v in windows.values()), 'incomplete schedule')
    counts = {str(tick):dict(n=len(v),held=sum(i['passed'] for i in v),
                             over_200ms=sum(i['over_budget'] for i in v)) for tick,v in windows.items()}
    ms = {k:fast.prior.stats([n/1.e6 for n in v]) for k,v in stages.items()}
    host = sum(n <= 100_000_000 for n in stages['total'])
    memory = sum(n <= 100_000_000 for n in stages['in_memory'])
    passed = (fixed['passed'] and matched == host == memory == 18 and counts['38']['held'] == 6)
    status = 'INSUFFICIENT_SAG' if not all(fixed['coverage'].values()) else 'PASS' if passed else 'FAIL'
    return dict(paused=fixed, delayed=counts, matched=matched, ms=ms, within_100ms=host,
                within_200ms=sum(n <= 200_000_000 for n in stages['total']), memory_100ms=memory,
                passed=passed, status=status)


def score(pin):
    start = registration(pin)
    AUDIT.mkdir(exist_ok=False)
    write(AUDIT/'start.json',start)
    OPTICAL.mkdir()
    ESTIMATES.mkdir()
    constants = entry.archive.constants()
    config = sag.reach.constants()
    with sag.direction.sensor.channel(*constants) as edge, cross.hold.sensor.channel(*constants) as blade:
        clocks = {s:replay(s,edge,blade,config) for s in SLOTS}
    with (live.layout((read(OUT/'start.json'),None)),patch.object(cross.hold,'OUT',OUT),
          patch.multiple(refresh,OUT=OUT,LIGHT=OPTICAL,ESTIMATES=ESTIMATES)):
        data = {s:audit_slot(s,clocks[s]) for s in SLOTS}
    report = summarize(data)
    require(registration(pin) == start,'changed shadow records')
    write(AUDIT/'scores.json',data)
    write(AUDIT/'summary.json',dict(**report,start=sha(AUDIT/'start.json'),scores=sha(AUDIT/'scores.json'),
          new_families=0,live_observations=True,online_control=False,motion_authority=False,
          qualification=False,proposed_stage_executed=False))
    print(sha(AUDIT/'summary.json'),report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    score(parser.parse_args().pin)
