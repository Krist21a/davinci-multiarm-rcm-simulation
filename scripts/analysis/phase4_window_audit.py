"""Post-lock optical, mechanical and elapsed-time audit for the closed native window trial."""
import argparse
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'task'))
import run_phase4_window_work as trial
from run_phase4_window_work import previous as full,host,window,OUT,check,read,sha
import phase4_window_reference as replay
from phase4_mapped_work import (write,guard_audit,reference,previous,entry,cross,sag,recovery,
                                trial as mapped)

BASE = full.HOME/'audit'
AUDIT = OUT/'audit'
KEYS,SLOTS = full.review.KEYS,full.review.SLOTS


def compare_rays(x,y):
    rgb,z,valid = window.crop(x)
    other,depth,good = y
    check(all(a.shape == b.shape and a.dtype == b.dtype for a,b in zip((rgb,z,valid),y,strict=True))
          and np.isfinite(depth).all() and np.array_equal(depth>0,good),'incorrect sensor window')
    common = good & valid
    check(common.any(),'no valid support')
    delta = abs(depth[common].astype(float)-z[common])*1000.
    return dict(rgb=float(np.mean(np.all(rgb == other,axis=2))),valid=float(np.mean(valid == good)),
                within_10um=float(np.mean(delta <= .01)),depth_max_mm=float(delta.max()),
                depth_mean_mm=float(delta.mean()),common=int(len(delta)),
                color_max=int(np.max(abs(rgb.astype(np.int16)-other))))


def paired_inputs(slot,witnesses):
    old,now = full.OUT/slot,OUT/slot
    control = read(full.HOME/'finish.json')['slots'][slot]
    check(sha(old/'run.json') == control['run'] and sha(old/'support.npz') == control['support']
          and sha(old/'result.json') == control['result'],'changed original exposure')
    a,b = [read(d/'run.json') for d in (old,now)]
    check(all(a[k] == b[k] for k in ('stops','holds','seed','commands','guard_steps'))
          and list(a['captures']) == list(b['captures']) == list(KEYS),'changed preparation')
    with np.load(old/'support.npz',allow_pickle=False) as x,np.load(now/'support.npz',allow_pickle=False) as y:
        check(len(x['nodes']) == len(y['nodes']) == 891,'missing motion')
        exact = {k:np.array_equal(x[k],y[k]) for k in ('nodes','tcp','u','v','rest')}
    for key,shot in zip(KEYS,witnesses,strict=True):
        before,after = [log['captures'][key] for log in (a,b)]
        x,y = [cross.readers.seq.frame(d,key,log['captures']) for d,log in ((old,a),(now,b))]
        check(shot['key'] == key and entry.pixel_digest(y) == shot['pixels'],'different capture')
        shot['pair'] = dict(serial=b['native_serials'][key],control=entry.pixel_digest(x),
                            camera=all(before[k] == after[k] for k in ('cam_R','cam_t','stamp','closed','role'))
                                   and abs(before['focal']-after['focal']) < 1.e-8,
                            guard=a['guard_pairs'][key]['ordinary']['digest'],
                            rays=compare_rays(x,y))
    return exact


def matches(before,now,index):
    p = now['pair']
    v = p['rays']
    a,b = now['guard']['ordinary'],now['guard']['packed']
    check(p['serial'] == index+1 and p['control'] == before['pixels'] and now['pixels'] != before['pixels']
          and now['key'] == before['key'] == KEYS[index] and v['common'] > 0
          and a['stamp'] == b['stamp'] == now['stamp'] and a['digest'] == b['digest']
          and b['ns'] <= now['host_ns']['initial'],'different paired frame')
    return (p['camera'] and before['stamp'] == now['stamp'] and before['joints'] == now['joints']
            and p['guard'] == a['digest'] == before['guard']['ordinary']['digest']
            and now['verified'] and before['verified'] and before['reference'] == before['candidate']
            and now['candidate'] == now['reference'] and .999 <= v['rgb'] <= 1.
            and .9999 <= v['valid'] <= 1. and .999 <= v['within_10um'] <= 1.)


def summarize(data,control):
    # This is a different lens. Keep all guard, deadline, spatial, trajectory and drift checks.
    # Replace only the full-frame identity test by the registered common-ray comparison.
    fn = full.review.summarize
    compare = FunctionType(fn.__code__,dict(fn.__globals__,compare=matches))
    result = compare(data,control,True)
    totals = [s['host_ns']['total'] for item in control.values() for s in item['measurements']]
    other = full.review.durations(totals)
    rays = [s['pair']['rays'] for item in data.values() for s in item['measurements']]
    geometry = {k:min(r[k] for r in rays) for k in ('rgb','valid','within_10um')}
    geometry.update({k:max(r[k] for r in rays) for k in ('depth_max_mm','depth_mean_mm','color_max')})
    faster = result['clocks']['total']['median_ms'] < other['median_ms']
    result['passed'] &= faster
    if not faster and result['status'] == 'PASS':
        result['status'] = 'FAIL'
    result.update(control=other,extrema=geometry,lower_median=faster)
    result['matched_window'] = result.pop('matched')
    result['matched_trajectory_and_rays'] = result.pop('equivalent')
    return result


def verify(pin):
    registered = trial.registration()
    lock = trial.verify(registered,pin)
    check(all(sha(full.HOME/name) == sha(full.OUT/name) for name in
              ('start.json','finish.json','shadow-lock.json')) and
          read(BASE/'summary.json')['scores'] == sha(BASE/'scores.json'),'changed full control')
    return dict(lock=pin,capture=lock['capture'],protocol=trial.PIN,build=trial.BINARY,
                control=sha(BASE/'summary.json'),analysis=sha(Path(__file__)),replay=sha(Path(replay.__file__)))


def score(pin):
    start = verify(pin)
    control = read(BASE/'scores.json')
    AUDIT.mkdir(exist_ok=False)
    write(AUDIT/'start.json',start)
    paths = dict(OUT=OUT,OPTICAL=AUDIT/'optical',ESTIMATES=AUDIT/'estimates')
    paths['OPTICAL'].mkdir()
    paths['ESTIMATES'].mkdir()
    constants,config = entry.archive.constants(),sag.reach.constants()
    with (patch.multiple(previous,**paths),patch.object(previous.live,'validate_clock',host.validate_clock),
          patch.dict(window.packet.VIEWS,work=window.VIEW),
          replay.reader('edge',constants) as edge,replay.reader('blade',constants) as blade):
        clocks = {slot:previous.replay(slot,edge,blade,config) for slot in SLOTS}
    with (patch.multiple(reference,**paths),patch.object(entry,'support',recovery.support),
          patch.multiple(recovery,OUT=OUT,PROOF=mapped.PROOF.parent)):
        data = {slot:reference.assess(slot,clocks[slot],config) for slot in SLOTS}
    with (patch.multiple(guard_audit,native=full,OUT=OUT),
          patch.object(reference.trial.camera,'validate_clock',host.validate_clock)):
        for slot,item in data.items():
            item['agreement'] = paired_inputs(slot,clocks[slot])
            guard_audit.verify_records(slot,item)
            a,b = [read(p/slot/'result.json') for p in (full.OUT,OUT)]
            item['same_usage'] = a['truth'] == b['truth']
            item['same_script'] = (a['controller_sha256'] == a['physics_sha256'] ==
                                   b['controller_sha256'] == b['physics_sha256'] ==
                                   read(mapped.PROOF)['controllers']['monitored'])
            last = -1.
            for row,shot in zip(item['rows'],item['measurements'],strict=True):
                shot['verified'] = bool(reference.validate_row(row,shot,last))
                last = shot['stamp']
    result = summarize(data,control)
    check(verify(pin) == start and read(AUDIT/'start.json') == start,'changed audit binding')
    write(AUDIT/'scores.json',data)
    write(AUDIT/'summary.json',dict(result,start=sha(AUDIT/'start.json'),scores=sha(AUDIT/'scores.json')))
    print(sha(AUDIT/'summary.json'),result['status'],result['clocks']['total'],result['extrema'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock',required=True)
    score(parser.parse_args().lock)
