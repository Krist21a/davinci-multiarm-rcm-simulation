"""Pair live ECM shutter intervals and mechanical records with the original guarded readback."""
import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

import phase4_sag_settle as reference
from phase4_sag_settle import (entry, cross, sag, read, sha, write, require, SLOTS, KEYS, previous)
import run_phase4_native_work as trial
from run_phase4_native_work import OUT, HOME, control

AUDIT = OUT/'audit'
OPTICAL = AUDIT/'optical'
ESTIMATES = AUDIT/'estimates'
BASELINE = control.HOME/'audit'


def registration(pin):
    lock = read(OUT/'shadow-lock.json')
    require(pin == sha(OUT/'shadow-lock.json') and lock == trial.verify(lock['capture']),
            'unsealed native observation')
    cfg = read(trial.SPEC)
    summary = read(BASELINE/'summary.json')
    require(sha(trial.SPEC) == trial.PIN and cfg['previous'] == sha(BASELINE/'summary.json')
            and sha(BASELINE/'scores.json') == summary['scores']
            and sha(control.OUT/'finish.json') == sha(control.HOME/'finish.json')
            and sha(control.OUT/'shadow-lock.json') == sha(control.HOME/'shadow-lock.json')
            and read(control.OUT/'shadow-lock.json')['capture'] == sha(control.OUT/'finish.json')
            and sha(control.OUT/'start.json') == read(control.OUT/'finish.json')['start'],
            'different control archive')
    return dict(lock=pin,capture=lock['capture'],plan=trial.PIN,analysis=sha(Path(__file__)),
                replay=sha(Path(previous.__file__)),settling=sha(Path(reference.__file__)),
                previous=cfg['previous'],transport=cfg['transport'])


def paired_inputs(slot,witnesses):
    """No access to the reference shutter or mechanical record during live measurement."""
    prior,now = control.OUT/slot,OUT/slot
    sealed = read(control.OUT/'finish.json')['slots'][slot]
    require(sha(prior/'run.json') == sealed['run'] and sha(prior/'support.npz') == sealed['support'],
            'unsealed reference')
    a,b = [read(p/'run.json') for p in (prior,now)]
    require(a['seed'] == b['seed'] and a['stops'] == b['stops'] and a['holds'] == b['holds']
            and list(a['captures']) == list(b['captures']) == KEYS,'changed schedule')
    with (np.load(prior/'support.npz',allow_pickle=False) as before,
          np.load(now/'support.npz',allow_pickle=False) as after):
        agreement = {k:np.array_equal(before[k],after[k]) for k in ('nodes','tcp','u','v','rest')}
        require(len(before['nodes']) == len(after['nodes']) == 891,'missing support steps')
    for key,m in zip(KEYS,witnesses,strict=True):
        x,y = [cross.readers.seq.frame(folder,key,log['captures'])
               for folder,log in ((prior,a),(now,b))]
        require(m['key'] == key and entry.pixel_digest(y) == m['pixels'],'changed new frame')
        m['paired'] = dict(serial=b['native_serials'][key],original_pixels=entry.pixel_digest(x),
                           equal={name:bool(u.shape == v.shape and u.dtype == v.dtype
                                           and u.tobytes() == v.tobytes())
                                  for name,u,v in zip(('rgb','depth','valid'),x,y,strict=True)})
    return agreement


def compare(data,baseline):
    transfer,full = [],[]
    pixels = matched = 0
    identical = []
    for slot in SLOTS:
        here,old = data[slot],baseline[slot]
        motion = here['agreement']
        require(set(motion) == {'nodes','tcp','u','v','rest'} and
                all(type(x) is bool for x in motion.values()), 'incomplete mechanical comparison')
        identical.append(all(motion.values()) and here['support'] == old['support'])
        for i,(a,b) in enumerate(zip(old['measurements'],here['measurements'],strict=True)):
            pair = b['paired']
            require(pair['serial'] == i+1 and pair['original_pixels'] == a['pixels']
                    and a['key'] == b['key'] == KEYS[i] and set(pair['equal']) == {'rgb','depth','valid'}
                    and all(type(v) is bool for v in pair['equal'].values())
                    and all(pair['equal'].values()) == (a['pixels'] == b['pixels']),'wrong paired exposure')
            pixels += a['pixels'] == b['pixels']
            matched += (a['stamp'] == b['stamp'] and a['joints'] == b['joints']
                        and a['pixels'] == b['pixels'] and a['candidate'] == b['candidate']
                        == a['reference'] == b['reference']
                        and a['timing']['signature'] == b['timing']['signature'])
            left,right = a['host_ns'],b['host_ns']
            transfer.append((left['rgb']+left['depth'],right['rgb']+right['depth']))
            full.append((left['total'],right['total']))
    require(len(transfer) == 18,'incomplete comparison')
    def times(rows):
        a,b = zip(*rows)
        return dict(ordinary_ms=median(a)/1.e6,native_ms=median(b)/1.e6,
                    paired_saving_ms=median(x-y for x,y in rows)/1.e6,faster=sum(y<x for x,y in rows))
    buffers = times(transfer)
    same = matched == pixels == 18 and all(identical)
    return dict(identical_motion=sum(identical),same_pixels=pixels,same_outputs=matched,
                equivalent=same,buffers=buffers,host=times(full),
                passed=same and buffers['faster'] >= 15 and buffers['native_ms'] < buffers['ordinary_ms'])


def summarize(data):
    baseline = read(BASELINE/'scores.json')
    summary = read(BASELINE/'summary.json')
    require(sha(BASELINE/'summary.json') == read(trial.SPEC)['previous']
            and sha(BASELINE/'scores.json') == summary['scores']
            and all(summary[k] == v for k,v in reference.summarize(baseline).items()),
            'unverified baseline')
    result = reference.summarize(data)
    component = compare(data,baseline)
    if not component['passed'] and result['status'] == 'PASS':
        result.update(status='FAIL',passed=False)
    return dict(**result,comparison=component)


def score(pin):
    start = registration(pin)
    AUDIT.mkdir(exist_ok=False)
    write(AUDIT/'start.json',start)
    OPTICAL.mkdir()
    ESTIMATES.mkdir()
    constants = entry.archive.constants()
    config = sag.reach.constants()
    paths = dict(OUT=OUT,OPTICAL=OPTICAL,ESTIMATES=ESTIMATES)
    with (patch.multiple(previous,**paths),sag.direction.sensor.channel(*constants) as edge,
          cross.hold.sensor.channel(*constants) as blade):
        clocks = {s:previous.replay(s,edge,blade,config) for s in SLOTS}
    with patch.multiple(reference,trial=trial,**paths):
        data = {s:reference.assess(s,clocks[s],config) for s in SLOTS}
    for slot in SLOTS:
        data[slot]['agreement'] = paired_inputs(slot,clocks[slot])
    report = summarize(data)
    require(registration(pin) == start,'changed observations')
    write(AUDIT/'scores.json',data)
    write(AUDIT/'summary.json',dict(**report,start=sha(AUDIT/'start.json'),scores=sha(AUDIT/'scores.json'),
          new_families=0,live_observations=True,online_control=False,motion_authority=False,
          qualification=False,proposed_stage_executed=False))
    print(sha(AUDIT/'summary.json'),report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    score(parser.parse_args().pin)
