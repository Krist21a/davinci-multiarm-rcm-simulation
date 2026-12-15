"""Verify the paired full interlock inputs and time the entire guarded WORK exposure."""
import argparse
from pathlib import Path
from statistics import median
from unittest.mock import patch

import phase4_native_work as paired
from phase4_native_work import entry,cross,sag,reference,read,sha,write,require,SLOTS,KEYS,previous
import run_phase4_guard_work as trial
from run_phase4_guard_work import OUT,HOME,native,REFERENCE as BASELINE

AUDIT = OUT/'audit'
OPTICAL = AUDIT/'optical'
ESTIMATES = AUDIT/'estimates'
RECORDS = ('monitor','tracking','checkpoints','rcm','moves','tissue','plain')


def registration(pin):
    with patch.multiple(paired,trial=trial,OUT=OUT,control=native,BASELINE=BASELINE):
        start = paired.registration(pin)
    return dict(start,pairing=start['analysis'],analysis=sha(Path(__file__)),snapshot=sha(trial.SNAPSHOT))


def verify_records(slot,group):
    logs = []
    for folder in (native.OUT,OUT):
        record = folder/slot/'result.json'
        require(sha(record) == read(folder/'finish.json')['slots'][slot]['result'],'unbound mechanical data')
        log = read(record)
        require(len(log['monitor']) == len(log['tracking']) == 891 and len(log['checkpoints']) == 21,
                'missing safety checks')
        logs.append(log)
    before,after = logs
    group['records'] = {k:before[k] == after[k] for k in RECORDS}
    log = read(OUT/slot/'run.json')
    trial.check_pairs(log)
    group['steps_packed'] = log['guard_steps']
    for row in group['measurements']:
        row['guard'] = log['guard_pairs'][row['key']]


def times(pairs):
    require(len(pairs) == 18 and all(type(ns) is int and ns > 0 for row in pairs for ns in row),
            'incomplete time measurements')
    a,b = zip(*pairs)
    return dict(previous_ms=median(a)/1.e6,packed_ms=median(b)/1.e6,
                paired_saving_ms=median(x-y for x,y in pairs)/1.e6,faster=sum(y<x for x,y in pairs))


def compare(data,baseline):
    match = paired.compare(data,baseline)
    equal = []
    guard,initial,host = [],[],[]
    for slot in SLOTS:
        group = data[slot]
        agreements = group['records']
        require(set(agreements) == set(RECORDS) and all(type(x) is bool for x in agreements.values())
                and group['steps_packed'] == 763,'incomplete monitor comparison')
        equal.append(all(agreements.values()))
        for x,y in zip(baseline[slot]['measurements'],group['measurements'],strict=True):
            pair = y['guard']
            a,b = pair['ordinary'],pair['packed']
            left,right = x['host_ns'],y['host_ns']
            require(set(pair) == {'packed','ordinary'} and a['stamp'] == b['stamp'] == y['stamp']
                    and len(a['digest']) == 64 and len(bytes.fromhex(a['digest'])) == 32
                    and a['digest'] == b['digest'] and b['ns'] <= right['initial'],'unmatched guard')
            guard.append((a['ns'],b['ns']))
            initial.append((left['initial'],right['initial']))
            host.append((left['total'],right['total']))
    same = match['equivalent'] and all(equal)
    checks = times(guard)
    success = same and checks['faster'] >= 15 and checks['packed_ms'] < checks['previous_ms']
    return dict(identical_motion=match['identical_motion'],same_pixels=match['same_pixels'],
                same_outputs=match['same_outputs'],identical_records=sum(equal),equivalent=same,
                guard=checks,initial=times(initial),host=times(host),passed=success)


def summarize(data):
    summary = read(BASELINE/'summary.json')
    baseline = read(BASELINE/'scores.json')
    require(sha(BASELINE/'summary.json') == read(trial.SPEC)['previous']
            and summary['scores'] == sha(BASELINE/'scores.json')
            and all(summary[k] == v for k,v in paired.summarize(baseline).items()),'different control')
    report = reference.summarize(data)
    component = compare(data,baseline)
    if report['passed'] and not component['passed']:
        report.update(passed=False,status='FAIL')
    return dict(**report,comparison=component)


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
    with patch.multiple(paired,control=native,OUT=OUT):
        for slot in SLOTS:
            data[slot]['agreement'] = paired.paired_inputs(slot,clocks[slot])
            verify_records(slot,data[slot])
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
