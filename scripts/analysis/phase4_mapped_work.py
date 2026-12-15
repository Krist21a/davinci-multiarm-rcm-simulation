"""Compare complete matched WORK exposures using the guard-only baseline and staged script proof."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase4_guard_work as guard_audit
from phase4_guard_work import paired,entry,cross,sag,reference,read,sha,write,require,SLOTS,KEYS,previous
import run_phase4_mapped_work as trial
from run_phase4_mapped_work import OUT,HOME,guard,recovery,CONTROL as BASELINE

AUDIT = OUT/'audit'
OPTICAL = AUDIT/'optical'
ESTIMATES = AUDIT/'estimates'


def registration(pin):
    with patch.multiple(paired,trial=trial,OUT=OUT,control=guard,BASELINE=BASELINE):
        start = paired.registration(pin)
    return dict(start,pairing=start['analysis'],analysis=sha(Path(__file__)),
                guard=sha(Path(guard_audit.__file__)),source=sha(trial.PROOF),
                sensor=sha(trial.bench.HOME/'summary.json'),build=trial.bench.BINARY)


def monitor(slot,group):
    with patch.multiple(guard_audit,native=guard,OUT=OUT):
        guard_audit.verify_records(slot,group)
    a,b = [read(folder/slot/'result.json') for folder in (guard.OUT,OUT)]
    group['same_usage'] = a['truth'] == b['truth']
    group['same_script'] = (a['controller_sha256'] == a['physics_sha256'] == b['controller_sha256']
                            == b['physics_sha256'] == read(trial.PROOF)['controllers']['monitored'])
    group['settings'] = read(OUT/slot/'run.json')['settings']


def compare(data,baseline):
    common = guard_audit.compare(data,baseline)
    shared = []
    times = {k:[] for k in ('render','buffers','combined')}
    changed = 0
    for slot in SLOTS:
        group = data[slot]
        trial.validate_settings(group['settings'])
        shared.append(group['same_usage'] is True and group['same_script'] is True)
        for left,right in zip(baseline[slot]['measurements'],group['measurements'],strict=True):
            changed += not group['settings'][right['key']]['before']
            a,b = left['host_ns'],right['host_ns']
            times['render'].append((a['render'],b['render']))
            times['buffers'].append((a['rgb']+a['depth'],b['rgb']+b['depth']))
            times['combined'].append(tuple(sum(item[k] for k in ('render','rgb','depth')) for item in (a,b)))
    measures = {k:guard_audit.times(v) for k,v in times.items()}
    same = common['equivalent'] and all(shared)
    camera = all(measures[k]['faster'] >= 15 and measures[k]['packed_ms'] < measures[k]['previous_ms']
                 for k in ('buffers','combined'))
    return dict(common,**measures,equivalent=same,settings_changed=changed,
                guard_passed=common['passed'],camera_passed=camera,passed=same and camera and common['passed'])


def summarize(data):
    summary = read(BASELINE/'summary.json')
    baseline = read(BASELINE/'scores.json')
    require(sha(BASELINE/'summary.json') == read(trial.SPEC)['previous']
            and summary['scores'] == sha(BASELINE/'scores.json')
            and all(summary[k] == v for k,v in guard_audit.summarize(baseline).items()),'different control')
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
    with (patch.multiple(reference,trial=trial,**paths),patch.object(entry,'support',recovery.support),
          patch.multiple(recovery,OUT=OUT,PROOF=trial.PROOF.parent)):
        data = {s:reference.assess(s,clocks[s],config) for s in SLOTS}
    with patch.multiple(paired,control=guard,OUT=OUT):
        for slot in SLOTS:
            data[slot]['agreement'] = paired.paired_inputs(slot,clocks[slot])
            monitor(slot,data[slot])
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
