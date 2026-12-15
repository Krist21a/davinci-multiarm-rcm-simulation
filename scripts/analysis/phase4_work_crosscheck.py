"""Retrospective spatial and refusal checks of the timed WORK reader outside its timing set."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_overlap_timing as fast
from phase4_work_timing import (ROOT, trial, refresh, readers, entry, lip, hold, sag, pair, check,
                                read, write, require, sha)

ID = 'phase4_work_crosscheck_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = 'd5885bc9bcfc5a8009cd779fa5871f257586a9d58d15623f32de4a1b6434856e'
OUT = trial.DATA/ID
HOME = ROOT/'validation/task'/ID


def groups():
    for slot in readers.SLOTS:
        yield 'orientation', readers.OUT/slot, readers.KEYS
    for slot in hold.SLOTS:
        yield 'hold', hold.OUT/slot, hold.KEYS
    for folder in lip.FOLDERS:
        yield 'excursion', folder, lip.KEYS


def setup():
    cfg = read(SPEC)
    require(sha(SPEC) == PIN and cfg['id'] == ID and cfg['counts'] ==
            dict(orientation=32,hold=18,excursion=18), 'wrong test')
    parent = fast.setup()
    refs = dict(reader=fast.HOME/'summary.json', orientation=readers.trial.HOME/'estimates/summary.json',
                range=check.HOME/'summary.json',hold=hold.trial.HOME/'estimates/summary.json',
                excursion=lip.HOME/'estimates/summary.json')
    require(all(sha(p) == cfg[k] for k,p in refs.items()) and read(refs['reader'])['passed']
            and read(refs['range'])['passed'], 'wrong reference')
    paths = [SPEC,Path(__file__),Path(fast.__file__),*refs.values()]
    exclude = read(fast.prior.HOME/'reference.json')
    require(sha(fast.prior.HOME/'reference.json') == read(refs['reader'])['reference'],
            'wrong timing images')
    seen = {r['image'] for r in exclude.values()}
    require(len(seen) == 18, 'wrong initial set')
    archives = {}
    for group,folder,keys in groups():
        root = folder.parent
        public = HOME.parent/root.name
        done = read(root/'finish.json')
        slot = folder.name
        require(sha(root/'finish.json') == sha(public/'finish.json')
                and sha(root/'start.json') == done['start'] == sha(public/'start.json')
                and sha(folder/'run.json') == done['slots'][slot]['run']
                and sha(root/'registration.json') == read(root/'start.json')['protocol']['reference'],
                'changed log')
        paths.extend([public/'start.json', public/'finish.json'])
        log = read(folder/'run.json')
        require(list(log['captures']) == keys, 'incomplete archive')
        for x in log['captures'].values():
            require(x['sha256'] not in seen, 'duplicate shutter')
            seen.add(x['sha256'])
        archives[group+'_'+slot] = dict(run=done['slots'][slot]['run'],keys=keys)
    require(len(seen) == 86 and len(archives) == 8, 'incomplete input')
    parent['sources'].update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    return dict(protocol=cfg, sources=parent['sources'], archives=archives)


def one(stream, camera, folder, log, key):
    stamp = log['captures'][key]['stamp']
    image = log['captures'][key]['sha256']
    q = sag.reach.joint(folder,log,key,image)
    inputs = readers.seq.frame(folder,key,log['captures'])
    for a in inputs:
        a.flags.writeable = False
    # Preserve the actual intermediate outputs of this one call for later audit.
    estimate = pair.depth.estimate
    values = {}
    def record(config, photo, joints, station, baseline):
        require(not values,'repeated estimate')
        result = estimate(config, photo, joints, station, baseline)
        values.update(photo=photo, baseline=baseline, estimate=result)
        return result
    with patch.object(pair.depth,'estimate',record):
        timing = fast.measure_overlap(stream,camera,inputs,image,stamp,q,image,stamp)
    return dict(timing=timing,**values)


def measure(pin):
    require(pin == PIN and not OUT.exists(), 'wrong pin or existing run')
    start = setup()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',start)
    config = sag.reach.constants()
    files = {}
    with fast.overlap.channel(*entry.archive.constants()) as camera:
        for group,folder,keys in groups():
            stream = pair.Stream(config,lip.station(folder),None,None)
            log = read(folder/'run.json')
            target = OUT/(group+'_'+folder.name+'.json')
            write(target,{k:one(stream,camera,folder,log,k) for k in keys})
            files[target.name] = sha(target)
    require(start == setup(),'inputs changed')
    write(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print('lock',sha(OUT/'lock.json'),flush=True)


def verify(pin):
    lock = read(OUT/'lock.json')
    require(sha(OUT/'lock.json') == pin and sha(OUT/'start.json') == lock['start']
            and read(OUT/'start.json') == setup()
            and list(lock['files']) == [g+'_'+f.name+'.json' for g,f,k in groups()]
            and all(sha(OUT/k) == v for k,v in lock['files'].items()), 'unbound records')


def reference(edge, blade, config, folder, log, key):
    arrays = readers.seq.frame(folder,key,log['captures'])
    image = log['captures'][key]['sha256']
    q = sag.reach.joint(folder,log,key,image)
    station = lip.station(folder)
    pixels, a, b = pair.observe(arrays,edge,blade,None)
    photo = dict(sha256=image,digest=pixels,edge=a,blade=b)
    raw = readers.estimate(config,photo,q,station['rotation'])
    result = check.depth.estimate(config,photo,q,station,raw)
    return dict(photo=photo, baseline=raw, estimate=result)


def evidence(record):
    photo = record['photo']
    def signature(part):
        if part['issue']:
            return dict(issue=part['issue'])
        call = part['call']
        require(call['bound'] and not call['late'] and 0. <= call['reader_ms'] <= call['ms'] == part['ms'] <= 200.
                and call['observation']['bound'] and call['observation']['digest'] == photo['digest'],
                'unbound or late observation')
        return dict(observation=call['observation'],agreement=call['agreement'])
    return pair.digest(dict(image=photo['sha256'],pixels=photo['digest'],edge=signature(photo['edge']),
                            blade=signature(photo['blade']),baseline=record['baseline'],
                            estimate=record['estimate']))


def mechanical(group,folder):
    slot = folder.name
    if group == 'orientation':
        with readers.trial.layout():
            return entry.support(folder,slot,read(folder.parent/'finish.json')['slots'][slot])
    if group == 'hold':
        frame,_,_,_,support = hold.physical(slot)
    else:
        with lip.layout(slot):
            frame,_,_,_,support = sag.mechanical()
    return frame,support


def assess(group,folder,keys,edge,blade,config):
    frame,support = mechanical(group,folder)
    log = read(folder/'run.json')
    initial = np.asarray(read(folder/'uncut.json'))
    data = read(OUT/(group+'_'+folder.name+'.json'))
    require(list(data) == keys, 'changed order')
    poses = readers.trial.plan()['poses']
    rows = []
    for i,key in enumerate(keys):
        current = data[key]
        previous = reference(edge,blade,config,folder,log,key)
        timing, photo, estimate = [current[k] for k in ('timing','photo','estimate')]
        require(timing['image'] == photo['sha256'] == log['captures'][key]['sha256']
                and timing['stamp'] == log['captures'][key]['stamp'] and timing['pixels'] == photo['digest']
                and timing['compatible'] == estimate['compatible']
                and timing['signature'] == (pair.signature(photo,estimate) if estimate['compatible'] else None),
                'different trial record')
        pose = list(poses)[i] if group == 'orientation' else 'reference'
        normal = pose in readers.NORMAL
        result = check.assess(config,folder,log,key,photo,estimate,frame,initial,normal)
        if group == 'orientation':
            _,_,_,side = check.legacy.labels(folder,log,key,photo['sha256'])
            if i == 0:
                origin = side['tcp']
            result['physical'] = entry.physical(origin,side['tcp'],frame,poses[pose])
            require(result['physical']['ok'],'wrong physical challenge')
        result['ok'] &= readers.decision(pose,result['angle'],result['ok'],result['stage'],result['compatible'])
        rows.append(dict(**result,group=group,pose=pose,candidate=evidence(current),reference=evidence(previous),
                         reference_ms=[previous['photo'][part]['ms'] for part in ('edge','blade')],
                         wall_ns=timing['ns']['wall'],pixels=photo['digest']))
    return rows,support


def summarize(rows):
    poses = list(readers.trial.plan()['poses'])
    expected = [(g,f.name,k,poses[i] if g == 'orientation' else 'reference')
                for g,f,keys in groups() for i,k in enumerate(keys)]
    require([(r['group'],r['slot'],r['key'],r['pose']) for r in rows] == expected
            and len(rows) == len({r['sha256'] for r in rows}) == len({r['pixels'] for r in rows}) == 68
            and all(type(r['wall_ns']) is int and r['wall_ns'] > 0 for r in rows), 'unmatched shutter set')
    sets = {}
    for label,count in [('compatible',48),('misaligned',16),('unknown',4)]:
        records = [r for r in rows if readers.expected(r['pose']) == label]
        normal = label == 'compatible'
        require(len(records) == count and all(r['expected'] == normal for r in records), 'missing contrast')
        correct = sum(r['ok'] and r['compatible'] == normal and r['angle']['state'] == label
                      and not r['angle']['issue'] and r['angle']['solver_ok']
                      and all(0. <= ms <= 200. for ms in [r['blade_ms'],r['angle']['ms'],*r['reference_ms']])
                      for r in records)
        sets[label] = dict(n=count,correct=correct,accepted=sum(r['compatible'] for r in records))
    matched = sum(r['candidate'] == r['reference'] for r in rows)
    wrong = sum(r['compatible'] and (not r['expected'] or not r['ok']) for r in rows)
    spatial = all(d['n'] == d['correct'] for d in sets.values()) and wrong == 0
    timely = sum(r['wall_ns'] <= 100_000_000 for r in rows)
    passed = spatial and matched == timely == 68
    return dict(groups=sets, matched=matched, spatial=spatial, incorrect=wrong, within_100ms=timely,
                ms=fast.prior.stats([r['wall_ns']/1.e6 for r in rows]),
                passed=passed,status='PASS' if passed else 'FAIL')


def score(pin):
    verify(pin)
    cfg = sag.reach.constants()
    rows, support = [], {}
    constants = entry.archive.constants()
    with sag.direction.sensor.channel(*constants) as edge, hold.sensor.channel(*constants) as blade:
        for group,folder,keys in groups():
            result,physical = assess(group,folder,keys,edge,blade,cfg)
            support[group+'_'+folder.name] = physical
            rows.extend(result)
    report = summarize(rows)
    verify(pin)
    write(OUT/'scores.json',dict(support=support,rows=rows))
    write(OUT/'summary.json',dict(**report,lock=pin,scores=sha(OUT/'scores.json'),
          retrospective=True,new_families=0,online=False,motion_authority=False,qualification=False))
    print(sha(OUT/'summary.json'),report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('measure','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(measure=measure,score=score)[args.action](args.pin)
