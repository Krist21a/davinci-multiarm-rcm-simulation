"""Can one fixed-pitch WORK subframe retain every existing measurement and refusal?"""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from types import FunctionType
from unittest.mock import patch

import numpy as np

import phase4_work_crosscheck as old
from phase4_work_crosscheck import ROOT,fast,pair,sag,readers,entry,lip,read,write,sha,require
import phase4_work_window as window

ID = 'phase4_work_window_v1'
OUT = old.trial.DATA/ID
PRIOR = 'f2b7031b9b3bfdf3cd80da11f36bc5aee38b11774044def3a3af05e9925277df'


def registration():
    summary = old.HOME/'summary.json'
    require(sha(summary) == PRIOR and read(summary)['passed'] is True
            and sha(old.HOME/'scores.json') == read(summary)['scores'],'unverified full images')
    old.verify(read(summary)['lock'])
    paths = [Path(__file__),Path(window.__file__),Path(old.__file__),Path(window.work.__file__),
             Path(window.split.__file__),Path(window.overlap.__file__),Path(window.packet.__file__),
             Path(fast.__file__),Path(pair.__file__)]
    return dict(id=ID,prior=PRIOR,lock=read(summary)['lock'],origin=list(window.ORIGIN),view=list(window.VIEW),
                focal=window.FOCAL,sources={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                scope='All 68 known closed-entry WORK archive frames including angle and missing-data challenges. '
                      'Only noisy observed central rays. No new exposure, world, control or acceptance.',
                criterion='Single crop and fixed intrinsics. All original edge, blade, observation geometry, '
                          'solver responses and refusal reasons must match exactly except the different packet '
                          'digests and timestamps of processing. No access outside measured support. '
                          'Keep all 48 accepted and 20 refused, zero new accepts. Include first reader call '
                          'and host solve, each <=100 ms and each device <=200 ms. Decode and crop outside '
                          'the solver clock. This does not measure physical acquisition or simulated motion.')


def one(stream,camera,folder,log,key):
    frame = log['captures'][key]
    stamp,image = frame['stamp'],frame['sha256']
    q = sag.reach.joint(folder,log,key,image)
    inputs = window.crop(readers.seq.frame(folder,key,log['captures']))
    captured = {}
    solve = pair.depth.estimate
    def record(config,photo,joints,station,baseline):
        require(not captured,'repeated measurement')
        result = solve(config,photo,joints,station,baseline)
        captured.update(photo=photo,baseline=baseline,estimate=result)
        return result
    fn = fast.measure_overlap
    estimate = FunctionType(fn.__code__,dict(fn.__globals__,overlap=window))
    with patch.object(pair.depth,'estimate',record):
        timing = estimate(stream,camera,inputs,image,stamp,q,image,stamp)
    require(timing['pixels'] == window.overlap.bridge.optics.fingerprint(inputs),'unbound cropped pixels')
    return dict(timing=timing,**captured)


def capture():
    reg = registration()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',reg)
    files = {}
    config = sag.reach.constants()
    with window.channel(*entry.archive.constants()) as camera:
        for group,folder,keys in old.groups():
            stream = pair.Stream(config,lip.station(folder),None,None)
            log = read(folder/'run.json')
            path = OUT/(group+'_'+folder.name+'.json')
            write(path,{key:one(stream,camera,folder,log,key) for key in keys})
            files[path.name] = sha(path)
            print('locked',path.name,flush=True)
    require(reg == registration(),'changed optical sources')
    write(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files=files))
    print(sha(OUT/'lock.json'),flush=True)


def signature(record):
    photo,timing = record['photo'],record['timing']
    require(photo['sha256'] == timing['image'] and photo['digest'] == timing['pixels']
            and timing['compatible'] == record['estimate']['compatible'],'inconsistent host result')
    def observation(item):
        if item['issue']:
            return dict(issue=item['issue'])
        call = item['call']
        result = call['observation']
        require(call['bound'] is result['bound'] is True and call['late'] is False
                and result['digest'] == timing['pixels']
                and 0 <= call['reader_ms'] <= call['ms'] == item['ms'] <= 200,'invalid reader binding')
        return dict(agreement=call['agreement'],observation={k:v for k,v in result.items() if k != 'digest'})
    return pair.digest(dict(image=photo['sha256'],stamp=timing['stamp'],edge=observation(photo['edge']),
                            blade=observation(photo['blade']),baseline=record['baseline'],estimate=record['estimate']))


def summarize(rows):
    require(len(rows) == len({r['image'] for r in rows}) == len({r['pixels'] for r in rows}) == 68,
            'incomplete or repeated frame')
    n = sum(r['match'] for r in rows)
    accepted = sum(r['accepted'] for r in rows)
    false = sum(r['accepted'] and not r['prior_accepted'] for r in rows)
    timely = sum(0 < r['ms'] <= 100 and r['readers_ok'] for r in rows)
    return dict(frames=len(rows),matched=n,accepted=accepted,false_accepts=false,within_100ms=timely,
                first_ms=rows[0]['ms'],median_ms=median(r['ms'] for r in rows),max_ms=max(r['ms'] for r in rows),
                previous_median_ms=median(r['prior_ms'] for r in rows),groups=dict(Counter(r['group'] for r in rows)),
                passed=(n,accepted,false,timely) == (68,48,0,68),
                new_families=0,acquisition=False,online=False,motion_authority=False)


def score(pin):
    lock = read(OUT/'lock.json')
    require(pin == sha(OUT/'lock.json') and lock['start'] == sha(OUT/'start.json')
            and read(OUT/'start.json') == registration(),'wrong sealed window')
    rows = []
    for group,folder,keys in old.groups():
        name = group+'_'+folder.name+'.json'
        require(lock['files'][name] == sha(OUT/name),'changed optics')
        a,b = read(old.OUT/name),read(OUT/name)
        require(list(a) == list(b) == list(keys),'changed schedule')
        for key in keys:
            x,y = a[key]['timing'],b[key]['timing']
            require(x['pixels'] != y['pixels'] and x['image'] == y['image'],'wrong image binding')
            rows.append(dict(group=group,slot=folder.name,key=key,image=x['image'],pixels=y['pixels'],
                             match=signature(a[key]) == signature(b[key]),accepted=y['compatible'],
                             prior_accepted=x['compatible'],ms=y['ns']['wall']/1.e6,prior_ms=x['ns']['wall']/1.e6,
                             readers_ok=all(0 <= y[k] <= 200 for k in ('edge_ms','blade_ms'))))
    result = summarize(rows)
    write(OUT/'scores.json',rows)
    write(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--capture',action='store_true')
    group.add_argument('--score')
    opts = parser.parse_args()
    if opts.capture:
        capture()
    else:
        score(opts.score)
