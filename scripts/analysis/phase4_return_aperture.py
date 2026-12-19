"""Is a large post-cut opening visible? Retrospective optical ranking only, no threshold fit."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_aperture_state as sensor
import phase4_post_relief as prior
from phase4_post_partition import (DATA,HOME,ROOT,run,dual,POST,material,read,emit,check,sha,lock)
from phase4_material_transport import project,K

ID = 'phase4_return_aperture_v1'
OUT = DATA/ID
PIN = '7d763dbb6530c6a9e1455775ca801aa095313b6abf7ca2f8cff3d4a25c430a69'
PINS = {
    'phase4_visual_resume_v9':'099f4c4d83de26f9faba978d0725c269a8ab9d8444336a5d2d72dac746faea99',
    'phase4_visual_resume_v10':'12cb0577635198a69fa45f11b0dd577bc23efdaea3e678cb7216630342234996',
    'phase4_visual_resume_v11':'4a5688f62889c7b7cf249837637a91cc471c5c04ba9ec5a1a18a2b17525ac520',
    'phase4_visual_resume_v12':'5de1feab17c9c79fafa1c8e2af187bc8f420d85e8d5de9f7614ebcaf3dd7dae7',
    'phase4_visual_resume_v13':'ad26a32e47e850425f9772177962c5d92f31da793df6a01d13de47e16e733e1d',
    'phase4_visual_resume_v14':'a9a09d0f25a7e2c52f54b3ec6f4d6db7814b503d9d9057f1dbd49c7ecc17666b',
    'phase4_visual_resume_v15':'defb0dcc8206d101f199c763ee20921c820102600a72990aa01b5333e3dc2c4e',
    'phase4_visual_resume_v16':'51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818',
    run.ID:'c0a04286ad0aea15a50e33de9a0457fc9117a9158c60897c970f81a7be17746a'}
LEVELS = {'proximal':list(sensor.LEVELS),'distal':[4.,4.5,5.,5.5]}
METHODS = (*LEVELS,'change')
PARK = 'second_park'


def plan():
    groups = {}
    for g,h in PINS.items():
        p = HOME/g
        sub = 'recovery' if g==run.ID else 'resume'
        report = read(p/sub/'summary.json')
        check(sha(p/sub/'summary.json')==h==sha(DATA/g/sub/'summary.json')
              and report['physical']==sha(p/'lock.json')==sha(DATA/g/'lock.json')
              and report['scores']==sha(p/sub/'scores.json')==sha(DATA/g/sub/'scores.json'),
              'wrong active campaign')
        files = read(p/'lock.json')
        groups[g] = [n for n in run.SLOTS if n+'/'+POST+'.npz' in files]
    check(sha(prior.OUT/'summary.json')==PIN==sha(HOME/prior.ID/'summary.json')
          and read(prior.OUT/'summary.json')['scores']==sha(prior.OUT/'scores.json')
          and lock(prior.OUT)==read(prior.OUT/'lock.json'),'changed dynamics screen')
    paths = [Path(__file__),*(Path(m.__file__) for m in (sensor,sensor.direct,prior,material,
             sys.modules[project.__module__],sys.modules[dual.image.__module__]))]
    return dict(id=ID,pins=PINS,source=PIN,groups=groups,levels=LEVELS,methods=list(METHODS),
        inputs={k.relative_to(ROOT).as_posix():sha(k) for k in paths},
        authority=False,qualification=False,independent_trials=0,
        design='All available first third returns, including refusals, in V9-V16 and the matched '
        'large releases. Reuse native dual-bank aperture validation. Compare fixed proximal levels '
        '1.5 to 3 mm, fixed distal levels 4 to 5.5 mm and proximal widening since second park. '
        'Both banks with depth and deeper background, three distinct levels and original dispersion '
        'limit. Blank depth and uncut controls. Grade only after sealing images. Compare coverage '
        'and ordering against the right 9-22 chord exceeding the historical upper extension limit. '
        'For each mechanical history keep the full range under all optical noise draws. Test '
        'whether every alarm exceeds every normal, excluding no missing data from coverage. '
        'No threshold optimization, intervention or new independent cases. Even full separation '
        'on a single positive history cannot qualify an action.')


def width(view):
    seq = [q for q in view['sections'] if q]
    if len(seq)<3 or any(len({tuple(q['banks'][i]) for q in seq})!=len(seq) for i in (0,1)):
        return None
    data = np.asarray([q['width'] for q in seq],float)
    check(np.isfinite(data).all() and (data>0).all(),'invalid optical width')
    m = np.median(data)
    return float(m) if np.median(abs(data-m))<=.15 else None


def observe(g,n):
    folder = DATA/g/n
    files = read(HOME/g/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    a = d['observations']['arrival']
    axes = a['call']['result']
    check(a['digest']==axes['digest'] and axes['observed'] and axes['bound']
          and a['steps']==144 and d[PARK]['steps']==353 and d[POST]['shutter']['stamp']==d[POST]['stamp'],
          'wrong optical history')
    xyz = np.asarray(d['hold']['arrival']['reply']['facts']['xyz'])[:,0]
    keep = xyz[:,2]>0.
    check(keep.sum()>=3,'missing loading')
    centre = np.median(project(xyz[keep]),axis=0)
    basis = [np.asarray(axes[k],float) for k in ('front_m','u','v')]
    views,images = {},[]
    for k in ('arrival',PARK,POST):
        digest = (a if k=='arrival' else d[k])['digest']
        rgb,z,_ = dual.image(folder,files,k,digest)
        images.append(digest)
        entry = views[k] = {}
        for label,levels in LEVELS.items():
            with patch.object(sensor,'LEVELS',tuple(levels)):
                value = sensor.observe((rgb,z),*basis,K,centre,axes['half_mm'])
                blank = sensor.observe((rgb,np.zeros_like(z)),*basis,K,centre,axes['half_mm'])
                check(not any(blank['sections']),'missing depth interpreted as an opening')
                entry[label] = value
    check(len(set(images))==3,'repeated image')
    delta = sensor.direct.difference(views[PARK]['proximal'],views[POST]['proximal'],basis[1],K)
    values = {k:width(q) for k,q in views[POST].items()}
    values['change'] = delta['opening_mm']
    return dict(images=images,views=views,delta=delta,values=values,negative_depth=6,
                uncut=sum(width(q) is not None for q in views['arrival'].values()),authority=False)


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {}
    for g,names in cfg['groups'].items():
        rows[g] = {n:observe(g,n) for n in names}
        print('read',g,len(names),flush=True)
    check(plan()==cfg,'changed source')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,obs):
    p = DATA/g/n
    files = read(HOME/g/'lock.json')
    d = read(dual.evidence(p,files,'run.json'))
    with np.load(dual.evidence(p,files,'support.npz'),allow_pickle=False) as f:
        nodes = f['nodes']
    j = d[POST]['steps']
    check(j==d['third_arrival']['steps']+53 and obs['images'][-1]==d[POST]['digest']
          and all(obs['values'][k]==width(v) for k,v in obs['views'][POST].items())
          and obs['values']['change']==obs['delta']['opening_mm'],'different measurement')
    frames = nodes[[143,352,j-1]]
    truth = material.spans(frames[0],frames[-1])
    return dict(origin=sha256(frames.tobytes()).hexdigest(),tick=j,actual=truth,images=obs['images'],
                authority=False,negative_depth=obs['negative_depth'],uncut=obs['uncut'],values=obs['values'])


def summarize(rows,cfg):
    check({g:list(v) for g,v in rows.items()}==cfg['groups'],'wrong cohort')
    origins = {}
    seq = [x for v in rows.values() for x in v.values()]
    for x in seq:
        check(not x['authority'] and x['negative_depth']==6 and len(set(x['images']))==3
              and list(x['values'])==list(METHODS),'changed controls')
        group = origins.setdefault(x['origin'],[])
        check(not group or group[0]['actual']==x['actual'],'unmatched material')
        group.append(x)
    def label(x):
        return x['actual']['right']['action']
    tests = {}
    for k in METHODS:
        ranges = {}
        for key,group in origins.items():
            samples = [v['values'][k] for v in group if v['values'][k] is not None]
            ranges[key] = dict(status=label(group[0]),n=len(group),seen=len(samples),
                               low=min(samples,default=None),high=max(samples,default=None))
        alarm = [x for x in ranges.values() if x['status']=='overstretch_veto']
        normal = [x for x in ranges.values() if x['status']=='in_band']
        pairs = [(a['low'],n['high']) for a in alarm for n in normal
                 if a['n']==a['seen'] and n['n']==n['seen']]
        seen = sum(x['seen'] for x in ranges.values())
        ordered = sum(a>b for a,b in pairs)
        tests[k] = dict(seen=seen,ranges=ranges,ordered=ordered,comparable=len(pairs),
                        separated=bool(pairs and seen==len(seq) and ordered==len(normal)*len(alarm)
                            and len(normal)+len(alarm)==len(origins) and not any(x['uncut'] for x in seq)))
    return dict(n=len(seq),histories=len(origins),alarms=sum(label(x)=='overstretch_veto' for x in seq),
        alarm_histories=sum(label(group[0])=='overstretch_veto' for group in origins.values()),
        tests=tests,blank_depth=6*len(seq),uncut=sum(x['uncut'] for x in seq),
        authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'start.json')==cfg and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unverified source')
    rows = {g:{n:grade(g,n,x) for n,x in v.items()} for g,v in read(OUT/'predictions.json').items()}
    summary = summarize(rows,cfg)
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'source changed')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(summary,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
