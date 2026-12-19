"""Image-only two-patch translations followed by a separate local and bilateral audit."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

import phase4_outer_ray_split as previous
from phase4_outer_ray_split import (parent,dual,xyz,HD,ROOT,HOME,DATA,sha,emit,read,check,lock,optics)
import phase4_patch_motion as eye
import phase4_pull_cadence as material

ID = 'phase4_surface_motion_v1'
OUT = DATA/ID
PIN = '01b9242e77619676054d8b439ee1a17a1c43c7965b6fce23ca362fff47e6a528'
NORMAL = 'phase4_visual_resume_v16'
CHALLENGE = 'phase4_stage_views_v1'
FRESH = 'phase4_right_lead_v1'
EXTRA = {
    CHALLENGE:['fixture','9428c9e51ad5e248848400783ff8271a2a5fc68e89e6a4575ee41ea443d2483a',
               'efc5214e419c3a4522cfbcdebb08c5da8320504c8adf9b77c7511ab6a48c5ea8'],
    NORMAL:['resume','51d3d98b42f9056a2dd7f3c2ee90c7fbe03385f040a5d6c3cb4238e0d1677818',
            '293d23bdd418691822045e41b5ee1e09b38b07bb785d09696b6412b30cfe3fa0'],
    FRESH:['dual','edf5c1460d9177f37ceac5e887b9f39dfda3920a1ebef147bca005a188560952',
           '49b5b3b5da791f670be2544589d47ca04c96da2ad43391d8bf703a16b0fa118a']}
METHODS = ('static',*eye.MODES)


def schedule(g,n):
    if g==parent.retry.ID:
        return [(k,t) for i,(tag,t) in enumerate(zip(HD,parent.previous.TIMES,strict=True))
                for k in (tag,*(a for a,b in parent.extra_names(i)))]
    if g==parent.still.ID:
        return list(zip(parent.still.KEYS,parent.still.TIMES,strict=True))
    if g==CHALLENGE:
        return list(zip(HD,(390,396,402),strict=True))
    if g==NORMAL:
        return list(zip(('third_confirm','third_stage','third_settled'),(375,390,391),strict=True))
    if g==FRESH:
        return [('third_confirm',500)]+([('third_stage',515)] if n==dual.SLOTS[2] else [])
    check(g in [parent.previous.ID+'/'+k for k in parent.previous.BRANCHES],'unknown challenge')
    return list(zip(HD,parent.previous.TIMES,strict=True))


def plan():
    p = previous.OUT
    cfg = read(p/'start.json')
    check(sha(p/'summary.json')==PIN==sha(HOME/previous.ID/'summary.json') and
          sha(p/'scores.json')==read(p/'summary.json')['scores']==sha(HOME/previous.ID/'scores.json')
          and cfg==previous.plan() and lock(p)==read(p/'lock.json'),'different diagnostic')
    physical = dict(cfg['physical'])
    for g,(key,pin,raw) in EXTRA.items():
        h = HOME/g
        check(sha(h/key/'summary.json')==pin==sha(DATA/g/key/'summary.json')
              and sha(h/key/'scores.json')==read(h/key/'summary.json')['scores']==sha(DATA/g/key/'scores.json')
              and sha(h/'lock.json')==raw==sha(DATA/g/'lock.json'),'different comparison')
        physical[g] = raw
    cases = {g:{n:[list(x) for x in schedule(g,n)] for n in
                (dual.SLOTS if g in (NORMAL,CHALLENGE) else parent.SLOTS)} for g in physical}
    check(sum(len(v) for group in cases.values() for v in group.values())==73,'wrong sample size')
    files = [Path(__file__),*(Path(m.__file__) for m in
             (previous,eye,parent,dual,optics,eye.local,material,sys.modules[eye.face.__module__],
              sys.modules[eye.local.metal.__module__]))]
    return dict(id=ID,prior=PIN,extra=EXTRA,cases=cases,physical=physical,methods=list(METHODS),
        inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},authority=False,qualification=False,
        independent_trials=0,design='Exploratory replay, all outcomes previously known. Reconstruct each '
        'third-near measurement under its original loaded reference. Compare keeping the last position, '
        'or updating the two patches independently by contour, depth or joint translation. Apply the '
        'original local width policy to each scale and direction. Withhold consensus for missing support, '
        'disagreement, a cycle over 0.12 mm or spread over 0.15 mm. All 46 earlier views, 12 normal '
        'third placements, 12 third-placement challenges and all 3 eligible right-leading views. '
        'Report local classification and bilateral exceptions separately. Require full normal coverage, '
        'no incorrect quiet on local anomalies, detection of both inward end views, no loss of previously '
        'verified control results and separately assess ability to distinguish whole-sheet disturbances. '
        'Never infer global support or permission to move from a local patch. No command, probe, '
        'time, contact, material truth or geometry labels supplied to image process.')


def worker(loaded,near,a,b):
    packet = BytesIO()
    np.savez(packet,**dict(zip(eye.FIELDS,(loaded,near,*a,*b),strict=True)))
    proc = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
        input=packet.getvalue(),capture_output=True,timeout=120)
    check(proc.returncode==0,proc.stderr[-680:].decode(errors='replace'))
    return json.loads(proc.stdout)


def validate(value,anchor,near,ids):
    check(value['images']==ids and len(set(ids))==2 and not value['authority'] and value['ms']>0.
          and value['baseline']==eye.measure(anchor,near) and list(value['methods'])==list(eye.MODES),
          'wrong optical input')
    for mode,x in value['methods'].items():
        records = x['fits']
        check(list(records)==list(map(str,eye.RADII)) and x==dict(fits=records,**eye.assess(anchor,near,records)),
              'different motion decision')
        for pair in records.values():
            check(len(pair)==2 and all(len(v)==2 for v in pair),'missing direction')
            for q in (q for side in pair for q in side if q is not None):
                check(len(q['mm'])==3 and np.linalg.norm(q['mm'])<=.75 and q['condition']>=1.e-4
                      and len(q['support'])==len(q['residual_mm'])==1+(mode=='joint')
                      and min(q['support'])>=12 and min(q['residual_mm'])>=0.,'unsupported translation')


def observe(g,n,views,cache):
    root = DATA/g
    files = read(root/'lock.json')
    d = read(dual.evidence(root/n,files,'run.json'))
    at = d['third_near']['steps']
    a = d['hold']['arrival']['reply']
    b = d['cycles']['2']['hold']['third_near']['reply']
    anchor,near = xyz(a),xyz(b['current'])
    initial = eye.measure(anchor,near)
    old = b['current']['measurement']
    check(at==(374 if g in (CHALLENGE,NORMAL) else 499) and d['observations']['arrival']['steps']==144
          and a['facts']==b['facts'] and initial['action']==old['action']=='in_band'
          and initial['rows']==old['rows'] and abs(initial['mm']-old['e_out_mm'])<1.e-8,
          'unverified loaded or near view')
    first = dual.image(root/n,files,'third_near',d['third_near']['digest'])
    seq = []
    for tag,t in views:
        check(d[tag]['steps']==t>at and d[tag]['sha256']==files[n+'/'+tag+'.npz'],'incorrect shutter')
        second = dual.image(root/n,files,tag,d[tag]['digest'])
        ids = [d['third_near']['digest'],d[tag]['digest']]
        key = (*ids,anchor.tobytes(),near.tobytes())
        if key not in cache:
            cache[key] = worker(anchor,near,first,second)
        value = cache[key]
        validate(value,anchor,near,ids)
        seq.append(dict(tag=tag,tick=t,observation=value))
    return dict(start=at,anchor=anchor.tolist(),near=near.tolist(),seq=seq)


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    results,cache = {},{}
    for g,group in cfg['cases'].items():
        results[g] = {n:observe(g,n,v,cache) for n,v in group.items()}
        print('replayed',g,len(cache),flush=True)
    check(cfg==plan(),'changed sources')
    emit(OUT/'predictions.json',results)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,case):
    root = DATA/g
    files = read(root/'lock.json')
    check(sha(root/'registration.json')==files['registration.json'],'different camera record')
    rotation,centre = parent.still.attribution.depth.prior.previous.work.sensor.validate_camera(
        read(root/'registration.json')['station'])
    with np.load(dual.evidence(root/n,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp,u = f['nodes'],f['tcp'],f['u']
    start = case['start']-1
    anchor,near = np.array(case['anchor']),np.array(case['near'])
    out = []
    for shot in case['seq']:
        t = shot['tick']-1
        value = shot['observation']
        validate(value,anchor,near,value['images'])
        idx = np.array(value['baseline']['rows'])-4
        frames = nodes[[143,start,t]]
        xyz = 1000.*((frames[:,4:8][:,:,[1,14]]-centre)@rotation)
        real = np.zeros_like(xyz)
        real[:,idx] = xyz[:,idx]
        local = eye.measure(real[0],real[2])
        check(local['rows']==value['baseline']['rows'],'different material stations')
        span = material.spans(nodes[143],nodes[t])
        arms = (1000.*((tcp[t,:,:,3]-tcp[start,:,:,3])@u)*[-1.,1.]).tolist()
        bilateral = all(x['action']=='in_band' for x in span.values()) and max(map(abs,arms))<=.12
        actual = np.median(xyz[2,idx]-xyz[1,idx],axis=0)
        methods = {'static':dict(state=value['baseline']['action'],mm=value['baseline']['mm'],
                                error_mm=np.linalg.norm(actual,axis=1).tolist())}
        for mode,m in value['methods'].items():
            deltas = []
            for pair in m['fits'].values():
                if all(x is not None for side in pair for x in side):
                    ab,ba = np.array([[x['mm'] for x in side] for side in pair]).transpose(1,0,2)
                    deltas.extend([ab,-ba])
            e = (np.linalg.norm(np.median(deltas,axis=0)-actual,axis=1).tolist() if len(deltas)==4 else None)
            widths = [v['mm'] for v in m['widths'] if v['mm'] is not None]
            methods[mode] = dict(state=m['state'],mm=float(np.median(widths)) if len(widths)==4 else None,
                error_mm=e,interval=m['interval'],cycle_mm=m['cycle_mm'])
        out.append(dict(tag=shot['tag'],tick=t+1,images=value['images'],ms=value['ms'],local=local,
            geometry=sha256(frames.tobytes()+tcp[[start,t]].tobytes()).hexdigest(),
            spans=span,arms_mm=arms,bilateral=bilateral,methods=methods))
    return out


def metrics(seq):
    result = {}
    for k in METHODS:
        pairs = [(x['methods'][k],x) for x in seq]
        usable = [(a,b) for a,b in pairs if a['state']!='unresolved']
        quiet = [b for a,b in usable if a['state']=='in_band']
        errors = [abs(a['mm']-b['local']['mm']) for a,b in pairs if a['mm'] is not None]
        endpoints = [a['error_mm'] for a,b in pairs if a['error_mm'] is not None]
        result[k] = dict(available=len(errors),resolved=len(usable),quiet=len(quiet),
            correct=sum(a['state']==b['local']['action'] for a,b in usable),
            false_quiet=sum(b['local']['action']!='in_band' for b in quiet),
            bilateral_exceptions=sum(not b['bilateral'] for b in quiet),
            median_abs_mm=float(np.median(errors)) if errors else None,
            median_motion_error_mm=np.median(endpoints,axis=0).tolist() if endpoints else None)
    return dict(n=len(seq),anomalous=sum(x['local']['action']!='in_band' for x in seq),
        bilateral_exceptions=sum(not x['bilateral'] for x in seq),methods=result)


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases']),'missing batch')
    unique,groups = {},{}
    all_views = []
    for g,table in rows.items():
        check(list(table)==list(cfg['cases'][g]),'missing attempts')
        for n,seq in table.items():
            check([[x['tag'],x['tick']] for x in seq]==cfg['cases'][g][n],'missing view')
            for x in seq:
                check(list(x['methods'])==list(METHODS) and len(set(x['images']))==2 and
                      x['bilateral']==(all(q['action']=='in_band' for q in x['spans'].values()) and
                      max(map(abs,x['arms_mm']))<=.12),'changed evidence')
                key = (*x['images'],x['geometry'])
                check(unique.setdefault(key,x)==x,'different repeat result')
                all_views.append(x)
        groups[g] = metrics([x for seq in table.values() for x in seq])
    single = list(unique.values())
    summary = metrics(single)
    ends = [seq[-1] for seq in rows[parent.previous.ID+'/both_in'].values()]
    check(len(all_views)==73 and len(ends)==2 and all(x['local']['action']=='would_pull' for x in ends),
          'changed comparison population')
    normal = groups[NORMAL]
    screen = {k:dict(normal_coverage=normal['methods'][k]['correct']==normal['n'],
        no_false_quiet=not summary['methods'][k]['false_quiet'],
        detects_both=all(x['methods'][k]['state']=='would_pull' for x in ends),
        no_bilateral_exceptions=not summary['methods'][k]['bilateral_exceptions']) for k in METHODS}
    return dict(views=metrics(all_views),unique=summary,groups=groups,screen=screen,
        states=len({x['geometry'] for x in single}),within_200_ms=sum(x['ms']<=200. for x in single),
        median_ms=float(np.median([x['ms'] for x in single])),qualification=False,authority=False,
        independent_trials=0)


def score(pin):
    cfg = plan()
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'different optical inputs')
    rows = {g:{n:grade(g,n,q) for n,q in group.items()} for g,group in read(OUT/'predictions.json').items()}
    result = summarize(rows,cfg)
    check(read(OUT/'lock.json')==lock(OUT) and plan()==cfg,'changed evidence')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    predict() if args.predict else score(args.score)
