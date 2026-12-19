"""Post-hoc optical replay. Keep the original acceptance test and every veto intact."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','vision','tests','learn','build')]
import run_phase4_stage_views_v1 as exp
import phase4_stage_views_audit as stage
import phase4_shaft_transfer_audit as shaft
from phase4_stage_views_audit import (ROOT,HOME,read,sha,emit,check,lock,source,SLOTS,old,eye,dual,
                                      HD,WIDE,TICKS,stationary,direction)

ID = 'phase4_stage_support_v2'
OUT = exp.DATA/ID
GROUPS = (*shaft.GROUPS,exp.ID)
PRIOR = {
    shaft.past.ID:'93a608f3177c5b1103b85d6373dd95c678ab0e90b2fb2c5bb47bd1a2246fdcb6',
    stationary.ID:'b083c4afe1aa42d55333e814ceec4d7391567a245a9a8221c71ee62af3e9a7ff',
    shaft.BALANCE.name:'f8bfc58c594b865934efaede57aa0537f2f320b56d1a11a6971a661c5ebdba48',
    exp.ID+'/fixture':'9428c9e51ad5e248848400783ff8271a2a5fc68e89e6a4575ee41ea443d2483a',
    shaft.ID:'3ca3b54e8a988176fcbaabc85f82c5d3eb9a138df9dea7b40942fc1644318f40'}
BRANCHES = ('sum_only','bilateral','local','interval_local','combined','conservative')


def plan():
    parents = {}
    for key,pin in PRIOR.items():
        f = HOME/key
        check(sha(f/'summary.json')==pin,'unknown parent')
        parents[key] = read(f/'summary.json')
    live = parents[exp.ID+'/fixture']
    history = parents[shaft.ID]
    for p,pin in ((stationary.OUT,parents[stationary.ID]['lock']),
                  (shaft.OUT,history['history_lock']),(shaft.OUT/'paired',history['fresh']),
                  (exp.REPORT,live['lock'])):
        check(sha(p/'lock.json')==pin and read(p/'lock.json')==lock(p),'changed optics')
    check(live['physical']==sha(exp.OUT/'lock.json') and history['paired']==PRIOR[exp.ID+'/fixture']
          and stage.registration(exp,live['physical'])==read(exp.REPORT/'start.json')
          and shaft.plan()==read(shaft.OUT/'start.json'),'different calibration')
    sources = [Path(__file__),exp.wall.single.WORKER,*(Path(m.__file__) for m in
               (exp,stage,stationary,stationary.eye,shaft,shaft.eye,old,eye,exp.adjacent))]
    return dict(id=ID,parents=PRIOR,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        methods=list(BRANCHES),design='Post-hoc. All parent results have been seen. Replay the original '
        'single-image inner surface detector on the three closed-stage HD exposures. Check the archived supplement or adjacent path at '
        '390. No old inner point reuse, no material input. Compare calibrated wide outline sum with '
        'relative full width. Test sum, individual sides, local support, original interval with refreshed '
        'local evidence, their combination and intersection. A normal reference requires three loaded '
        'chords, relative full width and two tools in the original band. Retain every frame and report '
        'duplicates. Any false quiet excludes that hypothesis. No control, qualification or threshold change.')


def refreshed(ask,frame,view,base,ref,info,stored):
    # Reuse the single-exposure call in phase4_occluded_support.read, never a previous inner point.
    _,shot = exp.adjacent.PRIMARY(ask,None,frame)
    direct = shot['reply']
    primary = view['primary']
    current = primary['reply']['current']
    check(shot['ids']==[primary['ids'][1]]*2 and direct['points']==current['points']
          and direct['current'] is None and primary['reply']['facts']==ref['facts'],
          'unbound single-frame detection')
    if stored is not None and 'supplement' in stored:
        check(stored['supplement']['accepted'] and direct==stored['supplement']['direct'],
              'stage detector did not reproduce')
    data = dict(axes=np.array([info['u'],info['v']],float),half=np.array(info['half_mm']))
    for i,(sample,r) in enumerate(((base,ref),(frame,direct))):
        stations = old.landmarks(r).copy()
        if i:
            stations[:,0] = 0.
        for key,x in zip(eye.jaw.FIELDS,(*sample,stations),strict=True):
            data[key+'_'+str(i)] = x
    buf = BytesIO()
    np.savez(buf,**data)
    worker = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
        input=buf.getvalue(),capture_output=True,timeout=120)
    check(worker.returncode==0,worker.stderr[-640:].decode(errors='replace'))
    result = json.loads(worker.stdout)
    check(result['images']==view['hd']['images'] and not result['authority'] and result['negatives']==2
          and list(result['methods'])==list(eye.METHODS),'unknown exposure')
    return dict(local={k:result['methods'][k] for k in stationary.eye.LOCAL},images=result['images'],
                inner=[r['facts']['by_column'][2] for r in (current,direct)],reproduced=stored is not None,
                negative_controls=result['negatives'],direct=direct)


def replay(ask,name,files,visual):
    root = exp.OUT/name
    d = read(source(root,files,'run.json'))
    info = d['observations']['arrival']['call']['result']
    ref = visual['loaded']['reply']
    base = dual.image(root,files,'arrival',info['digest'])
    check(ref==d['hold']['arrival']['reply'],'changed reference')
    out = []
    for j,(tag,wide,tick) in enumerate(zip(HD,WIDE,TICKS,strict=True)):
        v = visual['frames'][tag]
        frame = dual.image(root,files,tag,d[tag]['digest'])
        check(d[tag]['steps']==tick and d[wide]['digest']==v['wide'] and
              d[tag]['stamp']==d[wide]['stamp'],'wrong clock')
        stored = d['cycles']['2']['hold'][tag] if j==0 else None
        if stored is not None:
            key = 'third_confirm'
            previous = dual.image(root,files,key,d[key]['digest'])
            check(stored['initial_reply']==v['primary']['reply'] and stored['ids']==v['primary']['ids'],
                  'different initial path')
            if 'supplement' not in stored:
                a = exp.adjacent
                prev,now = (a.source.select(q[:2],a.source.axes(a.CHOICE)) for q in (previous,frame))
                result = a.bridge(ask,stored['initial_reply'],prev,now,stored['ids'])
                check(result['accepted'] and result==stored['adjacent'] and
                      result['anchored']==stored['reply']['current'],'different adjacent path')
        x = refreshed(ask,frame,v,base,ref,info,stored)
        if stored is not None:
            x['route'] = 'supplement' if 'supplement' in stored else 'adjacent'
        if j:
            check(v['view']['images'][3:]==[x['images'][1],v['wide']],'unpaired evidence')
            x['support'] = stationary.assess(v['view']['measurements'],x['local'],read(exp.SPEC)['radii'])
        out.append(dict(x,tick=tick,wide=v['wide']))
    return out


def hypotheses(sides,local,interval_joint):
    check(len(sides)==2 and all(x is None or shaft.eye.number(x) for x in sides)
          and type(local) is type(interval_joint) is bool and (local or not interval_joint),'invalid evidence')
    total = None if None in sides else sum(sides)
    label = direction(total)
    quiet = label=='quiet'
    bilateral = quiet and all(direction(x)=='quiet' for x in sides)
    return dict(mm=total,label=label,sides=sides,authority=False,tests=dict(sum_only=quiet,
        bilateral=bilateral,local=local,interval_local=interval_joint,combined=bilateral and local,
        conservative=bilateral and interval_joint))


def combine(motion,optics):
    check(motion['tick']==optics['tick'] and not motion['authority'] and not optics['authority']
          and optics['negative_controls']==8,'unpaired sources')
    sides = motion['methods']['monotone']['mm']['wide_outline']
    c = optics['consistent']
    decision = hypotheses(sides,c['local'],c['joint'])
    for i in (0,1):
        absent = list(sides)
        absent[i] = None
        test = hypotheses(absent,True,True)
        check(not any(test['tests'][k] for k in ('sum_only','bilateral','combined','conservative')),
              'accepted missing side')
    return dict(decision,tick=motion['tick'],wide=motion['ids'],hd=optics['images'],
                local=optics['local'],negative_controls=2)


def predict():
    spec = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',spec)
    files = read(exp.OUT/'lock.json')
    history = read(stationary.OUT/'predictions.json')
    views = read(exp.REPORT/'predictions.json')
    motion = read(shaft.OUT/'predictions.json')
    motion[exp.ID] = read(shaft.OUT/'paired/predictions.json')
    hd = exp.hd
    samples = {}
    with (exp.wall.development(),patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        for name in SLOTS:
            samples[name] = replay(ask,name,files,views[name])
            print('replayed',name,flush=True)
    history[exp.ID] = {n:[dict(x['support'],tick=x['tick'],images=x['images']) for x in seq[1:]]
                       for n,seq in samples.items()}
    rows = {}
    for g in GROUPS:
        rows[g] = {n:[combine(x,y) for x,y in zip(motion[g]['answers'][n],history[g][n],strict=True)]
                   for n in SLOTS}
    check(plan()==spec,'changed study')
    emit(OUT/'predictions.json',dict(samples=samples,rows=rows))
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(x,y,z,wide,hd,loaded):
    check(x['tick']==y['tick']==z['tick'] and x['wide']==wide and x['hd']==hd and
          x['negative_controls']==2 and not x['authority'],'unbound images')
    full = y['relative']['full']
    check(set(loaded)=={'left','right','full'} and len(z['arms'])==2 and np.isfinite(z['arms']).all(),
          'missing material or tools')
    reference = (full['action']=='in_band' and all(v['action']=='in_band' for v in loaded.values())
                 and all(abs(v)<=.12 for v in z['arms']))
    check(reference==z['reference'],'changed target')
    return dict(x,actual=full['mm'],target=dual.LABEL[full['action']],reference=reference,
                left=loaded['left']['action'],arms=z['arms'])


def stats(rows):
    n = sum(x['reference'] for x in rows)
    tests = {}
    for k in BRANCHES:
        accepted = [x for x in rows if x['tests'][k]]
        count = sum(x['reference'] for x in accepted)
        tests[k] = dict(true=count,false=len(accepted)-count,missed=n-count)
    return dict(n=len(rows),normal=n,unique_wide=len({tuple(x['wide']) for x in rows}),
        local_readable=sum(all(m['action']!='missing' for m in x['local'].values()) for x in rows),
        width=dict(correct=sum(x['label']==x['target'] for x in rows),
                   false_quiet=sum(x['target']!='quiet' and x['label']=='quiet' for x in rows),
                   unknown=sum(x['label']=='unresolved' for x in rows),
                   changed=sum(x['target']!='quiet' for x in rows)),tests=tests)


def summarize(rows,progress):
    check(list(rows)==list(GROUPS) and list(progress)==list(SLOTS)
          and all(list(table)==list(SLOTS) for table in rows.values()),'incomplete study')
    for name,seq in progress.items():
        check([x['tick'] for x in seq]==list(TICKS) and [x['reproduced'] for x in seq]==[True,False,False]
              and all(x['negative_controls']==2 for x in seq)
              and [x['tick'] for x in rows[exp.ID][name]]==list(TICKS[1:]),'incomplete replay')
    for group in rows.values():
        for cases in group.values():
            for x in cases:
                t = x['tests']
                test = hypotheses(x['sides'],t['local'],t['interval_local'])
                check(all(x[k]==v for k,v in test.items()) and len(set(x['wide']+x['hd']))==4
                      and x['negative_controls']==2,'changed hypothesis')
    groups = {g:[x for cases in table.values() for x in cases] for g,table in rows.items()}
    old = [x for g in shaft.GROUPS for x in groups[g]]
    new = groups[exp.ID]
    check(len(old)==104 and len(new)==8,'missing observation')
    return dict(history=stats(old),current=stats(new),groups={g:stats(seq) for g,seq in groups.items()},
        reproduced=sum(seq[0]['reproduced'] for seq in progress.values()),
        routes={k:sum(seq[0]['route']==k for seq in progress.values()) for k in ('supplement','adjacent')},
        inner_counts=[sum(x['inner'][i] for seq in progress.values() for x in seq[1:]) for i in (0,1)],
        negatives=2*(len(old)+len(new))+2*len(SLOTS)*len(TICKS),
        independent_trials=0,authority=False,qualification=False,autonomous_completions=0)


def score(pin):
    spec = read(OUT/'start.json')
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT) and spec==plan()
          and not (OUT/'scores.json').exists(),'changed replay')
    for k in PRIOR:
        check(sha(HOME/k/'scores.json')==read(HOME/k/'summary.json')['scores'],'changed reference')
    history = read(HOME/shaft.past.ID/'scores.json')
    balance = read(shaft.BALANCE/'scores.json')
    live = read(HOME/exp.ID/'fixture/scores.json')
    data = read(OUT/'predictions.json')
    pairs = data['samples']
    rows = {}
    for g,group in data['rows'].items():
        cases = rows[g] = {}
        for name,seq in group.items():
            result = cases[name] = []
            if g==exp.ID:
                q = live[name]['rows']
                for x,y,p in zip(seq,q[1:],pairs[name][1:],strict=True):
                    check(p['local']==x['local'] and p['images'][1]==y['images'][0]
                          and y['images'][1]==p['wide'] and pairs[name][0]['wide']==q[0]['images'][1],
                          'wrong stage sample')
                    result.append(grade(x,y,y,[q[0]['images'][1],y['images'][1]],p['images'],y['loaded']))
            else:
                r = history[g][name]
                ids = r['images']
                for j,(x,y,z) in enumerate(zip(seq,r['frames'],balance[g][name],strict=True)):
                    check(z['history']==y['history'] and x['tests']['local']==z['consistent']['local'],
                          'changed historical comparison')
                    result.append(grade(x,y,z,[ids[2],ids[4+2*j]],[ids[0],ids[3+2*j]],y['absolute']))
    result = summarize(rows,pairs)
    check(read(OUT/'lock.json')==lock(OUT) and spec==plan(),'changed study')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    if args.predict:
        predict()
    else:
        score(args.score)
