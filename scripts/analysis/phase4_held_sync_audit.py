"""Reconstruct both optical streams before comparing 383 steps with the paired parents."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import run_phase4_held_sync_v1 as run
from run_phase4_held_sync_v1 import (OUT,ID,HOME,DATA,ROOT,SLOTS,TAG,SERIAL,check,live,read,emit,sha,
                                      comparison as old,audit)
from phase4_held_residual import dual,lock,previous,peak,eye
import phase4_dual_confirmation_audit as shutter

REPORT = OUT/'held'
FIELD = OUT/'field'
WIDE = (*old.WIDE,TAG)
HD = old.HD
ORIGINAL = live.ORDERS
PREFIX = audit.FIELD


def exposure(d):
    frames = []
    for i,(name,hd) in enumerate(zip(WIDE,HD,strict=True)):
        q,x = d[name],d[hd]
        tick = old.TIMES[i]
        view = q.get('instant',q)
        check(view.get('tick',view.get('steps'))==x['steps']==tick and view['stamp']==x['stamp']
              and (i<2 or (q['hd']==hd and q['serial']==SERIAL and q['authority'] is False
                            and q['paired_digest']==x['digest'])),'asynchronous terminal image')
        frames.extend([q['digest'],x['digest']])
    check(len(set(frames))==6,'repeated image')
    return frames


def reference():
    with patch.object(live,'ORDERS',ORIGINAL):
        return run.registration()


def plan():
    files = read(OUT/'lock.json')
    cfg = read(run.SPEC)
    check(sha(run.SPEC)==run.PIN and files==run.seal() and read(OUT/'registration.json')==reference()
          and list(read(OUT/'outcomes.json'))==list(SLOTS),'unbound collection')
    return dict(id=ID,physical=sha(OUT/'lock.json'),protocol=run.PIN,code=sha(Path(__file__)),
                parents=cfg['groups'],prior=cfg['prior'],slots=list(SLOTS),times=list(old.TIMES),
                paired=[list(x) for x in zip(WIDE,HD,strict=True)],authority=False,qualification=False,independent_trials=0)


def read_case(n,files,cache):
    d = read(dual.evidence(OUT/n,files,'run.json'))
    if TAG not in d:
        check(n+'/'+TAG+'.npz' not in files,'orphan endpoint')
        return None
    images = exposure(d)
    hd = old.observe(ID,n,cache)
    views = [dual.image(OUT/n,files,key,d[key]['digest']) for key in WIDE]
    u = np.asarray(d['observations']['arrival']['call']['result']['u'],float)
    wide = [hd['wide'],previous.evidence(views[0],views[2],u),previous.evidence(views[1],views[2],u)]
    check(all(v['images']==[images[2*i],images[2*j]] for (i,j),v in zip(old.PAIRS,wide,strict=True)),
          'changed image instant')
    return dict(images=images,hd=hd,wide=wide)


def prefix(exp,d,r,observed,files,folder,nodes,tcp,u):
    # The inherited comparison treats every other npz as an original exposure.
    # Validate the one supplemental shutter separately, then require the exact original set.
    key = folder.name+'/'+TAG+'.npz'
    if TAG in d:
        shutter.shutter(d,r,files,folder.name,HD[-1],TAG,SERIAL)
        exposure(d)
    check((TAG in d)==(key in files),'incomplete final shutter')
    return PREFIX(exp,d,r,observed,{k:v for k,v in files.items() if k!=key},folder,nodes,tcp,u)


def pipeline(pin,predict):
    exp = SimpleNamespace(**vars(run))
    exp.parent_run = run.base
    exp.registration = reference
    with patch.object(live,'ORDERS',run.schedule(read(run.SPEC))),patch.object(audit,'FIELD',prefix):
        (audit.predict if predict else audit.score)(exp,pin)


def predict(pin):
    cfg = plan()
    check(cfg['physical']==pin and not REPORT.exists() and not FIELD.exists(),'different or repeated collection')
    REPORT.mkdir(exist_ok=False)
    emit(REPORT/'start.json',cfg)
    pipeline(pin,True)
    files,cache = read(OUT/'lock.json'),{}
    rows = {n:read_case(n,files,cache) for n in SLOTS}
    check(plan()==cfg and read(FIELD/'lock.json')==lock(FIELD),'changed during reconstruction')
    emit(REPORT/'predictions.json',dict(field=sha(FIELD/'lock.json'),rows=rows))
    emit(REPORT/'lock.json',lock(REPORT))
    print('optical seal',sha(REPORT/'lock.json'),flush=True)


def comparison(n,group,files,d,r):
    parent = DATA/group
    older = read(parent/'lock.json')
    check(sha(parent/'lock.json')==read(run.SPEC)['sources'][group],'different baseline')
    def bundle(root,keys):
        result = {}
        for k,v in keys.items():
            if k.startswith(n+'/') and k.endswith('.npz') and Path(k).stem not in ('support','setup',TAG):
                check(sha(root/k)==v,'changed paired record')
                if not Path(k).stem.startswith('psm'):
                    result[k] = v
        return result
    current,prior = bundle(OUT,files),bundle(parent,older)
    a = read(dual.evidence(parent/n,older,'run.json'))
    b = read(dual.evidence(parent/n,older,'result.json'))
    with (np.load(dual.evidence(parent/n,older,'support.npz'),allow_pickle=False) as x,
          np.load(dual.evidence(OUT/n,files,'support.npz'),allow_pickle=False) as y):
        same = {k:bool(np.array_equal(x[k],y[k])) for k in ('nodes','tcp','u','v')}
        check(len(y['nodes'])==len(y['tcp'])==383,'truncated motion')
    check(all(n+'/'+key+'.npz' in current for key in (*live.KEYS,*live.HD_KEYS,'second_park')),
          'incomplete reference')
    same.update(monitor=r['monitor']==b['monitor'],tracking=r['tracking']==b['tracking'],
                commands=d['recovery']['events']==a['recovery']['events'],images=current==prior)
    return dict(parent=group,images=len(current),identical=sum(v==prior.get(k) for k,v in current.items()),
                same=same,matched=all(same.values()))


def measurements(wide,ids):
    check(len(ids)==len(set(ids))==6 and len(wide)==3,'invalid evidence count')
    result = []
    for q,(i,j) in zip(wide,old.PAIRS,strict=True):
        axis = np.array(q['axis'])
        check(q['images']==[ids[2*i],ids[2*j]] and q['negative_controls']==4 and not q['authority']
              and q['ms']>0. and np.array_equal(axis,wide[0]['axis']) and
              all(q[k]==v for k,v in peak.screen(q['pairs'],axis).items()),'different movement evidence')
        result.append(q['bracket'])
    return dict(first=result[0],final=result[1],both=all(result[:2]),reset=result[2])


def grade(n,group,files,obs,original):
    d,r = [read(dual.evidence(OUT/n,files,k+'.json')) for k in ('run','result')]
    base = dict(verified=original['verified'],error=original['error'],steps=original['support']['steps'],
                closures=original['closures'],loss=original['damage']['lost'])
    if obs is None:
        check(TAG not in d and not base['verified'],'missing completed exposure')
        return dict(base,observed=False)
    check(exposure(d)==obs['images'] and obs['hd']['wide']==obs['wide'][0]
          and not d['released'] and d['closed'] and not d['returned'],'inconsistent endpoint')
    ms = shutter.shutter(d,r,files,n,HD[-1],TAG,SERIAL)
    wide = measurements(obs['wide'],obs['images'])
    label = old.grade(ID,n,obs['hd'])
    check(label['images']==obs['images'][1::2] and label['wide_images']==obs['images'][:4:2],
          'unbound material comparison')
    paired = comparison(n,group,files,d,r)
    past = read(old.OUT/'scores.json')[group][n]
    check(not paired['matched'] or label==past,'different reconstruction of identical exposure')
    return dict(base,observed=True,wide=wide,support=label,pair=paired,
                full_return=label['remaining_mm']<=.01,capture_ms=ms,
                negatives=sum(x['negative_controls'] for x in obs['wide']))


def summarize(rows):
    check(list(rows)==list(SLOTS),'missing slot')
    entries = [x for x in rows.values() if x['observed']]
    for x in entries:
        z = x['support']
        check(x['full_return']==(z['remaining_mm']<=.01) and x['negatives']==12
              and x['pair']['matched']==all(x['pair']['same'].values())
              and x['wide']['first']==z['wide'] and x['wide']['both']==(x['wide']['first'] and x['wide']['final'])
              and z['normal']==(z['local']['action']=='in_band' and
                  all(q['action']=='in_band' for q in z['loaded'].values())),'inconsistent result')
        for v in z['methods'].values():
            check(old.tests(v['states'],z['wide'])==v['tests'],'changed control')
    def count(items):
        normal = sum(x['support']['normal'] for x in items)
        return dict(n=len(items),normal=normal,abnormal=len(items)-normal)
    def method(m,k):
        return count([x for x in entries if x['support']['methods'][m]['tests'][k]])
    local = {}
    for m in eye.MODES:
        values = [x['support']['methods'][m]['states'] for x in entries]
        local[m] = dict(reset=method(m,'reset'),original=method(m,'original'),
            consecutive=method(m,'consecutive'),unresolved=[sum(v[i]=='unresolved' for v in values)
            for i in range(3)],combined=count([x for x in entries if x['wide']['both']
                                         and x['support']['methods'][m]['tests']['consecutive']]))
    return dict(attempts=len(rows),verified=sum(x['verified'] for x in rows.values()),
        matched=sum(x['pair']['matched'] for x in entries),observed=count(entries),
        histories=len({x['support']['history'] for x in entries}),steps=sum(x['steps'] for x in rows.values()),
        closures=sum(x['closures'] for x in rows.values()),full_return=count([x for x in entries if x['full_return']]),
        residual=count([x for x in entries if not x['full_return']]),local=local,
        wide={k:count([x for x in entries if x['wide'][k]]) for k in ('first','final','both','reset')},
        controls=sum(x['negatives'] for x in entries),authority=False,qualification=False,
        independent_trials=0,autonomous_completions=0)


def score(pin):
    cfg = plan()
    check(sha(REPORT/'lock.json')==pin and read(REPORT/'lock.json')==lock(REPORT)
          and read(REPORT/'start.json')==cfg and not (REPORT/'scores.json').exists(),'unverified optics')
    p = read(REPORT/'predictions.json')
    check(sha(FIELD/'lock.json')==p['field'] and read(FIELD/'lock.json')==lock(FIELD)
          and list(p['rows'])==list(SLOTS),'changed paired optics')
    pipeline(p['field'],False)
    files = read(OUT/'lock.json')
    res = read(FIELD/'summary.json')
    check(sha(FIELD/'scores.json')==res['scores'] and res['physical']==cfg['physical']
          and res['lock']==p['field'],'unbound physical score')
    original = read(FIELD/'scores.json')
    rows = {n:grade(n,g,files,p['rows'][n],original[n]) for n,g in zip(SLOTS,cfg['parents'],strict=True)}
    summary = summarize(rows)
    check(cfg==plan() and read(REPORT/'lock.json')==lock(REPORT),'changed evidence')
    emit(REPORT/'scores.json',rows)
    emit(REPORT/'summary.json',dict(summary,field=sha(FIELD/'summary.json'),physical=cfg['physical'],
                                   lock=pin,scores=sha(REPORT/'scores.json')))
    print('held seal',sha(REPORT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict')
    mode.add_argument('--score')
    opt = parser.parse_args()
    predict(opt.predict) if opt.predict else score(opt.score)
