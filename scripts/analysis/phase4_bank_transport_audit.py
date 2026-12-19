"""Matched post-cut measurements. No authority and no change to the sealed contour study."""
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn')]
import phase4_material_transport_audit as previous
from phase4_material_transport_audit import (ROOT,HOME,DATA,SLOTS,read,emit,check,sha,landmarks,lock,
    history,tags,record,SMALL,LARGE,NORMAL,BATCHES,metrics,validate)
import phase4_bank_transport as eye

ID = 'phase4_bank_transport_v1'
OUT = DATA/ID
PIN = 'cf857ddf916254e73c07e082b37c3d8a0184210b83fce81a75ce4b311c06bb5c'
BASE = HOME/previous.ID


def plan():
    s = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and sha(BASE/'scores.json')==s['scores'] and
          sha(BASE/'lock.json')==s['lock'] and read(BASE/'start.json')==previous.plan()
          and sha(BASE/'start.json')==read(BASE/'lock.json')['start'],'changed contour experiment')
    paths = [Path(__file__)]+[Path(m.__file__) for m in (previous,eye,eye.aperture,eye.aperture.direct,
             eye.local,eye.prior)]+[ROOT/'scripts/vision/phase4_left_motion.py']
    return dict(id=ID,parent=PIN,methods=list(eye.METHODS),inputs={
        p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Exploratory. Inspected representative corner and slit motion before selecting these '
               'hypotheses. Keep all 41 later frames of the 12 archived histories and all refusals. '
               'Start at the original loaded optical stations, then keep their observed per-row '
               'width change at the second park (chord or transverse projection). Do not reset. '
               'After the second cut, measure left outer translation at the visible material corner '
               'or on the adjacent jaw. Estimate inner translation at the apparent right lip or '
               'the midpoint of both lips using at least three matched optical sections, depth '
               'support and the original 0.15 mm dispersion gate. Test the difference of the two '
               'translations as a common width increment. These are proxy hypotheses, not point '
               'identities or four independent temporal tracks. Require both missing-depth controls '
               'to refuse. Compare all eight, plus unanimous usable classifications with <=0.15 mm '
               'spread and corroborated outer direction. Measure interval coverage descriptively. '
               'Keep only if all recovery and all V16 classifications agree, including the observed '
               'subset for individual measurements, without false pull, false normal, veto or '
               'missing, and no worse than recorded in any cohort. Report 200 ms separately. '
               'Use sealed previous mechanical scores only after the optical lock. No extra action, '
               'slip inference, automatic release, autonomous recovery or qualification.')


def observe(batch,k):
    folder,d,files = history(batch,k)
    a = record(d,'arrival')
    ref = a['call']['result']
    check(ref['bound'] and ref['observed'] and ref['digest']==a['digest'],'unbound axis')
    p = d['hold']['second_park']['reply']
    check(p['facts']==d['hold']['arrival']['reply']['facts'],'different loaded points')
    arrays = dict(loaded=landmarks(p),parked=landmarks(p['current']),
                  axes=np.array([ref[v] for v in ('front_m','u','v')]),half=np.array(ref['half_mm']))
    images = []
    for i,key in enumerate(tags(batch,k)):
        path = folder/(key+'.npz')
        check(sha(path)==files[k+'/'+path.name],'wrong image')
        with np.load(path,allow_pickle=False) as f:
            check(f.files==['rgb','depth','valid'],'extra channels')
            frame = tuple(f[n] for n in f.files)
            for name,image in zip(f.files,frame,strict=True):
                arrays[f'{name}_{i}'] = image
        images.append(eye.fingerprint(frame))
        check(images[-1]==record(d,key)['digest'],'unbound exposure')
    buf = BytesIO()
    np.savez(buf,**arrays)
    r = subprocess.run([sys.executable,'-I','-B',str(Path(eye.__file__).resolve())],
                        input=buf.getvalue(),capture_output=True,timeout=120)
    check(r.returncode==0,r.stderr[-1200:].decode(errors='replace'))
    result = json.loads(r.stdout)
    check(result['images']==images and len(result['steps'])==len(images)-2,'unbound prediction')
    return result


def predict():
    spec = plan()
    check(read(OUT/'start.json')==spec and not (OUT/'predictions.json').exists(),'repeat prediction')
    output = {}
    for batch in BATCHES:
        output[batch] = {k:observe(batch,k) for k in SLOTS}
        print(batch,'ready',flush=True)
    check(spec==plan(),'changed observer')
    emit(OUT/'predictions.json',output)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)

def grade(batch,k,pred,old):
    folder,d,files = history(batch,k)
    check(pred['images']==[record(d,key)['digest'] for key in tags(batch,k)] and
          sha(folder/'support.npz')==files[k+'/support.npz'],'changed images or material')
    with np.load(folder/'support.npz',allow_pickle=False) as f:
        nodes = f['nodes']
    start = old['frames'][0]['methods']['recorded']
    check(all(pred['initial']['chord'][name]==start[name] for name in ('rows','action')) and
          abs(start['mm']-pred['initial']['chord']['mm'])<1.e-8,'different original baseline')
    frames = []
    for v,prev in zip(pred['steps'],old['frames'][1:],strict=True):
        tick = prev['tick']
        check(tick==d[prev['key']]['steps'],'wrong frame')
        poses = nodes[[143,tick-1],4:8][:,:,[1,14]]
        delta = previous.width(poses[0])-previous.width(poses[1])
        check(np.isfinite(delta).all() and abs(previous.policy(delta)['mm']-prev['reference']['mm'])<1.e-8,
              'wrong material')
        same = dict(recorded=prev['same']['recorded'])
        for name,m in v['widths'].items():
            same[name] = previous.policy(np.where(np.isin(np.arange(4,8),m['rows']),delta,np.nan))
        frames.append(dict(key=prev['key'],tick=tick,reference=prev['reference'],history=prev['history'],
                      same=same,methods=dict(recorded=prev['methods']['recorded'],**v['widths']),
                      witness=v['witness'],agreement=v['agreement'],change=v['change'],jaw=v['jaw'],
                      ms=v['ms'],negatives=v['negatives']))
    return dict(initial=pred['initial'],frames=frames)


def agreement(frames):
    used = correct = pulls = missed = false = clear = covered = intervals = 0
    for f in frames:
        state = f['agreement']['state']
        outcome = f['reference']['action']
        span = f['agreement']['interval']
        if span:
            intervals += 1
            covered += int(span[0]<=f['reference']['mm']<=span[1])
        used += int(state!='unresolved')
        correct += int(state==outcome)
        pulls += int(outcome=='would_pull')
        missed += int(outcome=='would_pull' and state!=outcome)
        false += int(outcome!='would_pull' and state=='would_pull')
        clear += int(outcome!='in_band' and state=='in_band')
    return dict(n=len(frames),used=used,correct=correct,pulls=pulls,missed=missed,false_pull=false,
                false_clear=clear,intervals=intervals,covered=covered)


def summarize(rows):
    check(list(rows)==list(BATCHES),'missing batch')
    groups = {}
    timing = []
    for batch,cases in rows.items():
        check(list(cases)==list(SLOTS),'missing slot')
        frames = []
        for slot,item in cases.items():
            check([f['key'] for f in item['frames']]==tags(batch,slot)[2:],'missing frame')
            for initial in item['initial'].values():
                validate(initial)
            for f in item['frames']:
                methods = f['methods']
                check(list(methods)==list(f['same'])==['recorded',*eye.METHODS] and f['negatives']==2
                      and f['agreement']==eye.agreement(methods,f['witness']) and 0.<f['ms']<1.e5,
                      'changed result')
                timing.append(f['ms'])
                frames.append(f)
        scores = {key:metrics(frames,key) for key in frames[0]['methods']}
        groups[batch] = dict(scores=scores,agreement=agreement(frames),n=len(frames),
                             distinct=len(set(f['history'] for f in frames)))
    retain = {m:all(g['scores'][m]['correct']==g['scores'][m]['same']==g['n'] for g in groups.values())
              for m in eye.METHODS}
    retain['agreement'] = all(g['agreement']['correct']==g['n'] for g in groups.values())
    return dict(groups=groups,consider=retain,median_ms=float(np.median(timing)),
                within_200_ms=sum(t<=200. for t in timing),negative_checks=2*len(timing),
                new_trials=0,authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan() and not (OUT/'scores.json').exists(),'unsealed estimates')
    predictions = read(OUT/'predictions.json')
    history_rows = read(BASE/'scores.json')
    rows = {batch:{k:grade(batch,k,predictions[batch][k],history_rows[batch][k])
                   for k in SLOTS} for batch in BATCHES}
    s = summarize(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,parent=PIN,scores=sha(OUT/'scores.json'),lock=pin))
    for name,g in s['groups'].items():
        print(name,g['n'],{k:[v['correct'],v['refused'],v['missed'],v['false_pull']]
                            for k,v in g['scores'].items()},g['agreement'],flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--register']:
        spec = plan()
        OUT.mkdir(exist_ok=False)
        emit(OUT/'start.json',spec)
        print('seal',sha(OUT/'start.json'),flush=True)
    elif sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --register, --predict or --score LOCK')
        score(sys.argv[2])
