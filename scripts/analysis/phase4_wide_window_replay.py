"""Full frozen READ replay on the exact rays of a centred, compact wide sensor. No commands."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import numpy as np

import phase4_wide_standoff as prior
from phase4_wide_standoff import ROOT,HOME,read,sha,check,emit,SLOTS,ROLES,trial,PREVIOUS,SETTINGS,host,bind
import phase4_wide_window as window

ID = 'phase4_wide_window_v1'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = '5e10823386ae36bb371279d12a957074e8f35ed91c0fbc3ba056e811ba4cfd3b'
RECENT = 'phase4_station_packet_v1'
LATEST = 'c1bf70b009a233e21b841063e613255377a97af73dfa3efaaf2e571fbd6fe3e2'
GROUPS = (*PREVIOUS,RECENT)
ORIGINAL = trial.sensor.ADAPTER.run.__globals__['channel']
OPTICS = prior.optics


def registration():
    previous = prior.registration()
    archive = read(BASE/'summary.json')
    check(read(BASE/'start.json')==previous and sha(BASE/'summary.json')==PIN
          and sha(BASE/'scores.json')==archive['scores'] and sha(BASE/'lock.json')==archive['lock']
          ==sha(prior.OUT/'lock.json') and read(BASE/'lock.json')==
          dict(start=sha(BASE/'start.json'),predictions=sha(prior.OUT/'predictions.json')),
          'range study changed')
    recent = HOME/RECENT
    report = read(recent/'audit/summary.json')
    check(sha(recent/'audit/summary.json')==LATEST and report['pipeline']['matched']==8
          and sha(recent/'audit/scores.json')==report['scores'] and sha(recent/'lock.json')==
          sha(trial.DATA/RECENT/'lock.json')==report['physical']
          and sha(recent/'registration.json')==read(recent/'lock.json')['registration.json'],
          'different latest visits')
    window.verify_camera(*window.VIEW)
    check(window.FOCAL==host.K[2] and host.K[:2]==window.FULL[::-1],'wrong projection')
    sources = previous['sources'].copy()
    files = [Path(__file__),Path(prior.__file__),Path(window.__file__),window.WORKER,
             *(BASE/(n+'.json') for n in ('start','lock','scores','summary')),
             *(recent/(n+'.json') for n in ('registration','lock','audit/scores','audit/summary')),
             *(window.WORKER.with_name(n+'.py') for n in ('s2c_online_perception_v1',
               's2c_online_perception_v3_6','s2q3_read_adapter_v1','s2q3_read_adapter_v1_1',
               's2q3_read_preflight_v1','s2q3_read_preflight_v1_1'))]
    sources.update({f.relative_to(ROOT).as_posix():sha(f) for f in files})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'unbound source')
    return dict(id=ID,sources=sources,study=PIN,recent=LATEST,groups=list(GROUPS),
                view=list(window.VIEW),origin=list(window.ORIGIN),full=list(window.FULL),
                focal=window.FOCAL,settings=previous['settings'],slots=SLOTS,
                design='Replay all 370 full-plane range-study requests, including refusals and the '
                       'single interrupted sequence. Also replay all 8 original nominal requests from '
                       'the newest 4 visits. Original unmodified frozen READ, Q2 features and optical '
                       'veto with real commit, current narrow and WORK history. The 512-square shared '
                       'page contains only measured RGB and noisy Z at original pitch. Calibrated '
                       'plane addressing permits exactly one central region, never pad or interpolate. '
                       'Check the full and compact bytes independently. Use the original packet conversion '
                       'charge and narrow times. Stop the sequence on any refusal, retain all results. '
                       'Lock the new predictions before comparison with historical readings.',
                gates='Exact simulation comparison on all 378 calls. Require identical '
                      'input rays, every non-clock output and joint decision, full reference history, '
                      'and 19 preserved numeric approvals including the known inaccurate intervals. '
                      'All calls and combined processing <=200 ms. No camera timing, qualification, '
                      'new families, changes to the frozen model, or permission for a second closure.',
                qualification=False,authority=False,new_families=0)


def compact(rgb,z,setting):
    check(setting in SETTINGS and rgb.shape==(*window.SHAPE,3) and rgb.dtype==np.uint8
          and z.shape==window.SHAPE and z.dtype==np.float32 and np.isfinite(z).all()
          and z.min()>=0. and z.max()<.30,'invalid native window')
    gain,far = setting
    lut = np.rint(gain*np.arange(256)).astype(np.uint8).tobytes()
    color = np.frombuffer(rgb.tobytes().translate(lut),np.uint8).reshape(rgb.shape)
    depth = z if far==.30 else np.where(z<far,z,np.float32(0.))
    check(depth.max()>0.,'no depth')
    return color,depth


def conditions(key):
    return SETTINGS[:1] if key==RECENT else SETTINGS


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    rows = {}
    with window.channel(ORIGINAL)() as pipe,patch.object(prior,'optics',compact):
        for k in GROUPS:
            station = read(HOME/k/'registration.json')['station']
            group = rows[k] = {}
            for n in SLOTS:
                log,images = prior.history(k,n)
                inputs = log,{r:window.crop(*im) for r,im in images.items()}
                sequence = group[n] = []
                for setting in conditions(k):
                    with patch.object(host,'K',(*host.K[:3],setting[1])):
                        sequence.append(prior.series(pipe,models,selection,inputs,setting,station,(model,limits)))
            print('read',k,flush=True)
    check(plan==registration(),'changed study')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def compare(old,new,images,setting):
    check(list(new) in (['pair'],list(ROLES)) and set(new)<=set(images),'wrong exposure')
    out = {}
    for role,event in new.items():
        full = OPTICS(*images[role],setting)
        clipped = compact(*window.crop(*images[role]),setting)
        before = old.get(role)
        row = event['row']
        digest = host.optics.fingerprint(clipped)
        check(event['digest']==digest and all(np.array_equal(a[window.REGION],b)
              for a,b in zip(full,clipped,strict=True)),'changed optical rays')
        same = (before is not None and before['digest']==host.optics.fingerprint(full)
                and before['digest']!=digest and before['accepted']==event['accepted']
                and prior.detail.core(before['row'])==prior.detail.core(row))
        out[role] = dict(digest=digest,matched=same,accepted=event['accepted'],status=row['raw_action'],
                         reason=row['reason'],ms=event['ms'],combined=event['processing_ms'])
    return out


def summary(records):
    check(list(records)==list(GROUPS) and all(list(g)==SLOTS for g in records.values())
          and all(len(r)==len(conditions(k)) for k,g in records.items() for r in g.values()),
          'different case matrix')
    original = read(BASE/'scores.json')
    calls,after,nominal = [],[],[]
    for k,group in records.items():
        for n,seq in group.items():
            for i,row in enumerate(seq):
                expected = (original[i]['paths'][k+'/'+n] if k!=RECENT else
                            {'pair':dict(accepted=True),'second':dict(accepted=False)})
                check(list(row) in (['pair'],list(ROLES)) and not ('second' in row and
                      (not row['pair']['accepted'] or (k,n)==prior.MISSING)),'invalid continuation')
                for role,event in row.items():
                    check(role in expected and (not event['matched'] or
                          expected[role]['accepted']==event['accepted']),'changed reference ordering')
                    calls.append(event)
                    if i==0:
                        nominal.append(event)
                    if role=='second':
                        after.append(event)
    check(len({e['digest'] for e in nominal})==len(nominal),'repeated nominal crop')
    accepted = sum(e['accepted'] for e in after)
    matched = sum(e['matched'] for e in calls)
    late = sum(not (0.<e['ms']<=200. and 0.<e['combined']<=200.) for e in calls)
    return dict(calls=len(calls),matched=matched,nominal=len(nominal),post=len(after),approved=accepted,
                counts=dict(Counter(e['status'] for e in calls)),late=late,missing=1,
                median_ms=median(e['ms'] for e in calls),max_ms=max(e['ms'] for e in calls),
                max_combined_ms=max(e['combined'] for e in calls),authority=False,qualification=False,
                new_families=0,passed=matched==len(calls)==378 and len(nominal)==31
                and len(after)==86 and accepted==19 and not late)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')}
          and registration()==read(OUT/'start.json'),'unsealed observations')
    rows,old = read(OUT/'predictions.json'),read(prior.OUT/'predictions.json')
    scores = {}
    for k,group in rows.items():
        result = scores[k] = {}
        for n,seq in group.items():
            log,images = prior.history(k,n)
            original = old[k][n] if k!=RECENT else [
                {r:dict(row=log[r]['wide'],accepted=log[r]['accepted'],digest=log[r]['wide_hash']) for r in ROLES}]
            result[n] = [compare(a,b,images,s) for a,b,s in zip(original,seq,conditions(k),strict=True)]
    report = summary(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
