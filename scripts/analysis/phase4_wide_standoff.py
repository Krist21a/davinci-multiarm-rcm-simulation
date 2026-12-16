"""Offline range and gain on the exact parked P1 exposures. No drive or fallback."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_wide_domain as domain
from phase4_wide_domain import ROOT,HOME,read,sha,check,emit,SLOTS,ROLES,trial,PREVIOUS
import phase4_wide_detail as detail
from phase4_wide_detail import bind,host

ID = 'phase4_wide_standoff_v1'
OUT = trial.DATA/ID
BASE = HOME/domain.ID
PIN = 'fdac29c92af453f145e455f132cdda68b021e36c22bae72d2afe82da1c858124'
SETTINGS = [(g,z) for z in (.30,.20,.18,.15) for g in (.60,.43,.50,.70,.80,1.)]
MISSING = ('phase4_review_pipeline_v1','probe_0_0')


def registration():
    parent = domain.registration()
    summary = read(BASE/'summary.json')
    check(sha(BASE/'summary.json')==PIN and parent==read(BASE/'start.json')
          and sha(BASE/'lock.json')==summary['lock']==sha(domain.OUT/'lock.json')
          and sha(BASE/'scores.json')==summary['scores'] and summary['matched']==22
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(domain.OUT/'predictions.json')),
          'unbound domain comparison')
    files = [Path(__file__),Path(detail.__file__),Path(trial.review.__file__),Path(trial.gate.__file__),
             *(BASE/(k+'.json') for k in ('summary','scores','start','lock'))]
    sources = parent['sources'].copy()
    for key in PREVIOUS:
        file = HOME/key/'registration.json'
        check(sha(file)==read(HOME/key/'lock.json')['registration.json'],'unbound station')
        files.append(file)
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,study=PIN,settings=[list(s) for s in SETTINGS],batches=list(PREVIOUS),
                slots=SLOTS,missing=list(MISSING),
                design='Three prior in-position first-stroke series including the slot stopped before '
                       'opening. No new mechanical families, holdouts, qualification or control. Test '
                       'the factory-wide 300 mm range and three global far planes in separate offline '
                       'runs. Each depth strictly below its range is identical. No inferred surfaces, '
                       'no suppression near the aperture, no change of foreground veto. Six global '
                       'gains including 0.43 from the ratio of the median D2 and P1 bank levels. '
                       'Apply each pair of settings to every pixel and time point. Original frozen READ '
                       'process with corresponding intrinsics, authentic reset, conditional reference '
                       'commit, original advance computation and simultaneous narrow and WORK vetoes. '
                       'End at any refusal, missing frame or timeout. Do not mix settings across slots. '
                       'Lock before scoring. Never replace an observed veto with this comparison.',
                gates='Native control must reproduce 23 READ results, including the single interrupted '
                      'reference. For a viable diagnostic require all 12 references, all 11 available '
                      'post-bite reconciliations, measured progress within 0.80 mm of 3 mm, wide interval '
                      'covering 3 mm, no per-request or combined timeout (200 ms). The interrupted slot '
                      'is not a recovery. Count combined processing with conversion and original narrow '
                      'time. Report raw BELOW and joint acceptance separately. No field timing claim.',
                authority=False,qualification=False,new_families=0)


def optics(rgb,z,setting):
    check(setting in SETTINGS and rgb.shape==(960,1280,3) and rgb.dtype==np.uint8
          and z.dtype==np.float32 and z.shape==rgb.shape[:2] and np.isfinite(z).all()
          and z.min()>=0. and z.max()<.30,'invalid sensor packet')
    gain,far = setting
    lut = np.rint(gain*np.arange(256)).astype(np.uint8).tobytes()
    color = np.frombuffer(rgb.tobytes().translate(lut),np.uint8).reshape(rgb.shape)
    depth = z if far==.30 else np.where(z<far,z,np.float32(0.))
    check(np.any(depth>0.),'missing depth')
    return color,depth


def history(key,name):
    root = trial.DATA/key
    sensor = trial.sensor
    lock = read(root/'lock.json')
    folder = root/name
    check(sha(folder/'run.json')==lock[name+'/run.json'],'different history')
    log = read(folder/'run.json')
    images = {}
    with patch.object(sensor,'OUT',root),patch.dict(sensor.packet.VIEWS,trial.camera.VIEWS):
        for tag,role in zip(('arrival','park'),ROLES,strict=True):
            if role not in log:
                check(role=='second' and (key,name)==MISSING,'lost exposure')
                break
            event = log[role]
            photo = sensor.load(folder,tag,1,'wide',event['frames'],lock)
            check(event['narrow_hash']==event['narrow']['result']['digest']==event['frames']['narrow']['digest']
                  and event['wide_digest']==host.optics.fingerprint(photo)
                  and event['pose']==list(bind.fsm.REVIEW),'unverified camera')
            images[role] = photo[:2]
    return log,images


def series(pipe,models,selection,inputs,setting,station,geometry):
    log,images = inputs
    check(pipe.request(dict(reset=True))==dict(reset=True),'dirty optical history')
    veto = host.Veto(models,selection)
    out = {}
    check(host.K==(1280,960,domain.F,setting[1]),'wrong range')
    for role in images:
        ref = role=='pair'
        pair = log[role]
        rgb,z = images[role]
        R,t = trial.sensor.validate_camera(pair)
        start = perf_counter_ns()
        raw = optics(rgb,z,setting)
        digest = host.optics.fingerprint(raw)
        row = host.wide_read(pipe,raw,tuple(pair['token']),ref,dict(R=R,t=t))
        charge = (perf_counter_ns()-start+sum(pair['frames']['wide']['parts_ns'][2:]))*1.e-6
        row.update(ready_to_reply_ms=charge,post_bite_mm=None if ref else pair['work']['post_mm'])
        entry = dict(pair,wide=row,wide_hash=digest,processing_ms=charge+pair['narrow']['ready_ms'],
                     accepted=False,committed=False)
        event = out[role] = dict(row=row,digest=digest,accepted=False,processing_ms=entry['processing_ms'])
        try:
            if ref:
                result = bind.checked(veto,entry)
                check(result.status=='UNCUT' and veto.phase=='advance','reference refused')
            else:
                result = trial.review.reconcile(veto,entry,trial.review.witness(log))
            event['accepted'] = True
        except bind.fsm.Stop as exc:
            event['refusal'] = str(exc)
        if ref:
            commit = event['accepted']
            check(pipe.request(dict(commit=commit,tick=4,state='READ'))==dict(committed=commit),'commit mismatch')
        event['ms'] = (perf_counter_ns()-start)*1.e-6
        if not event['accepted'] or event['ms']>200.:
            break
        if ref and 'second' in images:
            model,limits = geometry
            held = log['observations']['settled']
            # The old receipt is bound to the original RGB. Recompute the optical
            # proposal locally with this response's own accepted pair, never edit a receipt.
            entry.update(accepted=True,committed=True)
            ticket = trial.gate.proposal(entry,log['observations'],held['stamp'],held['q'])
            check(ticket==dict(log['opening']['ticket'],review=[digest,pair['narrow_hash']]),
                  'changed reference association')
            decision = trial.inspect(log['open'],held,ticket,station,model,limits,veto)
            check(decision==log['open']['decision'] and veto.phase=='review','changed advance geometry')
    return out


def predict():
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    model,limits,_ = trial.grade.audit.reach.constants()
    models,selection = host.parameters()
    result = {}
    with trial.sensor.ADAPTER.run.__globals__['channel']() as pipe:
        for key in PREVIOUS:
            station = read(HOME/key/'registration.json')['station']
            group = result[key] = {}
            for name in SLOTS:
                inputs = history(key,name)
                rows = group[name] = []
                for setting in SETTINGS:
                    with patch.object(host,'K',(*host.K[:3],setting[1])):
                        rows.append(series(pipe,models,selection,inputs,setting,station,(model,limits)))
            print('paired',key,flush=True)
    check(plan==registration(),'changed registration')
    emit(OUT/'predictions.json',result)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(group,inputs,physical,setting):
    paths = {}
    for key in PREVIOUS:
        for name in SLOTS:
            log,images = inputs[key,name]
            sequence = group[key,name]
            check(list(sequence)==['pair'] or list(sequence)==list(ROLES),'missing reference')
            first = sequence['pair']
            check(('second' in sequence)==('second' in images and first['accepted'] and first['ms']<=200.),
                  'invalid paired sequence')
            path = paths[key+'/'+name] = {}
            for role,event in sequence.items():
                pair = log[role]
                row = event['row']
                rgb,depth = optics(*images[role],setting)
                z = images[role][1]
                keep = z<setting[1]
                check(np.array_equal(z[keep],depth[keep]) and not np.any(depth[~keep])
                      and host.optics.fingerprint((rgb,depth))==event['digest']
                      and event['processing_ms']==row['ready_to_reply_ms']+pair['narrow']['ready_ms']
                      and [row['epoch'],row['tick']]==pair['token'] and row['reference'] is (role=='pair')
                      and row['R']==pair['cam_R'] and row['t']==pair['cam_t'] and row['focal']==host.K[2]
                      and row['attempt_at_pause']==1 and row['retry_cause'] is None,'different response')
                match = (pair['wide_hash']==event['digest'] and detail.core(pair['wide'])==detail.core(row)
                         and pair['accepted']==event['accepted'])
                if setting==SETTINGS[0]:
                    check(match,'changed native results')
                late = not (0.<event['ms']<=200. and 0.<event['processing_ms']<=200.)
                mm,interval = row['s_hat_mm'],row['interval_mm']
                below = row['raw_action']=='BELOW_CERT'
                exact = False
                if role=='second':
                    scored = physical[key][name]
                    check(scored['bite']['passed'] and scored['bite']['exact_three']
                          and scored['second']['matched'] and scored['second']['prefix']==3,'wrong first cut')
                    if below:
                        exact = bool(interval[0]<=3.<=interval[1] and abs(mm-3.)<=.80)
                path[role] = dict(accepted=event['accepted'],matched=match,accurate=exact,late=late,
                                  below=below,mm=mm,interval=interval,ms=event['ms'],
                                  combined_ms=event['processing_ms'],reason=row['reason'] or event.get('refusal'))
    return dict(setting=list(setting),paths=paths)


def summary(rows):
    check([r['setting'] for r in rows]==[list(s) for s in SETTINGS],'incomplete grid')
    metrics = []
    for r in rows:
        paths = r['paths']
        check(list(paths)==[k+'/'+n for k in PREVIOUS for n in SLOTS] and
              all(list(x) in (['pair'],list(ROLES)) for x in paths.values())
              and 'second' not in paths['/'.join(MISSING)],'lost or invented sequence')
        shots = [e for x in paths.values() for e in x.values()]
        refs = [x['pair'] for x in paths.values()]
        post = [x['second'] for x in paths.values() if 'second' in x]
        check(all(('second' in x)==(x['pair']['accepted'] and x['pair']['ms']<=200. and
                  n!='/'.join(MISSING)) for n,x in paths.items()),'invalid continuation')
        metrics.append(dict(setting=r['setting'],calls=len(shots),matched=sum(e['matched'] for e in shots),
                            late=sum(e['late'] for e in shots),max_ms=max(e['ms'] for e in shots),
                            max_combined_ms=max(e['combined_ms'] for e in shots),post=len(post),
                            refs=sum(e['accepted'] for e in refs),below=sum(e['below'] for e in post),
                            accepted=sum(e['accepted'] for e in post),accurate=sum(e['accurate'] for e in post),
                            failures=dict(Counter(e['reason'] or 'refusal' for e in post if not e['accepted']))))
    check(metrics[0]['matched']==23,'incomplete control')
    result = dict(calls=sum(x['calls'] for x in metrics),post=sum(x['post'] for x in metrics),
                  late=sum(x['late'] for x in metrics),
                  best={k:max(x[k] for x in metrics) for k in ('refs','below','accepted','accurate')},
                  eligible=[x['setting'] for x in metrics if x['refs']==12 and not x['late']
                            and x['accurate']==x['accepted']==x['below']==11],
                  slots=12,missing=1,new_families=0,authority=False,qualification=False)
    return dict(result,metrics=metrics)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')} and
          registration()==read(OUT/'start.json'),'invalid predictions')
    data = read(OUT/'predictions.json')
    check(list(data)==list(PREVIOUS) and all(list(g)==SLOTS for g in data.values())
          and all(len(s)==len(SETTINGS) for g in data.values() for s in g.values()),'lost data')
    actual = {k:read(HOME/k/'audit/scores.json') for k in PREVIOUS}
    inputs = {(k,n):history(k,n) for k in PREVIOUS for n in SLOTS}
    rows = [grade({(k,n):data[k][n][i] for k,n in inputs},inputs,actual,s) for i,s in enumerate(SETTINGS)]
    report = summary(rows)
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print({k:v for k,v in report.items() if k!='metrics'},flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
