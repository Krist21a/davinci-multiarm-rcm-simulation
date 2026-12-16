"""Offline-only response comparison on four sealed, single-stroke P1 camera pairs."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_primary_witness_replay as prior
from phase4_primary_witness_replay import ROOT,trial,HOME,read,sha,check,emit,SLOTS,ROLES

ID = 'phase4_wide_detail_v1'
OUT = trial.DATA/ID
BASE = HOME/prior.ID
PIN = '31579183bef0353f0b00759bba1559107b4b29274cc33087ec4a710b62f8d259'
SETTINGS = [(g,d) for g in (1.,.75,1.25,1.50) for d in (0,-2,-1,1,2,4)]
bind = trial.bind
host = bind.host


def registration():
    parent = prior.registration()
    control = read(BASE/'summary.json')
    check(parent==read(BASE/'start.json') and sha(BASE/'summary.json')==PIN and control['matched']==8
          and control['scores']==sha(BASE/'scores.json') and control['lock']==sha(BASE/'lock.json')
          and read(BASE/'lock.json')==dict(start=sha(BASE/'start.json'),predictions=sha(BASE/'predictions.json')),
          'changed native witness')
    paths = [Path(__file__),Path(prior.__file__),Path(trial.review.__file__),
             *(BASE/(k+'.json') for k in ('start','lock','predictions','scores','summary')),
             prior.BASE/'scores.json',prior.BASE/'summary.json']
    sources = parent['sources'].copy()
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    check(all(sha(ROOT/k)==v for k,v in sources.items()),'different optical sources')
    return dict(id=ID,sources=sources,slots=SLOTS,control=PIN,raw=prior.RAW,
                settings=[list(s) for s in SETTINGS],roles=list(ROLES),
                design='Four archived P1 first-review v2 pairs only, no new attempts. Same global channel '
                       'curve about level 128 followed by one symmetric binomial smooth or unsharp filter '
                       'over the entire RGB image. Detail strength in half units. Keep every original '
                       'noisy depth including missing values. Same setting on both exposures, every slot. '
                       'Use the frozen first-shot worker and the previously sealed narrow and WORK checks. '
                       'Reset before each independent sequence, commit reference only on acceptance. '
                       'Replay the original advance calculation but never move. No retry or alternate '
                       'reader after any refusal. Lock predictions before structural comparison.',
                gates='Control (1,0) must reproduce all 8 original optical responses and hashes. Per '
                      'setting require 4 initial commitments and 4 accepted BELOW_CERT with exact '
                      'three-row outcomes inside wide intervals, all optical discrepancies <=0.80 mm. '
                      'Apply the original combined processing limits including the recorded narrow '
                      'time and original wide conversion cost. Additionally require <=200 ms from RGB '
                      'mapping through reconciliation and commit. No live camera or motion timing. '
                      'No selecting settings by slot or frame. No endpoint or independence claim.',
                new_families=0,qualification=False,authority=False)


def response(rgb,gamma,detail):
    check((gamma,detail) in SETTINGS and rgb.dtype==np.uint8 and rgb.shape==(960,1280,3),
          'unregistered camera input')
    table = np.rint(.60*128.*(np.arange(256)/128.)**gamma).clip(0,255).astype(np.uint8)
    image = np.frombuffer(rgb.tobytes().translate(table.tobytes()),np.uint8).reshape(rgb.shape)
    if not detail:
        return image
    # B = [1,2,1] x [1,2,1] / 16. Keep products in signed 16-bit throughout.
    p = np.pad(image.astype(np.int16),((1,1),(1,1),(0,0)),mode='edge')
    row = p[:,:-2]+2*p[:,1:-1]+p[:,2:]
    blurred = row[:-2]+2*row[1:-1]+row[2:]
    center = p[1:-1,1:-1]
    x = (32*center+detail*(16*center-blurred)+16)//32
    image = x.clip(0,255).astype(np.uint8)
    image.setflags(write=False)
    return image


def history(name,lock):
    folder,log = prior.log_for(name,lock)
    sensor = trial.sensor
    images = {}
    with patch.object(sensor,'OUT',trial.OUT),patch.dict(sensor.packet.VIEWS,trial.camera.VIEWS):
        for tag,role in zip(prior.pixels.VIEWS,ROLES,strict=True):
            pair = log[role]
            photo = sensor.load(folder,tag,1,'wide',pair['frames'],lock)
            check(pair['pose']==list(bind.fsm.REVIEW) and pair['narrow_hash']==pair['frames']['narrow']['digest']
                  and pair['wide_digest']==host.optics.fingerprint(photo)
                  and pair['narrow']['result']['digest']==pair['narrow_hash'],'unmatched camera history')
            images[role] = photo[:2]
    return log,images


def series(pipe,models,selection,inputs,setting,station,geometry):
    log,images = inputs
    check(pipe.request(dict(reset=True))==dict(reset=True),'dirty optical history')
    veto = host.Veto(models,selection)
    out = {}
    for role in ROLES:
        ref = role=='pair'
        pair = log[role]
        rgb,z = images[role]
        R,t = trial.sensor.validate_camera(pair)
        start = perf_counter_ns()
        raw = response(rgb,*setting),z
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
        if ref:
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
    station = read(trial.OUT/'registration.json')['station']
    models,selection = host.parameters()
    lock = read(trial.OUT/'lock.json')
    rows = {}
    with trial.sensor.ADAPTER.run.__globals__['channel']() as pipe:
        for name in SLOTS:
            data = history(name,lock)
            rows[name] = [series(pipe,models,selection,data,s,station,(model,limits)) for s in SETTINGS]
            print('processed',name,flush=True)
    check(plan==registration(),'optical drift')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',{k:sha(OUT/(k+'.json')) for k in ('start','predictions')})
    print('seal',sha(OUT/'lock.json'),flush=True)


def core(row):
    return {k:v for k,v in row.items() if not k.endswith('_ms')}


def summarize(rows):
    check(len(rows)==len(SETTINGS) and [r['setting'] for r in rows]==[list(s) for s in SETTINGS],
          'changed response grid')
    reasons = Counter()
    for row in rows:
        reasons.update(row['refusals'])
    return dict(settings=len(rows),calls=sum(r['calls'] for r in rows),late=sum(r['late'] for r in rows),
                worst_ms=max(r['worst_ms'] for r in rows),matched=rows[0]['matched'],
                post_attempts=sum(r['calls']-len(SLOTS) for r in rows),
                post_accepted=sum(r['accepted'] for r in rows),post_refusals=dict(reasons),
                most={k:max(r[k] for r in rows) for k in ('refs','accepted','accurate')},
                qualified_settings=[r['setting'] for r in rows if rows[0]['matched']==8 and not r['late']
                                    and r['refs']==r['accepted']==r['accurate']==4],
                qualification=False,authority=False,new_families=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==
          {k:sha(OUT/(k+'.json')) for k in ('start','predictions')} and
          registration()==read(OUT/'start.json'),'wrong seal')
    lock = read(trial.OUT/'lock.json')
    report = read(prior.BASE/'summary.json')
    check(report['physical']==prior.RAW and report['scores']==sha(prior.BASE/'scores.json')
          and report['verified_bites']==report['second_matched']==4,'changed structural scores')
    truth = read(prior.BASE/'scores.json')
    data = read(OUT/'predictions.json')
    check(list(data)==SLOTS and all(len(seq)==len(SETTINGS) for seq in data.values()),'missing slots')
    packets = {n:history(n,lock) for n in SLOTS}
    scores = []
    for i,setting in enumerate(SETTINGS):
        results = {}
        for name in SLOTS:
            log,images = packets[name]
            sequence = data[name][i]
            check(list(sequence) in (['pair'],list(ROLES)),'missing reference')
            before = sequence['pair']
            check(('second' in sequence)==(before['accepted'] and before['ms']<=200.),'resumed or missing frame')
            path = results[name] = {}
            for role,event in sequence.items():
                rgb,z = images[role]
                entry = log[role]
                row = event['row']
                check(event['digest']==host.optics.fingerprint((response(rgb,*setting),z))
                      and [row['epoch'],row['tick']]==entry['token'] and row['R']==entry['cam_R']
                      and row['t']==entry['cam_t'] and row['reference'] is (role=='pair')
                      and row['focal']==host.K[2] and row['attempt_at_pause']==1 and row['retry_cause'] is None
                      and event['processing_ms']==row['ready_to_reply_ms']+entry['narrow']['ready_ms'],
                      'changed observation')
                matched = (event['digest']==entry['wide_hash'] and core(row)==core(entry['wide'])
                           and event['accepted']==entry['accepted'])
                if i==0:
                    check(matched,'changed control')
                late = not (0.<=event['ms']<=200. and 0.<=event['processing_ms']<=200.)
                exact = False
                if role=='second' and event['accepted']:
                    grade = truth[name]
                    lo,hi = row['interval_mm']
                    peers = [grade['second']['narrow_mm'],*(grade['parked'][k]['mm'] for k in ('post','park'))]
                    exact = bool(grade['bite']['passed'] and grade['retraced']==3 and grade['second']['matched']
                                 and grade['second']['prefix']==3 and row['action']=='BELOW_CERT'
                                 and lo<=3.<=hi and all(abs(x-3.)<=.80 for x in [row['s_hat_mm'],*peers])
                                 and all(abs(x-row['s_hat_mm'])<=.80 for x in peers))
                path[role] = dict(matched=matched,accepted=event['accepted'],action=row['action'],late=late,
                                  accurate=exact,ms=event['ms'],processing_ms=event['processing_ms'],
                                  reason=row.get('reason') or event.get('refusal'))
        all_calls = [e for group in results.values() for e in group.values()]
        post = [group['second'] for group in results.values() if 'second' in group]
        scores.append(dict(setting=list(setting),calls=len(all_calls),matched=sum(e['matched'] for e in all_calls),
                           refs=sum(group['pair']['accepted'] for group in results.values()),
                           accepted=sum(e['accepted'] for e in post),accurate=sum(e['accurate'] for e in post),
                           late=sum(e['late'] for e in all_calls),worst_ms=max(e['ms'] for e in all_calls),
                           refusals=dict(Counter(e['reason'] or 'refused' for e in post if not e['accepted'])),
                           slots=results))
    stats = summarize(scores)
    check(stats['matched']==8,'incomplete native control')
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(stats,lock=pin,scores=sha(OUT/'scores.json')))
    print(stats,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score PIN')
        score(sys.argv[2])
