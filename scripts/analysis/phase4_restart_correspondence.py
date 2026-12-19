"""Fixed sources for HD correspondence at closed placement, without resetting loaded width."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','tests','vision','learn','build')]
import phase4_outer_identity as parent
from phase4_outer_identity import (DATA,HOME,ROOT,still,read,emit,sha,lock,check,SLOTS,exp,dual,detector,flow)
import phase4_parked_motion as motion
import phase4_pull_cadence as material

ID = 'phase4_restart_correspondence_v1'
OUT = DATA/ID
PIN = '2a923119314007d5c892976b6cd04ab0cc3dafb3469d0960aa7826db36071f60'
KEYS = ('second_park','recovery_3','recovery_4','third_near','third_confirm')
TICKS = (353,483,484,499,500)
BRANCHES = ('adjacent',*KEYS)


def plan():
    cfg = parent.plan()
    p = parent.OUT
    check(sha(HOME/parent.ID/'summary.json')==sha(p/'summary.json')==PIN
          and read(p/'start.json')==cfg and lock(p)==read(p/'lock.json')
          and sha(p/'scores.json')==read(p/'summary.json')['scores'],'different source corpus')
    paths = (Path(__file__),*(Path(x.__file__) for x in (motion,motion.base,material,still.eye)))
    return dict(id=ID,previous=PIN,physical=cfg['physical'],slots=list(SLOTS),methods=list(BRANCHES),
        inputs={**cfg['inputs'],**{x.relative_to(ROOT).as_posix():sha(x) for x in paths}},
        authority=False,qualification=False,independent_trials=0,
        design='Repeat the original HD guard on all 46 archived recovery-stage views. Keep the '
        'original loaded image. For missing primary measurements only, compare the original adjacent '
        'correspondence with fixed park, two approved restart and two approved approach sources. '
        'No best-source selection per exposure. Require both exposures in each matched consecutive '
        'pair. Separately report the wide veto vs the confirmed restart on every exposure. Never '
        'alter a motion, dispersion or overstretch threshold. Do not override the original refusal. '
        'Test all displaced shutters and count both material and motion exceptions after optical seal. '
        'The original adjacent source for the stationary second frame is the first stage image; '
        'for the passive displacement challenges use the archived third-confirm origin throughout.')


def select(image):
    return detector.source.select(image[:2],detector.source.axes(detector.CHOICE))


def inspect(event):
    v = still.eye.original(event)
    m = event['reply']['current']['measurement']
    if 'adjacent' in event:
        v['relative'] = event['adjacent']['reply']['current']['measurement']['action']
    safe = all(x['action'] in ('missing','in_band') for x in v['branches'].values())
    quiet = v.get('relative','missing') in ('missing','in_band') and v.get('previous',{}).get(
        'action','missing') in ('missing','in_band')
    return dict(evidence=v,rows=m['rows'],accepted=bool(v['accepted'] and safe and quiet
                and m['action']=='in_band'),ms=event['timing']['ms'])


def observe(ask,g,n,expected,cache):
    folder = DATA/g/n
    files = read(folder.parent/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    def frame(k):
        source = d['observations'][k] if k=='arrival' else d[k]
        return dual.image(folder,files,k,source['digest'])
    origin,loaded = exp.adjacent.PRIMARY(ask,None,frame('arrival'))
    check(d['observations']['arrival']['steps']==144 and loaded['reply']==d['hold']['arrival']['reply']
          and [d[k]['steps'] for k in KEYS]==list(TICKS) and d['recovery']['complete']
          and d['recovery']['observed'][-2:]==list(KEYS[1:3]),'unverified reference')
    origins = {k:select(frame(k)) for k in KEYS}
    latest = d['dual_evidence']['recovery_4']['wide']
    wide0 = frame(latest)
    axis = np.asarray(d['observations']['arrival']['call']['result']['u'],float)
    result = []
    for (tag,tick),old in zip(motion.base.schedule(g,n),expected,strict=True):
        current = frame(tag)
        wide = motion.wide_tag(g,tag)
        check(tick==d[tag]['steps']==old['tick'] and tick>500 and
              d[wide]['stamp']==d[tag]['stamp'] and d[latest]['stamp']==d['recovery_4']['stamp'],
              'mistimed view')
        x = motion.evidence(wide0,frame(wide),axis)
        check(x['images']==[d[latest]['digest'],d[wide]['digest']],'wrong reference')
        adj = 'third_stage' if tag=='third_settled' else 'third_confirm'
        if adj not in origins:
            origins[adj] = select(frame(adj))
        row = {}
        for mode in BRANCHES:
            key = adj if mode=='adjacent' else mode
            code = (loaded['ids'][0],d[key]['digest'],d[tag]['digest'])
            if code not in cache:
                _,_,event = detector.read(ask,origin,origins[key],current,True)
                check(event['ids']==[old['source'],old['image']] and
                      event['reply']['facts']==loaded['reply']['facts'],'changed loaded width')
                cache[code] = inspect(event)
            row[mode] = cache[code]
        baseline = row['third_confirm']['evidence']
        check(all(baseline[k]==v for k,v in old['original'].items()),'did not reproduce prior reader')
        if g==still.ID:
            original = d['cycles']['2']['hold'][tag]
            check(row['adjacent']['evidence']==inspect(original)['evidence'],'changed deployed decision')
        result.append(dict(tick=tick,tag=tag,hd=d[tag]['digest'],wide=x,readings=row))
    return result


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows,cache = {},{}
    original = read(parent.OUT/'predictions.json')
    hd = exp.hd
    with (exp.wall.development(),patch.object(hd.hold,'WORKER',flow.CALIBRATED),flow.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        for g in [still.ID,*(g for g in cfg['physical'] if g!=still.ID)]:
            rows[g] = {n:observe(ask,g,n,original[g][n],cache) for n in SLOTS}
            print('reproduced',g,len(cache),flush=True)
    check(cfg==plan() and sum(len(t) for b in rows.values() for t in b.values())==46,'different corpus')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    root = DATA/g
    files = read(root/'lock.json')
    with np.load(dual.evidence(root/n,files,'support.npz'),allow_pickle=False) as raw:
        tcp,nodes = raw['tcp'],raw['nodes']
    results = []
    for item in seq:
        w = item['wide']
        check(motion.peak.screen(w['pairs'],np.array(w['axis']))['bracket']==w['bracket'] and
              not w['authority'] and w['negative_controls']==4,'altered veto')
        j = item['tick']
        drift = np.linalg.norm(tcp[483:j,:,:,3]-tcp[483,:,:,3],axis=2)*1000.
        spans = material.spans(nodes[143],nodes[j-1])
        normal = all(x['action']=='in_band' for x in spans.values())
        readings = {}
        for k,v in item['readings'].items():
            info = v['evidence']
            b = info['branches']['selected']
            check(v['ms']>0. and not info['authority'] and
                  (not v['accepted'] or (info['accepted'] and b['action']=='in_band'
                  and len(v['rows'])>=3 and abs(b['mm'])<=.12)),'invalid acceptance')
            readings[k] = dict(accepted=v['accepted'],action=b['action'],mm=b['mm'],
                cause=info['cause'],rows=v['rows'],ms=v['ms'])
        results.append(dict(tag=item['tag'],tick=j,hd=item['hd'],wide=w['images'],
            bracket=w['bracket'],max_mm=float(drift.max()),normal=normal,
            stationary=bool(drift.max()<=.01),width=spans,readings=readings))
    return results


def summarize(rows):
    unique = {}
    for g,group in rows.items():
        check(list(group)==list(SLOTS),'incomplete pair')
        for n,seq in group.items():
            check([(v['tag'],v['tick']) for v in seq]==motion.base.schedule(g,n),'changed chronology')
            for v in seq:
                check(list(v['readings'])==list(BRANCHES) and v['stationary']==(v['max_mm']<=.01)
                      and v['normal']==all(x['action']=='in_band' for x in v['width'].values()),
                      'changed labels')
                unique.setdefault((v['hd'],*v['wide']),v)
    def metrics(samples):
        return dict(n=len(samples),normal=sum(x['normal'] for x in samples),
            abnormal=sum(not x['normal'] for x in samples),moving=sum(not x['stationary'] for x in samples),
            stable=sum(x['normal'] and x['stationary'] for x in samples))
    result = {}
    for k in BRANCHES:
        def quiet(x):
            return x['readings'][k]['accepted']
        a = [x for x in unique.values() if quiet(x)]
        pairs = [all(quiet(x) and x['bracket'] for x in v) for v in rows[still.ID].values()]
        result[k] = dict(raw=metrics(a),guarded=metrics([x for x in a if x['bracket']]),pairs=sum(pairs))
    return dict(total=sum(len(v) for b in rows.values() for v in b.values()),unique=metrics(list(unique.values())),
        methods=result,authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan()
    check(cfg==read(OUT/'start.json') and sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists(),'unverified optical seal')
    pred = read(OUT/'predictions.json')
    check(set(pred)==set(cfg['physical']),'different groups')
    rows = {g:{n:grade(g,n,v) for n,v in b.items()} for g,b in pred.items()}
    result = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed scores')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = p.parse_args()
    predict() if args.predict else score(args.score)
