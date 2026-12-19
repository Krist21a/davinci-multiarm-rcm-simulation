"""Same-frame HD composition on archived recovery endpoints. Score only after optical lock."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_restart_correspondence as study
from phase4_restart_correspondence import (parent,DATA,HOME,ROOT,still,read,emit,sha,lock,check,SLOTS,
                                            exp,dual,detector,flow,motion,material)
import phase4_complementary_hold as optical

ID = 'phase4_complementary_screen_v1'
OUT = DATA/ID
PIN = '0483156b6706d2d1fa9025c90b104aea7e7cf16864d0e435bf83e68556562b3e'
INPUTS = ('arrival','second_park','split_wide_0','recovery_4','split_wide_5')
TESTS = ('complete','local','both','stationary','consistent')


def plan():
    cfg = study.plan()
    p = study.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/study.ID/'summary.json') and read(p/'start.json')==cfg
          and sha(p/'scores.json')==read(p/'summary.json')['scores'] and read(p/'lock.json')==lock(p)
          and read(p/'summary.json')['lock']==sha(p/'lock.json'),'changed previous result')
    paths = [Path(__file__),*(Path(x.__file__) for x in (optical,optical.review,optical.review.observer,
             optical.review.peak,still.previous,still.trial.repeat))]
    return dict(id=ID,previous=PIN,physical=cfg['physical'],slots=list(SLOTS),methods=list(TESTS),
        inputs={**cfg['inputs'],**{f.relative_to(ROOT).as_posix():sha(f) for f in paths}},
        authority=False,qualification=False,independent_trials=0,
        design='All previously seen 46 closed-stage views. Test two flow-validated columns in '
        'the same current exposure before consulting the untracked single-frame supplement. '
        'Require identical current inner points from both certified approach images, loaded outer '
        'flow, at least three identical rows, original width and dispersion rules against loading '
        'and both references, pairwise one-pixel consistency, and a common direct outer landmark '
        'incompatible by more than one pixel with all three tracked positions. Any stretch veto, '
        'dispersion, missing corroboration, real movement or unresolved origin prevents a proposal. '
        'Require both independent local estimates, both global checks and the wide subpixel veto. '
        'No first-stage motion until two consecutive native pairs agree. Require both archived '
        'consecutive pairs and no guarded indication at any moving or abnormal sample, retain '
        'all failed approaches. No use of geometry for prediction, no motion or qualification.')


def witness(g,d,k):
    if g==still.ID:
        return d['still']['views'][k]['report']
    if g==parent.retry.ID:
        if k.startswith('retry_'):
            i,j = map(int,k.split('_')[1:])
            return d['static_retry'][parent.HD[i]]['fresh'][j]['optical']
        return d['static_retry'][k]['initial']['optical']
    return d['stationary'][k]


def observe(ask,g,n,prior):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    a = d['observations']['arrival']
    radii = read(p/'registration.json')['binding']['dual_confirmation']['radii']
    def frame(k):
        return dual.image(p/n,files,k,(a if k=='arrival' else d[k])['digest'])
    origin,loaded = exp.adjacent.PRIMARY(ask,None,frame('arrival'))
    check(d['hold']['arrival']['reply']==loaded['reply'],'different loading')
    near = {k:d['cycles']['2']['hold'][k] for k in optical.ANCHORS}
    refs = {k:study.select(frame(k)) for k in near}
    check([d[k]['steps'] for k in near]==[499,500] and
          all(v['ids'][1]==detector.source.sensor.optics.fingerprint(refs[k]) for k,v in near.items()),
          'unbound approach')
    source = [a['digest'],*(d[k]['digest'] for k in INPUTS[1:])]
    result = []
    for old,(tag,t) in zip(prior,motion.base.schedule(g,n),strict=True):
        view = frame(tag)
        key = motion.wide_tag(g,tag)
        ids = [*source,d[tag]['digest'],d[key]['digest']]
        check(old['hd']==ids[5] and old['tick']==t==d[tag]['steps'] and d[tag]['stamp']==d[key]['stamp']
              and old['tag']==tag,'wrong image')
        events = {}
        for k,prev in refs.items():
            event = detector.read(ask,origin,prev,view,True)[2]
            check(study.inspect(event)['evidence']==old['readings'][k]['evidence'],'changed original HD')
            events[k] = event
        tracked = optical.track(events,near)
        report = witness(g,d,tag)
        assessed = optical.assess(tracked,report,old['wide'],radii,ids)
        result.append(dict(tick=t,tag=tag,tracked=tracked,assessment=assessed))
    return result


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    prior = read(study.OUT/'predictions.json')
    rows = {}
    hd = exp.hd
    with (exp.wall.development(),patch.object(hd.hold,'WORKER',flow.CALIBRATED),flow.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        for g,b in prior.items():
            rows[g] = {n:observe(ask,g,n,v) for n,v in b.items()}
            print('replayed',g,flush=True)
    check(cfg==plan() and set(rows)==set(cfg['physical']),'different sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq,prior):
    root = DATA/g
    files = read(root/'lock.json')
    with np.load(dual.evidence(root/n,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    rows = []
    for q,x in zip(seq,prior,strict=True):
        j = x['tick']
        current = q['tracked']
        assessment = q['assessment']
        spans = material.spans(nodes[143],nodes[j-1])
        actual = None
        if 'current' in current:
            actual = still.material.grade(current['current']['measurement'],nodes[143],nodes[j-1])
        stationary = bool(np.max(np.linalg.norm(tcp[483:j,:,:,3]-tcp[483,:,:,3],axis=2))<=.00001)
        check(j==q['tick'] and q['tag']==x['tag'] and x['hd']==assessment['images'][5]
              and x['wide']==[assessment['images'][i] for i in (4,6)] and x['width']==spans
              and x['stationary']==stationary and x['bracket']==assessment['stationary'],'unpaired assessment')
        rows.append(dict(q,normal=x['normal'],actual=actual,still=stationary))
    return rows


def summarize(rows):
    unique = {}
    for g,b in rows.items():
        check(list(b)==list(SLOTS),'changed slots')
        for n,seq in b.items():
            check([(x['tag'],x['tick']) for x in seq]==motion.base.schedule(g,n),'missing view')
            for v in seq:
                x,c = v['assessment'],v['tracked']
                check(x['local']==c['usable'] and not (c['authority'] or x['authority'])
                      and x['consistent']==(x['local'] and x['both'] and x['stationary'])
                      and (not c['usable'] or c['complete'] and c['incompatible']
                           and c['current']['measurement']['action']=='in_band'),'unjustified result')
                unique.setdefault(tuple(x['images']),v)
    result = {}
    for kind in TESTS:
        seq = [q for q in unique.values() if (q['tracked'] if kind=='complete' else q['assessment'])[kind]]
        result[kind] = dict(n=len(seq),moving=sum(not v['still'] for v in seq),
            abnormal=sum(not v['normal'] for v in seq),stable=sum(v['normal'] and v['still'] for v in seq),
            wrong_row_width=sum(not v['actual'] or not v['actual']['agrees'] for v in seq))
    pairs = {n:optical.consecutive(*seq) for n,seq in rows[still.ID].items()}
    x = result['consistent']
    size = sum(len(t) for b in rows.values() for t in b.values())
    passed = size==46 and len(unique)==34 and all(pairs.values()) and not (
        x['moving'] or x['abnormal'] or x['wrong_row_width'])
    return dict(total=size,unique=len(unique),methods=result,pairs=pairs,screen=passed,
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and read(OUT/'lock.json')==lock(OUT) and sha(OUT/'lock.json')==pin
          and not (OUT/'scores.json').exists(),'unverified lock')
    pred,prior = read(OUT/'predictions.json'),read(study.OUT/'scores.json')
    check(set(pred)==set(prior)==set(cfg['physical']),'incomplete samples')
    rows = {g:{n:grade(g,n,v,prior[g][n]) for n,v in b.items()} for g,b in pred.items()}
    report = summarize(rows)
    check(cfg==plan() and read(OUT/'lock.json')==lock(OUT),'changed input')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = p.parse_args()
    predict() if args.predict else score(args.score)
