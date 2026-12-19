"""A missing-only corroboration on paired closed-stage and displaced images. No new action."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_complementary_screen as prior
import phase4_surface_witness as witness
import phase4_consensus_challenge as challenge
from phase4_consensus_challenge import (screen,vision,dual,material,sync,sha,read,emit,check,lock,DATA,HOME,
                                        ROOT,NEW,STAGE,NEAR)
from phase4_post_support import run,origin_frames,exp,eye,select,repeat,core,flow

ID = 'phase4_closed_surface_witness_v1'
OUT = DATA/ID
SLOTS = tuple(prior.SLOTS)
PREVIOUS = '4d7e29a36c64103abbd243d3f0cdf550e7f5b69609345a07872d09f3f88eeb10'
PIN = 'c833391f441c2321abfebcd6680d5ca69d75b37937afd49cffca983e874e1876'


def plan():
    for module,digest in ((prior,PREVIOUS),(challenge,PIN)):
        p = module.OUT
        check(sha(p/'summary.json')==digest==sha(HOME/module.ID/'summary.json')
              and read(p/'summary.json')['scores']==sha(p/'scores.json')
              and sha(p/'lock.json')==read(p/'summary.json')['lock'] and read(p/'lock.json')==lock(p)
              and read(p/'start.json')==module.plan(),'different comparison')
    check(read(challenge.OUT/'summary.json')['screen'] and SLOTS==tuple(screen.SLOTS[2:]),'invalid target study')
    paths = [Path(__file__),*(Path(m.__file__) for m in (witness,witness.signed,challenge,prior,vision,
             prior.motion,eye,repeat,witness.paired,eye.review.observer,eye.review.peak))]
    return dict(id=ID,parent=PREVIOUS,challenge=PIN,slots=list(SLOTS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        design='Recheck all 46 closed stage observations from the original comparison and all six '
        'asymmetric stage views. Preserve the original trigger. Test a separate missing-only path: '
        'native two-reference, two-radius agreement, matched tracked rows with pairwise held widths, '
        'same-pose wide veto, independent local and restart checks. For an unresolved parked interval '
        'require signed agreement on current images against the original resolved return and 0.01 mm '
        'agreement to each confirmed stationary view on all channels. No actual movement from an '
        'unverified optical result. Require both primary targets, at least one corroborated repeat '
        'per target, zero joint indications on any abnormal or moved record. Report every refusal, '
        'negative and duplicate. No opening, new pull, replacement, deployment or independent trial.',
        authority=False,qualification=False,independent_trials=0)


def schedule():
    groups = read(prior.OUT/'predictions.json')
    return {**{g:{n:prior.motion.base.schedule(g,n) for n in SLOTS} for g in groups},
            NEW:{n:[(STAGE,515),*((sync.names(STAGE,i)[0],515) for i in (0,1))] for n in SLOTS}}


def observe(ask,p,n,seq,cache):
    folder = DATA/p/n
    files = read(folder.parent/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    entry = d['observations']['arrival']
    def frame(k):
        return dual.image(folder,files,k,(entry if k=='arrival' else d[k])['digest'])
    views = {k:frame(k) for k in (*prior.INPUTS,*NEAR)}
    origin,loaded = exp.adjacent.PRIMARY(ask,None,views['arrival'])
    check(loaded['reply']==d['hold']['arrival']['reply'] and entry['digest']==entry['call']['result']['digest']
          and [d[k]['steps'] for k in NEAR]==[499,500],'changed origin')
    axis = entry['call']['result']
    held = d['cycles']['2']['hold']
    anchors = [(views[k],held[k]['reply']['current']) for k in NEAR]
    history = [(d[k]['decision'],d['dual_evidence'][k]['view']) for k in d['recovery']['observed']]
    if p==NEW:
        witness.signed.verified(d)
    else:
        eye.dual.confirmed(d)
    old = read((screen.OUT if p==NEW else prior.study.OUT)/'predictions.json')[p][n]
    results = []
    for i,(tag,tick) in enumerate(seq):
        if p==NEW:
            wide = 'dual_'+STAGE if i==0 else sync.validate(d,STAGE,i-1)[1]
        else:
            wide = prior.motion.wide_tag(p,tag)
        now = frame(tag)
        check(d[tag]['steps']==tick and d[tag]['stamp']==d[wide]['stamp'],'different paired instants')
        ids = [d[tag]['digest'],d[wide]['digest']]
        code = (entry['digest'],*(d[k]['digest'] for k in NEAR),ids[0])
        if code not in cache:
            surface = vision.compare((views['arrival'],loaded['reply']),anchors,now,axis['u'])
            event = repeat.READ(ask,origin,select(views[NEAR[-1]]),now,True)[2]
            cache[code] = surface,event
        surface,event = cache[code]
        check(surface['images']==list(code),'wrong surface inputs')
        possible = witness.missing(event)
        local = witness.corroborate(surface,event,[x[1] for x in anchors])
        if p==NEW:
            check(all(old[STAGE][i][k]==v for k,v in surface.items())
                  and (i!=0 or core(event)==core(held[STAGE])),'different stage analysis')
            _,direct = exp.adjacent.PRIMARY(ask,None,now)
            w = eye.witness(axis,loaded['reply'],views['arrival'],origin_frames(d,views),
                            (now,frame(wide)),direct['reply'],witness.signed.RADII)
            report,movement = w['report'],w['movement']
        else:
            report = prior.witness(p,d,tag)
            movement = old[i]['wide']
            check(old[i]['hd']==ids[0] and old[i]['tag']==tag and prior.study.inspect(event)['evidence']
                  ==old[i]['readings'][NEAR[-1]]['evidence'],'changed HD path')
        check(report['pairs']['park']['images'][-2:]==ids,'changed paired exposure')
        proof = witness.verify_wide(report,movement,history)
        results.append(dict(tag=tag,tick=tick,images=ids,eligible=possible,corroborated=local,
            status=eye.review.original(event),surface=surface['reason'],wide=proof,
            combined=bool(proof['consistent'] and surface['usable']),candidate=bool(local and proof['consistent']),
            detail=dict(report=report,movement=movement) if p==NEW else None))
    print(p,n,len(seq),[(v['surface'],v['eligible'],v['corroborated'],v['wide']['consistent'])
          for v in results] if p==NEW else len(cache),flush=True)
    return results


def predict():
    cfg = plan()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    hd = exp.hd
    cache = {}
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'different optical reader')
        rows = {p:{n:observe(ask,p,n,seq,cache) for n,seq in group.items()} for p,group in schedule().items()}
    check(cfg==plan(),'changed protocol')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(p,n,seq):
    folder = DATA/p/n
    files = read(folder.parent/'lock.json')
    with np.load(dual.evidence(folder,files,'support.npz'),allow_pickle=False) as src:
        nodes,tcp = src['nodes'],src['tcp']
    results = []
    for x in seq:
        j = x['tick']
        drift = float(1000.*np.linalg.norm(tcp[483:j,:,:,3]-tcp[483,:,:,3],axis=2).max())
        actual = material.spans(nodes[143],nodes[j-1])
        geometry = sha256(np.ascontiguousarray(nodes[[143,483,j-1]]).tobytes()).hexdigest()
        results.append(dict({k:v for k,v in x.items() if k!='detail'},actual=actual,drift_mm=drift,
                            geometry=geometry))
    return results


def summarize(rows,sched):
    check(list(rows)==list(sched) and len(rows)==7,'incomplete studies')
    views,seen = [],{}
    primaries = repeats = 0
    for p,group in rows.items():
        check(list(group)==list(SLOTS),'missing slot')
        for n,seq in group.items():
            check([(x['tag'],x['tick']) for x in seq]==sched[p][n],'wrong order')
            if p==NEW:
                primaries += seq[0]['candidate']
                repeats += any(x['candidate'] for x in seq[1:])
            for x in seq:
                w = x['wide']
                check(not w['authority'] and x['combined']==(w['consistent'] and x['surface']=='corroborated')
                      and x['candidate']==(w['consistent'] and x['corroborated'])
                      and (not x['corroborated'] or x['eligible'] and x['surface']=='corroborated')
                      and w['consistent']==(w['original']['local'] and w['original']['restart']
                      and w['stationary'] and w['bracket'] and (w['original']['park'] or w['direction'])),
                      'changed optical decision')
                seen.setdefault(tuple(x['images']),x)
                views.append(x)
    check(len(views)==52,'changed number of views')
    def unsafe(x):
        return x['drift_mm']>.01 or any(a['action']!='in_band' for a in x['actual'].values())
    adverse = [x for x in views if unsafe(x)]
    false = sum(x['candidate'] for x in adverse)
    return dict(images=len(views),pairs=len(seen),geometries=len({v['geometry'] for v in views}),
                adverse=len(adverse),abnormal=sum(any(a['action']!='in_band' for a in x['actual'].values())
                for x in views),moved=sum(x['drift_mm']>.01 for x in views),
                surface_only=sum(x['surface']=='corroborated' for x in adverse),
                wide_only=sum(x['wide']['consistent'] for x in adverse),
                both=sum(x['combined'] for x in adverse),false=false,primary=primaries,with_repeat=repeats,
                new=sum(x['candidate'] for g in rows[NEW].values() for x in g),
                eligible=sum(v['eligible'] for v in views),surface=dict(Counter(v['surface'] for v in views)),
                passed=bool(primaries==repeats==2 and not false and adverse),
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and lock(OUT)==read(OUT/'lock.json')
          and not (OUT/'scores.json').exists() and read(OUT/'start.json')==plan(),'different prediction lock')
    rows = {p:{n:grade(p,n,seq) for n,seq in group.items()} for p,group in read(OUT/'predictions.json').items()}
    report = summarize(rows,schedule())
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(sys.argv[1:2]==['--score'] and len(sys.argv)==3,'expected --score and locked predictions')
        score(sys.argv[2])
