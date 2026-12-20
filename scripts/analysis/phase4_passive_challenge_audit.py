"""Cross-stage stress only. No calibration, decision rights, actuator labels or material in vision."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_passive_rays_audit as parent
from phase4_passive_rays_audit import (ROOT,HOME,DATA,read,sha,emit,check,dual,material,lock,exp,flow,run,
                                        eye,trial,control)

ID = 'phase4_passive_challenge_v1'
OUT = DATA/ID
PIN = 'ff2fd1bb7a5d0e8678e0833f8f20e7fdf4623c491939084dd1d98bf0e6f1f3fa'
EPISODES = tuple(control.earlier.stress.PINS)
KEYS = ('second_post','second_park')


def plan():
    p = parent.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
          and read(p/'start.json')==parent.plan(),'different terminal study')
    old = read(HOME/control.ID/'start.json')['slots']
    slots = {g:old[g] for g in EPISODES}
    # A fifth local shutter without a paired wide exposure is still a valid local stress case.
    for g,b in slots.items():
        for seq in b.values():
            if len(seq)==4:
                seq['recovery_4'] = 383
    root = HOME/trial.ID
    check(sha(root/'dual/summary.json')=='9be0368b6693c7a14a133bb76083896b272879cd1835974d89baac8cf6787967' and
          read(root/'dual/summary.json')['scores']==sha(root/'dual/scores.json'),'changed schedule')
    slots[trial.ID] = {n:{r['tag']:r['tick'] for r in section['rows'] if r['tag'].startswith('recovery_')}
                      for n,section in read(root/'dual/scores.json').items()}
    pins = {}
    for g,b in slots.items():
        pins[g] = sha(DATA/g/'lock.json')
        check(pins[g]==sha(HOME/g/'lock.json') and list(b)==list(control.SLOTS),'changed source')
        for n,tags in b.items():
            check(set(tags)=={Path(k).stem for k in read(HOME/g/'lock.json') if k.startswith(n+'/recovery_')
                  and k.endswith('.npz') and Path(k).stem[9:].isdigit()},'missing observations')
    files = dict(read(p/'start.json')['inputs'])
    files[Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    return dict(id=ID,parent=PIN,pins=pins,slots=slots,inputs=files,authority=False,qualification=False,
                independent_trials=0,design='Apply the locked five passive limits to two fresh second-return '
                'anchors and every recorded stress or active observation. Group by true need to pull, '
                'overstretch and dispersion after locking vision. No claim for the fourth stroke.')


def observe(g,n,tags,ask):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    def image(k):
        return dual.image(p/n,files,k,d[k]['digest'])
    anchors = [(image(j),d['hold'][j]['reply']['current']) for j in KEYS]
    loaded = d['hold']['arrival']['reply']
    check([d[j]['steps'] for j in KEYS]==[352,353] and d['observations']['arrival']['steps']==144,
          'different references')
    values = {}
    for k,t in tags.items():
        now = image(k)
        _,single = exp.adjacent.PRIMARY(ask,None,now)
        direct = single['reply']
        vote = eye.observe(loaded,anchors,now,direct)
        check(d[k]['steps']==t>353 and vote['images']==[d[j]['digest'] for j in (*KEYS,k)],'wrong exposure')
        blank = (now[0],np.zeros_like(now[1]),np.zeros_like(now[2]))
        empty = eye.observe(loaded,anchors,blank,direct)
        check(not empty['available'] and not empty['passive'],'depth-free evidence')
        values[k] = dict(vote,tick=t,base=352,blank=empty['images'][-1])
    return values


def predict(cfg):
    hd = exp.hd
    rows = {}
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'changed worker')
        for g,group in cfg['slots'].items():
            rows[g] = {n:observe(g,n,tags,ask) for n,tags in group.items()}
            print('measured',g,sum(map(len,rows[g].values())),flush=True)
    check(plan()==cfg,'changed sources')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,observed):
    p = DATA/g
    files = read(p/'lock.json')
    with np.load(dual.evidence(p/n,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    for v in observed.values():
        j = v['tick']-1
        loaded = material.spans(nodes[143],nodes[j])
        change = material.spans(nodes[352],nodes[j])
        v.update(loaded=loaded,change=change,stationary=bool(np.all(tcp[352:j+1]==tcp[352])),
                 state=sha256(nodes[[143,352,j]].tobytes()).hexdigest())
    return observed


def summarize(rows,slots):
    check(list(rows)==list(slots),'missing cohort')
    groups = {k:[] for k in ('pull','dispersion','overstretch','in_band')}
    for g,b in rows.items():
        check(list(b)==list(slots[g]),'missing trajectory')
        for n,h in b.items():
            check({k:v['tick'] for k,v in h.items()}==slots[g][n],'changed schedule')
            for v in h.values():
                check(not v['authority'] and v['blank'] not in v['images'] and len(set(v['images']))==3
                      and v['base']==352 and v['tick']>353,'stale observation')
                if v['available']:
                    limits = v['bounds']['limits']
                    check(tuple(limits)==eye.CHANNELS and len(v['counts'])==len(v['rows']) and
                          v['bounds']['combinations']==int(np.prod(v['counts'])) and min(v['counts'])>0 and
                          all(x['low']<=x['high'] and x['max_mad']>=0. and
                          x['passive']==(x['high']<=.12 and x['max_mad']<=.15) for x in limits.values())
                          and v['passive']==(v['distinct'] and v['contours'] and
                          all(x['passive'] for x in limits.values()))
                          and v['disjoint_passive']==(not v['shared'] and v['passive']),'changed optical test')
                else:
                    check(not v['passive'],'approved missing observation')
                acts = {x['action'] for ref in ('loaded','change') for x in v[ref].values()}
                label = ('pull' if 'would_pull' in acts else 'dispersion' if 'dispersion' in acts
                         else 'overstretch' if 'overstretch_veto' in acts else 'in_band')
                groups[label].append(v)
    stats = {}
    for k,b in groups.items():
        local = [v for v in b if v['passive']]
        stats[k] = dict(n=len(b),states=len({v['state'] for v in b}),
             available=sum(v['available'] for v in b),passive=len(local),
             disjoint=sum(v['disjoint_passive'] for v in local),
             moved_passive=sum(not v['stationary'] for v in local),
             full_pull=sum(any(v[j]['full']['action']=='would_pull' for j in ('loaded','change')) for v in b),
             full_misses=sum(any(v[j]['full']['action']=='would_pull' for j in ('loaded','change')) for v in local))
    return dict(groups=stats,authority=False,independent_trials=0,qualification=False)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified observations')
    rows = {g:{n:grade(g,n,v) for n,v in group.items()}
            for g,group in read(OUT/'predictions.json').items()}
    report = summarize(rows,cfg['slots'])
    check(plan()==cfg and lock(OUT)==read(OUT/'lock.json'),'changed inputs')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(report,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --score and prediction seal')
        score(cfg,sys.argv[2])
