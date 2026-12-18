"""Fixed transfer to V7 and V8, including single-channel swaps and reversed optical pairs."""
from pathlib import Path
import sys

import numpy as np

import phase4_native_inner as fixed
from phase4_native_inner import (ROOT,HOME,DATA,SLOTS,sha,read,emit,lock,check,photo,images,response,optical)
import phase4_transverse_hold as prior

ID = 'phase4_native_inner_transfer_v1'
OUT = DATA/ID
PIN = '7fb30fe3ebddf9891782c6c107a89aa2bc6c28e99721060045c4b0e9f78c9638'
OLD = 'e930cd9b487f6f1bb84512ac72a6f5f9a85e73e64ae8732949dd698944bc4e02'
KEYS = [k+'/'+n for k in prior.PINS for n in SLOTS]
MODES = [*prior.MODES,'reverse']


def plan():
    check(set(KEYS).isdisjoint(fixed.KEYS),'overlapping slots')
    for m,h in ((fixed,PIN),(prior,OLD)):
        p = HOME/m.ID
        s = read(p/'summary.json')
        check(sha(p/'summary.json')==h and sha(p/'scores.json')==s['scores']
              and sha(p/'lock.json')==s['lock'] and sha(p/'start.json')==read(p/'lock.json')['start']
              and read(p/'start.json')==m.plan() and not s['authority'] and not s['qualification'],
              'unbound optical study')
    return dict(id=ID,groups=prior.PINS,method=PIN,previous=OLD,keys=KEYS,modes=MODES,
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),Path(fixed.__file__),
            Path(prior.__file__),Path(optical.__file__),Path(optical.local.__file__),Path(optical.transverse.__file__))},
        design='Transfer the frozen direct contour measurement without parameter changes to all '
               'V7 and V8 recovery and waypoint exposures. These older trajectories supported '
               'the original transverse observer and are not fresh validation. Report every '
               'direction including missing on true loosenings, static controls, reverse pairs '
               'and the two archived single-channel swaps. Require every loosening to call for '
               'a pull and none on other inputs. Does not authorize confirmation, motion or qualification.')


def predict():
    spec = plan()
    check(not OUT.exists(),'repeat comparison')
    check(read(HOME/prior.ID/'lock.json')==lock(prior.OUT),'changed archived readings')
    previous = read(prior.OUT/'predictions.json')
    check(list(previous)==KEYS,'different source slots')
    rows = {}
    OUT.mkdir()
    emit(OUT/'start.json',spec)
    for key in KEYS:
        p,files,d,events = prior.history(key)
        items = rows[key] = {}
        check(list(events)==list(previous[key]),'missing archived event')
        if not events:
            continue
        arrival = d['observations']['arrival']
        a = photo(p,files,'arrival',arrival['digest'])[:2]
        axes = list(prior.axes(p,arrival))
        for tag,e in events.items():
            cur = d[tag]
            b = photo(p,files,tag,cur['digest'])[:2]
            prior_read = previous[key][tag]
            check(axes==prior_read['axes'] and list(prior_read['results'])==MODES and
                  e['ids']==[prior.source.sensor.optics.fingerprint(prior.source.select(x,prior.source.axes(10)))
                             for x in (a,b)],'changed images')
            r = e['reply']
            x,y = r['points'],r['current']['points']
            group = items[tag] = dict(ids=[arrival['digest'],cur['digest']],cases={})
            for mode,obs in prior_read['results'].items():
                prior.verify(obs,axes)
                pair,points = ((b,a),(y,x)) if mode=='reverse' else (
                    ((a,a),(x,x)) if mode=='jaw_only' else ((a,b),(x,y)))
                test = optical.compare(pair,points,obs,axes,np.asarray(images.intrinsics(10)),images.K)
                group['cases'][mode] = dict(test,prior_action=obs['guarded']['action'])
    check(read(HOME/prior.ID/'lock.json')==lock(prior.OUT) and plan()==spec,'changed inputs')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(raw):
    check(list(raw)==KEYS,'missing trials')
    scores = {}
    for key,items in raw.items():
        p,files,d,events = prior.history(key)
        check(list(items)==list(events) and sha(p/'support.npz')==files[p.name+'/support.npz'],
              'changed scoring source')
        row = scores[key] = {}
        if not items:
            continue
        with np.load(p/'support.npz',allow_pickle=False) as f:
            nodes = f['nodes']
        for tag,record in items.items():
            tick = d[tag]['before']['tick']
            check(record['ids']==[d['observations']['arrival']['digest'],d[tag]['digest']]
                  and list(record['cases'])==MODES,'changed tags')
            a,b = nodes[143],nodes[tick-1]
            actual = response.spans(a,b)['left']
            case = record['cases']['real']
            row[tag] = dict(record,tick=tick,left=actual,actual=images.physical.grade(case['width'],a,b))
    return scores


def summarize(scores):
    check(list(scores)==KEYS,'lost slots')
    rows = [x for v in scores.values() for x in v.values()]
    check(len(rows)==12 and sum(bool(v) for v in scores.values())==5
          and all(list(x['cases'])==MODES for x in rows),'different support set')
    positive = [x for x in rows if x['left']['action']=='would_pull']
    negative = [x for x in rows if x['left']['action']!='would_pull']
    confirmed = sum(bool(x['cases']['real']['pull'] and x['actual'] and x['actual']['agrees']) for x in positive)
    false = sum(x['cases']['real']['pull'] for x in negative)
    conflicts = sum(x['cases'][k]['pull'] for x in rows for k in ('stock_only','jaw_only'))
    reverse = sum(x['cases']['reverse']['pull'] for x in rows)
    baseline = sum(x['cases']['real']['prior_action']=='would_pull' for x in positive)
    return dict(exposures=len(rows),positive=len(positive),control=len(negative),correct=confirmed,
        prior_correct=baseline,false_pulls=false,swaps=len(rows)*2,swap_pulls=conflicts,reverse_pulls=reverse,
        passed=confirmed==len(positive) and not (false or conflicts or reverse),authority=False,qualification=False)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and read(OUT/'start.json')==plan(),'changed optical inputs')
    scores = grade(read(OUT/'predictions.json'))
    result = summarize(scores)
    emit(OUT/'scores.json',scores)
    emit(OUT/'summary.json',dict(result,scores=sha(OUT/'scores.json'),lock=pin))
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--predict']:
        predict()
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected --predict or --score SEAL')
        score(sys.argv[2])
