"""Seal native surface estimates before comparing them with support.npz. No control access."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','vision','learn','tests','build')]
import phase4_surface_consensus as vision
import phase4_return_visibility as previous
from phase4_return_visibility import ROOT,DATA,HOME,PARENTS,dual,read,check,sha,emit,sync,POST
from phase4_post_support import lock,material

ID = 'phase4_surface_consensus_v1'
OUT = DATA/ID
OLD,NEW = PARENTS
SLOTS = tuple(sync.SLOTS)
STAGE,SETTLED = sync.TAGS[2:4]
NEAR = tuple(sync.TAGS[:2])
PARK = ('second_post','second_park')
REFS = ('arrival',*NEAR)


def schedule():
    check(len(SLOTS)==4 and SLOTS[2:]==tuple(previous.SLOTS),'wrong targets')
    return {NEW:{n:[*('recovery_'+str(i) for i in range(size)),*([STAGE] if n in SLOTS[2:] else [])]
                 for n,size in zip(SLOTS,(3,4,5,5),strict=True)},
            OLD:{n:[STAGE,SETTLED,POST] for n in SLOTS[2:]}}


def protocol():
    for name,pin in PARENTS.items():
        a,b = DATA/name,HOME/name
        check(sha(a/'dual/summary.json')==pin==sha(b/'dual/summary.json')
              and sha(a/'lock.json')==sha(b/'lock.json')==read(a/'dual/start.json')['physical']
              and read(a/'dual/lock.json')==lock(a/'dual')
              and read(a/'dual/summary.json')['lock']==sha(a/'dual/lock.json'),'changed parent')
    paths = [Path(__file__),*(Path(m.__file__) for m in
             (vision,vision.tracking,vision.tracking.local,dual,sync,material,previous))]
    return dict(id=ID,schedule=schedule(),parents=PARENTS,
                inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                design='Use only the two earlier confirmed images at each placement. For each endpoint '
                'obtain both native bidirectional contour shifts, independently refit all current depths. '
                'The detector receives no point on the current frame, servo instruction or current flow. '
                'Require both scales, both anchors, all common rows and the original limits. '
                'Evaluate all 17 actual recovery exposures from second_post and second_park, then both '
                'targets at stage, the symmetric settled controls and the post-cut failures from near and '
                'confirmation. Include all registered repeat shutters, without choosing a best one. '
                'Screen requires both new primaries to corroborate the observed flow, six of six new '
                'and six of six symmetric stage surface checks, at least four physical out-of-band controls '
                'with estimable contours, and no clear on any physical out-of-band case, including post. '
                'Report missing, clock, repeats and unique states. No change to controls or cut permissions.',
                exposure_count=37,comparison_ms=200,independent_trials=0,qualification=False,authority=False)


def tags(d,k):
    return [k,*(sync.validate(d,k,i)[0] for i in range(2))] if k in (STAGE,SETTLED) else [k]


def observe(parent,n,keys):
    root = DATA/parent
    folder = root/n
    files = read(root/'lock.json')
    d = read(dual.evidence(folder,files,'run.json'))
    arrival = d['observations']['arrival']
    axes = arrival['call']['result']
    check(axes['bound'] and axes['observed'] and axes['digest']==arrival['digest'],'incorrect optical axis')
    def frame(tag):
        v = arrival if tag=='arrival' else d[tag]
        return dual.image(folder,files,tag,v['digest'])
    base = frame('arrival'),d['hold']['arrival']['reply']
    held = dict(d['hold'],**d.get('cycles',{}).get('2',{}).get('hold',{}))
    cache,results = {},{}
    for k in keys:
        prior = PARK if k.startswith('recovery_') else NEAR
        if prior not in cache:
            cache[prior] = [(frame(h),held[h]['reply']['current']) for h in prior]
        check(all(d[h]['consumed'] and held[h]['timing']['functional'] for h in prior)
              and arrival['steps']<d[prior[0]]['steps']<d[prior[1]]['steps']<d[k]['steps'],
              'future or unconfirmed reference')
        group = results[k] = []
        for tag in tags(d,k):
            now = frame(tag)
            start = perf_counter_ns()
            item = vision.compare(base,cache[prior],now,axes['u'])
            item.update(ms=(perf_counter_ns()-start)*1.e-6)
            check(item['images']==[arrival['digest'],*(d[h]['digest'] for h in prior),d[tag]['digest']],
                  'different shutters')
            if tag==k and k in (STAGE,SETTLED,POST):
                rec = held[k]
                candidate = rec['reply']['current']
                if 'supplement' in rec:
                    candidate = rec['supplement']['spans']['initial']
                item['flow'] = candidate['measurement']
                item['agreement'] = vision.agrees_with_flow(item,candidate)
            group.append(item)
        print(parent,n,k,[(v['reason'],v.get('agreement')) for v in group],flush=True)
    return results


def predict():
    cfg = protocol()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    rows = {p:{n:observe(p,n,keys) for n,keys in group.items()} for p,group in cfg['schedule'].items()}
    check(cfg==protocol(),'changed sources')
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(parent,n,seq):
    root = DATA/parent
    files = read(root/'lock.json')
    d = read(dual.evidence(root/n,files,'run.json'))
    with np.load(dual.evidence(root/n,files,'support.npz'),allow_pickle=False) as src:
        nodes = src['nodes']
    result = {}
    for k,group in seq.items():
        tick = d[k]['steps']
        refs = PARK if k.startswith('recovery_') else NEAR
        actual = material.spans(nodes[143],nodes[tick-1])
        unsafe = any(v['action']!='in_band' for v in actual.values())
        indices = [143,*(d[j]['steps']-1 for j in refs),tick-1]
        geometry = sha256(np.ascontiguousarray(nodes[indices]).tobytes()).hexdigest()
        check(len(group)==len(tags(d,k)) and d['observations']['arrival']['steps']==144,'wrong sample')
        for tag,v in zip(tags(d,k),group,strict=True):
            check(v['images']==[d['observations']['arrival']['digest'],*(d[h]['digest'] for h in refs),
                  d[tag]['digest']] and not v['authority'] and v['ms']>0.,'stale evidence')
        result[k] = dict(tick=tick,geometry=geometry,actual=actual,unsafe=unsafe,views=group)
    return result


def summarize(rows):
    settings = schedule()
    check(list(rows)==list(settings),'wrong studies')
    all_views,negatives,stages,states,primary = [],[],{NEW:[],OLD:[]},set(),[]
    for p,group in rows.items():
        check(list(group)==list(settings[p]),'missing trial')
        for n,seq in group.items():
            check(list(seq)==settings[p][n],'changed sample order')
            for k,x in seq.items():
                views = x['views']
                states.add(x['geometry'])
                check(len(views)==(3 if k in (STAGE,SETTLED) else 1)
                      and x['unsafe']==any(v['action']!='in_band' for v in x['actual'].values())
                      and len({v['images'][-1] for v in views})==len(views),'incorrect snapshot')
                for v in views:
                    check(not v['authority'] and v['usable']==(v['reason']=='corroborated')
                          and (not v['usable'] or len(v['paths'])==4 and
                          all(vision.fits(t[m],v['rows']) for t in v['paths'] for m in ('loaded','relative'))),
                          'wrong status')
                all_views.extend(views)
                if x['unsafe']:
                    negatives.extend(views)
                if k==STAGE:
                    stages[p].extend(views)
                    if p==NEW:
                        primary.append(views[0]['agreement'])
    check(len(all_views)==37 and len(primary)==2 and all(len(v)==6 for v in stages.values()),'incomplete study')
    hits = {p:sum(v['usable'] for v in group) for p,group in stages.items()}
    false = sum(v['usable'] for v in negatives)
    available = sum(len(v['paths'])==4 for v in negatives)
    return dict(exposures=len(all_views),states=len(states),reasons=dict(Counter(v['reason'] for v in all_views)),
                unsafe=len(negatives),unsafe_matched=available,false_quiet=false,stage=hits,
                agreement=sum(primary),within_200_ms=sum(v['ms']<=200. for v in all_views),
                screen=all(primary) and min(hits.values())==6 and available>=4 and not false,
                authority=False,qualification=False,independent_trials=0)


def score(pin):
    check(sha(OUT/'lock.json')==pin and read(OUT/'lock.json')==lock(OUT)
          and protocol()==read(OUT/'start.json') and not (OUT/'scores.json').exists(),'changed predictions')
    rows = {p:{n:grade(p,n,v) for n,v in group.items()}
            for p,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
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
