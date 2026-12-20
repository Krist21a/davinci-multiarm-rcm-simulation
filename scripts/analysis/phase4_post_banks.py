"""Retrospective transfer of the archived bank and two-jaw estimators across the third closure."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_neighbourhood as previous
import phase4_bank_transport as bank
import phase4_bank_strain as strain
from phase4_post_visibility import (study,run,DATA,HOME,ROOT,read,emit,check,sha,lock,POST,END,eye,
                                    dual,SLOTS,material)

ID = 'phase4_post_banks_v1'
OUT = DATA/ID
PIN = '5c737a3cb36496b48fe8b96928d82b110ebb4cf816c2b58e42316ae8de86c845'
GROUPS = (run.ID,study.ID)
TAGS = (END,POST)
TICKS = (534,587)


def plan():
    p = previous.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/previous.ID/'summary.json') and
          read(p/'summary.json')['scores']==sha(p/'scores.json') and
          read(p/'summary.json')['lock']==sha(p/'lock.json') and
          read(p/'lock.json')==lock(p) and read(p/'start.json')==previous.plan(),'unsealed coverage')
    locks = {}
    for g in GROUPS:
        q = DATA/g/'dual'
        check(sha(q/'lock.json')==sha(HOME/g/'dual/lock.json') and lock(q)==read(q/'lock.json') and
              read(q/'start.json')['physical']==sha(q.parent/'lock.json') and
              sha(q/'scores.json')==sha(HOME/g/'dual/scores.json')==read(q/'summary.json')['scores'],
              'changed two-view source')
        locks[g] = sha(q/'lock.json')
    paths = [Path(__file__),*(Path(m.__file__) for m in (previous,bank,bank.aperture,bank.aperture.direct,
             bank.local,bank.prior,strain,eye.contour,dual,material))]
    return dict(id=ID,locks=locks,parent=PIN,slots=list(SLOTS),tags=list(TAGS),models=list(strain.MODELS),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},authority=False,qualification=False,
        independent_trials=0,design='Retrospective optical transfer, no new calibration. Both paired '
        'histories in each large release group. Read from the second park to the open arrival and '
        'return independently using the existing slit and shaft readers. Test all original models '
        'on RIGHT change relative to the second park, never use a left anchor for the right. Report '
        'coverage, normal and adverse decisions, errors and abstentions. Require all four models '
        'to agree on the correct relative class on all eight observations for a usable screen. '
        'The loaded right span still has no optical anchor. No clearance or qualification.')


def observe(g,n,views):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    ref = d['observations']['arrival']
    axes = ref['call']['result']
    parked = d['hold']['second_park']['reply']
    check(axes['bound'] and axes['observed'] and axes['digest']==ref['digest']
          and d['second_park']['steps']==353 and parked['facts']==d['hold']['arrival']['reply']['facts'],
          'unverified starting frame')
    a,b = [eye.contour.values(item)[:,[0,2]] for item in (parked,parked['current'])]
    optical = np.array([axes[k] for k in ('front_m','u','v')])
    centre = np.median(bank.project(b[b[:,0,2]>0.,0]),axis=0)
    origin = bank.summarize(bank.offsets(a,b,optical[1])['chord'])
    def frame(k):
        return dual.image(p/n,files,k,d[k]['digest'])
    base = frame('second_park')
    results = {}
    for k,t in zip(TAGS,TICKS,strict=True):
        v = views[k]['view']
        check(v['images']==[ref['digest'],*(d[j]['digest'] for j in
              ('second_park','split_wide_0',k,'dual_'+k))] and len(set(v['images']))==5
              and not v['authority'] and d[k]['steps']==t,'unbound optical channels')
        change,jaw = bank.measure(base,frame(k),centre,optical,axes['half_mm'])
        inputs = dict(jaw=jaw,shaft=v['measurements']['wide_texture']['sides'][1],left=change['left_mm'],
                      right=change['right_mm'],anchor=origin['mm'],mad=origin['mad'])
        results[k] = dict(images=v['images'],inputs=inputs,result=strain.estimate(inputs))
    return results


def predict(cfg):
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    data = {}
    for g in GROUPS:
        views = read(DATA/g/'dual/predictions.json')
        data[g] = {n:observe(g,n,views[n]) for n in SLOTS}
    check(plan()==cfg,'changed optical inputs')
    emit(OUT/'predictions.json',data)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,values):
    p = DATA/g
    records = read(p/'dual/scores.json')[n]['rows']
    with np.load(dual.evidence(p/n,read(p/'lock.json'),'support.npz'),allow_pickle=False) as f:
        nodes = f['nodes']
    output = {}
    for k,t in zip(TAGS,TICKS,strict=True):
        r, = [x for x in records if x['tag']==k]
        actual = material.spans(nodes[352],nodes[t-1])['right']
        loaded = material.spans(nodes[143],nodes[t-1])['right']
        item = values[k]
        check(t==r['tick'] and item['images'][-2:]==r['images'] and actual==r['relative']['right']
              and loaded==r['loaded']['right'],'different material or optical history')
        output[k] = dict(item,actual=actual,loaded=loaded,geometry=r['geometry'])
    return output


def summarize(data):
    check(list(data)==list(GROUPS),'missing control')
    seen = set()
    results = {}
    for g,seq in data.items():
        check(list(seq)==list(SLOTS) and all(list(r)==list(TAGS) for r in seq.values()),'incomplete histories')
        for r in seq.values():
            check(r[END]['images'][:3]==r[POST]['images'][:3],'different references')
    for tag in TAGS:
        samples = [v[tag] for group in data.values() for v in group.values()]
        actual = []
        by_model = {k:[] for k in strain.MODELS}
        for x in samples:
            check(strain.estimate(x['inputs'])==x['result'] and not x['result']['authority']
                  and len(set(x['images']))==5 and not seen.intersection(x['images'][-2:]),
                  'reused image or invalid bank result')
            seen.update(x['images'][-2:])
            a = x['actual']
            check(strain.classify(a['mm'])==a['action'],'invalid relative width')
            actual.append(a['action'])
            for k,items in by_model.items():
                v = x['result']['models'][k]['change']['right']
                items.append(dict(mm=v,label=strain.classify(v),
                                  error=None if v is None else abs(v-a['mm'])))
        scores = {}
        for k,items in by_model.items():
            errors = [x['error'] for x in items if x['error'] is not None]
            scores[k] = dict(correct=sum(x['label']==a for x,a in zip(items,actual,strict=True)),
                false_normal=sum(x['label']=='in_band' and a!='in_band' for x,a in zip(items,actual,strict=True)),
                missing=len(items)-len(errors),mae_mm=float(np.mean(errors)) if errors else None,
                predicted=[x['mm'] for x in items])
        results[tag] = dict(actual=actual,mm=[x['actual']['mm'] for x in samples],models=scores,
                            geometries=len({x['geometry'] for x in samples}))
    return dict(stages=results,screen=all(s['correct']==4 for v in results.values() for s in v['models'].values()),
                qualification=False,independent_trials=0,authority=False)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and read(OUT/'lock.json')==lock(OUT) and cfg==read(OUT/'start.json')
          and not (OUT/'scores.json').exists(),'changed prediction seal')
    rows = {g:{n:grade(g,n,v) for n,v in seq.items()} for g,seq in read(OUT/'predictions.json').items()}
    report = summarize(rows)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'different inputs')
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
