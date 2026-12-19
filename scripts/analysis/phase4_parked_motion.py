"""Controlled check of a fixed cutter image reference and an independent wide-motion veto."""
import argparse
from pathlib import Path

import numpy as np

import phase4_surface_motion as base
from phase4_surface_motion import (read,emit,sha,DATA,ROOT,HOME,dual,check,lock,parent,eye,xyz,
                                   NORMAL,FRESH,CHALLENGE)
import phase4_stationary_peaks as peak

ID = 'phase4_parked_motion_v1'
OUT = DATA/ID
PIN = '87391b1cb1168ceea6c78919f4fb1aaa05d7362c10c911ca3a421208e5ee2583'
FIRST = 'third_stage'


def plan():
    cfg = read(base.OUT/'start.json')
    report = read(base.OUT/'summary.json')
    check(cfg==base.plan() and sha(base.OUT/'summary.json')==PIN==sha(HOME/base.ID/'summary.json')
          and report['lock']==sha(base.OUT/'lock.json') and lock(base.OUT)==read(base.OUT/'lock.json')
          and sha(base.OUT/'scores.json')==report['scores']==sha(HOME/base.ID/'scores.json'),
          'unsealed comparison')
    groups = {g:{n:[[k,t] for k,t in v if k not in ('third_confirm',FIRST)] for n,v in b.items()}
              for g,b in cfg['cases'].items() if g!=FRESH}
    check(sum(len(v) for b in groups.values() for v in b.values())==46,'unexpected matched exposures')
    files = [Path(__file__),*(Path(m.__file__) for m in (base,eye,peak,peak.change,peak.shaft))]
    return dict(id=ID,source=PIN,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        cases=groups,authority=False,qualification=False,independent_trials=0,
        design='Known outcomes. Change only the image used for registration to the first closed '
        'third-stage view. Keep all loaded and near visual points. This assumes no station motion '
        'during the approach and does not reset the initial span. Report actual drift of the skipped '
        'interval. Require exact pose, closed jaws and lens at the two shutters. Retain repeat '
        'exposures as controls for noise. Re-evaluate all subsequent views from the nine batches. '
        'No subsequent matched image in the right-leading stops. For the four V16 histories no '
        'simultaneous wide pair is recorded. On all other views add the frozen two-way outline and '
        'texture bracket as a veto only. Compare near and parked reference, each with and without '
        'the veto, and the veto alone. Report full support exceptions, unseen motion, stationary '
        'coverage and local accuracy separately. Identify repeated image pairs and mechanical histories. '
        'Never use an unchanged tool as proof of material support or grant a cut.')


def camera(a,b):
    q = b.get('arms',{}).get('psm2',{})
    lens = b['shutter'].get('during',b['lens'].get('during'))
    check(a['q']==b.get('q',q.get('q')) and len(a['q'])==6 and
          a['jaws']==b.get('jaws',q.get('joints'))==[0.,0.] and a['shutter']['during']==lens
          and lens['width']==1152 and lens['height']==1088 and a['stamp']<=b['stamp']
          and a['digest']!=b['digest'],'different view, open or stale cutter')


def wide_tag(g,k):
    if g==NORMAL:
        return None
    if g==parent.still.ID:
        return 'dual_'+k
    if k.startswith('retry_'):
        return k.replace('retry_','retry_wide_')
    return k+'_wide'


def evidence(a,b,u):
    v = peak.observe(a,b,u)
    check(v['negative_controls']==4 and not v['authority'] and v['ms']>0. and
          all(v[k]==x for k,x in peak.screen(v['pairs'],u).items()),'incomplete wide reading')
    return v


def observe(g,n,views,prior,cache):
    root = DATA/g
    files = read(root/'lock.json')
    d = read(dual.evidence(root/n,files,'run.json'))
    u = np.asarray(d['observations']['arrival']['call']['result']['u'],float)
    anchor,near = np.array(prior['anchor']),np.array(prior['near'])
    check(np.array_equal(near,xyz(d['cycles']['2']['hold']['third_near']['reply']['current']))
          and np.array_equal(anchor,xyz(d['hold']['arrival']['reply'])),'changed visual reference')
    def image(k):
        return dual.image(root/n,files,k,d[k]['digest'])
    def wide(k):
        key = wide_tag(g,k)
        check(d[key]['steps']==d[k]['steps'] and d[key]['stamp']==d[k]['stamp'],'unsynchronized lenses')
        return image(key)
    first = image(FIRST)
    paired = None if g==NORMAL else wide(FIRST)
    seq = []
    old = {v['tag']:v['observation'] for v in prior['seq']}
    for tag,tick in views:
        camera(d[FIRST],d[tag])
        check(tick==d[tag]['steps'] and old[tag]['images']==[d['third_near']['digest'],d[tag]['digest']],
              'different input')
        current = image(tag)
        ids = [d[FIRST]['digest'],d[tag]['digest']]
        key = (*ids,anchor.tobytes(),near.tobytes())
        if key not in cache:
            cache[key] = base.worker(anchor,near,first,current)
        item = cache[key]
        base.validate(item,anchor,near,ids)
        extra = evidence(paired,wide(tag),u) if paired is not None else None
        if extra is not None:
            check(extra['images']==[d[wide_tag(g,k)]['digest'] for k in (FIRST,tag)],'changed wide inputs')
        seq.append(dict(tick=tick,tag=tag,observation=item,wide=extra))
    return dict(start=prior['start'],stage=d[FIRST]['steps'],anchor=prior['anchor'],near=prior['near'],seq=seq)


def predict():
    cfg = plan()
    prior = read(base.OUT/'predictions.json')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    cases,cache = {},{}
    for g,b in cfg['cases'].items():
        cases[g] = {n:observe(g,n,v,prior[g][n],cache) for n,v in b.items()}
        print('replayed',g,len(cache),flush=True)
    check(cfg==plan(),'different references')
    emit(OUT/'predictions.json',cases)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def diagnostics(x):
    return {k:{j:v[j] for j in ('mm','state','error_mm')} for k,v in x['methods'].items()}


def grade(g,n,q,prior):
    table = {x['tag']:x for x in prior}
    stage = table[FIRST]
    check(q['stage']==stage['tick'],'wrong starting view')
    results = base.grade(g,n,q)
    files = read(DATA/g/'lock.json')
    with np.load(dual.evidence(DATA/g/n,files,'support.npz'),allow_pickle=False) as f:
        tcp,nodes = f['tcp'],f['nodes']
    idx = np.array(stage['local']['rows'])-4
    start,end = q['start']-1,q['stage']-1
    delta = 1000.*(nodes[end,4:8][idx][:,[1,14]]-nodes[start,4:8][idx][:,[1,14]])
    drift = np.linalg.norm(delta,axis=2).max(0).tolist()
    seq = []
    for item,val in zip(results,q['seq'],strict=True):
        old = table[item['tag']]
        check(old['images'][1]==item['images'][1] and stage['images'][1]==item['images'][0]
              and all(old[k]==item[k] for k in ('tick','geometry','local','arms_mm','spans','bilateral')),
              'unmatched output')
        wide = val['wide']
        check((wide is None)==(g==NORMAL),'missing paired evidence')
        if wide is not None:
            check(not wide['authority'] and wide['negative_controls']==4 and
                  peak.screen(wide['pairs'],np.asarray(wide['axis']))['bracket']==wide['bracket'],
                  'modified wide veto')
        j = item['tick']
        path = 1000.*np.linalg.norm(tcp[end:j,:,:,3]-tcp[end,:,:,3],axis=2)
        seq.append(dict(tick=j,tag=item['tag'],geometry=item['geometry'],images=item['images'],
            local=item['local']['action'],bilateral=item['bilateral'],drift_mm=drift,
            max_motion_mm=float(path.max()),stationary=bool(path.max()<=.01),
            wide=wide['bracket'] if wide else None,wide_ids=wide['images'] if wide else None,
            near=diagnostics(old),parked=diagnostics(item)))
    return seq


def metrics(seq):
    paired = [x for x in seq if x['wide'] is not None]
    def status(samples):
        return dict(n=len(samples),stable=sum(x['stationary'] and x['bilateral'] and
                     x['local']=='in_band' for x in samples),
                    moving=sum(not x['stationary'] for x in samples),
                    abnormal=sum(x['local']!='in_band' for x in samples),
                    bilateral_exceptions=sum(not x['bilateral'] for x in samples))
    result = dict(n=len(seq),local_abnormal=sum(x['local']!='in_band' for x in seq),
                  paired=status(paired),wide=status([x for x in paired if x['wide']]))
    for ref in ('near','parked'):
        result[ref] = {}
        for k in eye.MODES:
            def quiet(x):
                return x[ref][k]['state']=='in_band'
            values = [x[ref][k]['error_mm'] for x in seq if x[ref][k]['error_mm'] is not None]
            result[ref][k] = dict(correct=sum(x[ref][k]['state']==x['local'] for x in seq),
                unresolved=sum(x[ref][k]['state']=='unresolved' for x in seq),
                quiet=status([x for x in seq if quiet(x)]),
                combined=status([x for x in paired if x['wide'] and quiet(x)]),
                median_motion_error_mm=np.median(values,axis=0).tolist() if values else None)
    return result


def summarize(rows,cfg):
    check(list(rows)==list(cfg['cases']),'wrong groups')
    groups,unique = {},{}
    for g,table in rows.items():
        check(list(table)==list(cfg['cases'][g]),'missing trajectory')
        for n,seq in table.items():
            check([[x['tag'],x['tick']] for x in seq]==cfg['cases'][g][n],'missing images')
            for x in seq:
                check(x['stationary']==(x['max_motion_mm']<=.01) and
                      (x['wide'] is None)==(x['wide_ids'] is None)==(g==NORMAL)
                      and len(set(x['images']))==2 and (g==NORMAL or len(set(x['wide_ids']))==2),
                      'inconsistent movement or stale shutter')
                key = (*x['images'],*(x['wide_ids'] or []),x['geometry'])
                check(unique.setdefault(key,x)==x,'different duplicate')
        groups[g] = metrics([x for seq in table.values() for x in seq])
    seq = list(unique.values())
    all_views = [v for t in rows.values() for w in t.values() for v in w]
    check(len(all_views)==46,'missing comparisons')
    return dict(views=metrics(all_views),unique=metrics(seq),groups=groups,
        states=len({x['geometry'] for x in seq}),max_drift_mm=np.max([x['drift_mm'] for x in seq],axis=0).tolist(),
        authority=False,qualification=False,independent_trials=0)


def score(pin):
    cfg = plan()
    check(read(OUT/'start.json')==cfg and read(OUT/'lock.json')==lock(OUT)
          and sha(OUT/'lock.json')==pin and not (OUT/'scores.json').exists(),'unverified replay')
    old = read(base.OUT/'scores.json')
    rows = {g:{n:grade(g,n,q,old[g][n]) for n,q in b.items()} for g,b in read(OUT/'predictions.json').items()}
    result = summarize(rows,cfg)
    check(plan()==cfg and read(OUT/'lock.json')==lock(OUT),'changed sources')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(result,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--predict',action='store_true')
    mode.add_argument('--score')
    args = parser.parse_args()
    predict() if args.predict else score(args.score)
