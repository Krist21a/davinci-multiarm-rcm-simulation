"""Return support is a passive observation. It cannot identify cut completion or permit motion."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_passive_rays as eye
import phase4_pooled_return_audit as pool
import phase4_terminal_residual as residual
import phase4_return_sites_audit as control
import run_phase4_sites_resume_v1 as trial
from phase4_pooled_return_audit import ROOT,HOME,DATA,read,sha,emit,check,dual,material,lock,exp,flow,run,PROBES
from phase4_terminal_residual import FINAL,POST,PARK

ID = 'phase4_passive_rays_v1'
OUT = DATA/ID
ARRIVAL = 'fourth_arrival'
NORMAL = 'phase4_visual_resume_v16'
PINS = {residual.ID:'4f2b8c579ddbe7e84c0dff018f674b7aa3820148974909abade161d3e3e2a155',
        residual.base.ID:'8f13baaed74681d7490cfd16703b11426bd6556d5173d51f65e3ca97b7717b3e',
        control.ID:'24d73aeb087a4f1fd6a1f99091c9318eee6048b8c09a0e2b25d0683a4d9b30a4'}
SOURCE = '2dd1293a1bf6de851e973b3087d42fad44d6303baa5b9ca690c75ee8b4f090a3'


def schedule():
    slots = {}
    for g in (residual.ID,residual.base.ID):
        for batch,group in read(HOME/g/'start.json')['slots'].items():
            slots[batch] = {n:{k:t for k,t in seq.items() if k in FINAL} for n,seq in group.items()}
    extra = read(HOME/control.ID/'start.json')['slots']
    slots[NORMAL] = {n:{k:t for k,t in seq.items() if k in FINAL} for n,seq in extra[NORMAL].items()}
    slots.update({g:extra[g] for g in PROBES})
    files = read(HOME/trial.ID/'lock.json')
    slots[trial.ID] = {n:{k:t for k,t in zip(FINAL,(691,692),strict=True)
                          if n+'/'+k+'.npz' in files} for n in control.SLOTS}
    return slots


def plan():
    for g,pin in PINS.items():
        p = HOME/g
        check(sha(p/'summary.json')==pin==sha(DATA/g/'summary.json') and
              read(p/'summary.json')['lock']==sha(p/'lock.json') and
              read(p/'lock.json')['start']==sha(p/'start.json'),'different controls')
    p = HOME/trial.ID
    check(sha(p/'lock.json')==SOURCE and sha(p/'dual/summary.json')==sha(DATA/trial.ID/'dual/summary.json')
          and read(p/'dual/summary.json')['scores']==sha(p/'dual/scores.json'),'changed acquisition')
    schedule_map = schedule()
    pins = {}
    for g,group in schedule_map.items():
        pins[g] = sha(HOME/g/'lock.json')
        check(pins[g]==sha(DATA/g/'lock.json'),'different source')
        files = read(HOME/g/'lock.json')
        if g not in PROBES:
            available = {v for v in files if Path(v).stem in FINAL and v.endswith('.npz')}
            check(available=={n+'/'+k+'.npz' for n,b in group.items() for k in b},'missing exposure')
    paths = [Path(__file__),Path(flow.CALIBRATED),*(Path(m.__file__) for m in
            (pool,eye,eye.ray,eye.ray.tracking,eye.ray.local,exp,exp.adjacent,flow,dual,material,
             control,residual,residual.base,residual.prior,residual.eye))]
    return dict(id=ID,pins=pins,controls=PINS,slots=schedule_map,
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
        authority=False,qualification=False,independent_trials=0,
        design='Retrospective after inspecting both new stops. All archived V4-10 chain and V2-16 '
        'resume fourth returns and parks, new returns, and available third park movement controls. '
        'Require distinct nearest samples, retain all overlapping candidate cells in the uncertainty '
        'set and separately report disjoint footprints. Test passive bounds against every observed '
        'combination of native rays. No state carry, no row selection. Compare five limits at 0.12 '
        'and MAD 0.15 mm. Contrast all-row physical spans from loading and movement since references, '
        'including incomplete cuts. No use for deciding completion, pulling, releasing or qualification.')


def observe(g,n,tags,ask):
    if not tags:
        return {}
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    def image(k):
        return dual.image(p/n,files,k,d[k]['digest'])
    keys = (POST,PARK) if g in PROBES else (PARK,ARRIVAL)
    def ref(k):
        return d['cycles']['3' if k==ARRIVAL else '2']['hold'][k]['reply']['current']
    anchors = [(image(j),ref(j)) for j in keys]
    loaded = d['hold']['arrival']['reply']
    a = d['observations']['arrival']
    check(a['digest']==a['call']['result']['digest'] and a['steps']==144 and
          all(d[j]['consumed'] for j in keys),'unconfirmed anchors')
    values = {}
    for k,t in tags.items():
        now = image(k)
        _,single = exp.adjacent.PRIMARY(ask,None,now)
        direct = single['reply']
        vote = eye.observe(loaded,anchors,now,direct)
        if g==trial.ID:
            old = d['cycles']['3']['hold'][k]
            prior = old['supplement']['direct']
            check(not old['passive']['accepted'] and old['passive']['action']=='missing' and
                  all(prior[m]==direct[m] for m in ('points','facts')),'different target contour')
        check(d[k]['steps']==t and vote['images']==[d[j]['digest'] for j in (*keys,k)]
              and d[keys[0]]['steps']<d[keys[1]]['steps']<t,'wrong order or exposure')
        blank = (now[0],np.zeros_like(now[1]),np.zeros_like(now[2]))
        empty = eye.observe(loaded,anchors,blank,direct)
        check(not empty['available'] and not empty['passive'],'depth-free approval')
        values[k] = dict(vote,tick=t,base=d[keys[0]]['steps'],blank=empty['images'][-1])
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
    if not observed:
        return {}
    p = DATA/g
    files = read(p/'lock.json')
    r = read(dual.evidence(p/n,files,'result.json'))
    with np.load(dual.evidence(p/n,files,'support.npz'),allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    for k,v in observed.items():
        i,j = v['base']-1,v['tick']-1
        count = r['monitor'][j]['closures']
        check(count==(3 if g in PROBES else 4),'unbound cut count')
        edges = sum(x['constraints'] for x in r['tissue']['cut_events'][:count])
        spans = material.spans(nodes[143],nodes[j])
        change = material.spans(nodes[i],nodes[j])
        stationary = bool(np.all(tcp[i:j+1]==tcp[i]))
        native = None
        if v['available']:
            a,b = material.STATIONS['left']
            idx = np.asarray(v['rows'])
            distance = lambda t: 1000.*np.linalg.norm(nodes[t,idx,b]-nodes[t,idx,a],axis=1)
            values = distance(143)-distance(j)
            mm = float(np.median(values))
            mad = float(np.median(abs(values-mm)))
            interval = v['bounds']['limits']['loaded']
            native = dict(mm=mm,mad=mad,passive=mm<=.12 and mad<=.15,
                          covered=interval['low']<=mm<=interval['high'])
        v.update(edges=edges,stationary=stationary,native=native,loaded=spans,change=change,
                 state=sha256(nodes[[143,i,j]].tobytes()).hexdigest())
    return observed


def summarize(rows,slots):
    check(list(rows)==list(slots),'missing cohorts')
    bins = {k:[] for k in ('previous','residual','current','fixed','moved')}
    for g,b in rows.items():
        check(list(b)==list(slots[g]),'omitted trajectory')
        for n,seq in b.items():
            check({k:v['tick'] for k,v in seq.items()}==slots[g][n],'missing or shifted frame')
            for k,v in seq.items():
                check(not v['authority'] and v['blank'] not in v['images'] and
                      len(set(v['images']))==3 and v['tick']>v['base'],'wrong exposure')
                if v['available']:
                    limits = v['bounds']['limits']
                    good = v['distinct'] and v['contours']
                    check(tuple(limits)==eye.CHANNELS and len(v['counts'])==len(v['rows']) and
                          v['distinct']==(len({tuple(z) for z in v['chosen']})==len(v['rows'])) and
                          v['bounds']['combinations']==int(np.prod(v['counts'])) and min(v['counts'])>0 and
                          all(x['low']<=x['high'] and x['max_mad']>=0. and
                          x['passive']==(x['high']<=.12 and x['max_mad']<=.15) and
                          x['normal']==(x['passive'] and x['low']>=-.12) for x in limits.values()) and
                          all(v['bounds'][m]==all(x[m] for x in limits.values()) and
                          v[m]==(good and v['bounds'][m]) for m in ('passive','normal')) and
                          v['disjoint_passive']==(not v['shared'] and v['passive']),'changed bounds')
                else:
                    check(not v['passive'] and not v['normal'] and v['native'] is None,'missing accepted')
                kind = ('fixed' if v['stationary'] else 'moved') if g in PROBES else (
                    'current' if g==trial.ID else 'previous' if v['edges']==18 else 'residual')
                adverse = any(z['action'] not in ('overstretch_veto','in_band') for z in v['loaded'].values())
                bins[kind].append(dict(v,adverse=adverse))
    groups = {}
    for k,b in bins.items():
        local = [v for v in b if v['passive']]
        groups[k] = dict(n=len(b),states=len({v['state'] for v in b}),
             available=sum(v['available'] for v in b),passive=len(local),normal=sum(v['normal'] for v in b),
             disjoint=sum(v.get('disjoint_passive',False) for v in b),adverse=sum(v['adverse'] for v in b),
             unsafe=sum(v['adverse'] for v in local),row_errors=sum(not v['native']['passive'] for v in local),
             covered=sum(v['native']['covered'] for v in local),
             moved_passive=sum(not v['stationary'] for v in local),
             incomplete_passive=sum(v['edges']!=18 for v in local) if k not in ('fixed','moved') else None)
    return dict(groups=groups,authority=False,independent_trials=0,qualification=False)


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
