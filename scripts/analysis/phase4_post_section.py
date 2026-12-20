"""Resolve optical chord changes into transverse, longitudinal and normal components after cutting."""
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_common_screen as base
import phase4_reserve_crossed as deeper
import phase4_post_visibility as sensor
from phase4_post_common_screen import (ROOT,DATA,HOME,read,sha,emit,check,dual,study,material,vision,flow,run,
                                       exp,POST,END,PARK,CONTROL,lock,PROBES)

ID = 'phase4_post_section_v1'
OUT = DATA/ID
PIN = '01d49d2a88e96bce7c541ed3aae58451dacd87a631642acd7fad3d972805d3ed'
CONTROL_PIN = '33b65603023d361ee27e9e4c8cad1b6bfeba1c64f625610dff7a81c4dda73056'
MODES = ('chord','section','transverse')
COLUMNS = [1,14]


def schedule():
    result = base.schedule()
    cases = read(HOME/deeper.ID/'start.json')['cases']
    check(list(cases)==list(base.ALL) and set(cases.values())==set(deeper.GROUPS),'wrong nominal controls')
    for n,g in cases.items():
        result.setdefault(g,{})[n] = {POST:458}
    return result


def plan():
    for source,pin in ((base,PIN),(deeper,CONTROL_PIN)):
        p = source.OUT
        check(pin==sha(p/'summary.json')==sha(HOME/source.ID/'summary.json')
              and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/source.ID/'scores.json')
              and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==source.lock(p)
              and read(p/'start.json')==source.plan(),'unverified common-ray or mechanical control')
    files = [Path(__file__),*(Path(m.__file__) for m in (base,vision,deeper,sensor,sensor.sensor,material,
             exp,flow,dual))]
    return dict(id=ID,parent=PIN,controls=CONTROL_PIN,slots=schedule(),modes=list(MODES),
        inputs={p.relative_to(ROOT).as_posix():sha(p) for p in files},authority=False,qualification=False,
        independent_trials=0,design='Retrospective attribution on every original first-return and '
        'fixture observation plus four additional nominal deeper grasps with the same initial mechanical '
        'histories as the released group. Reconstruct the original minimax fixed correspondence and '
        'use exactly the same coordinates for all metrics. Decompose the original signed chord change '
        'into three additive terms in the optically measured axes. Compare chord, cross section excluding '
        'longitudinal separation, and transverse projection with the original physical chord separately '
        'by matched rows and all three spans. Keep every abstention. No redefinition of the protected '
        'width, movement authority, compensation, threshold calibration or qualification.')


def basis(axes):
    u,v = [np.asarray(axes[k],float) for k in ('u','v')]
    b = np.array([u,v,np.cross(u,v)]).T
    check(b.shape==(3,3) and np.isfinite(b).all() and np.allclose(b.T@b,np.eye(3),rtol=0.,atol=1.e-6),
          'not a measured orthonormal chart')
    return b


def components(a,b,indices):
    """Use the middle rows of each full chord for the additive decomposition, retaining individual rows."""
    check(a.shape==b.shape==(len(indices),2,3) and len(indices) in (3,4)
          and list(indices)==sorted(set(indices)) and set(indices)<=set(range(4,8))
          and np.isfinite([a,b]).all(),'invalid measured stations')
    x,y = (1000.*(q[:,1]-q[:,0]) for q in (a,b))
    p,q = [np.linalg.norm(z,axis=1) for z in (x,y)]
    check(min(p.min(),q.min())>0.,'collapsed chord')
    terms = (x-y)*(x+y)/(p+q)[:,None]
    delta = p-q
    order = np.argsort(delta,kind='stable')
    middle = order[(len(order)-1)//2:len(order)//2+1]
    contribution = terms[middle].mean(0)
    check(np.allclose(terms.sum(1),delta,atol=1.e-9,rtol=0.) and
          abs(contribution.sum()-np.median(delta))<=1.e-9,'decomposition error')
    measurements = {}
    for k,cols in zip(MODES,([0,1,2],[0,2],[0]),strict=True):
        l,r = [np.linalg.norm(z[:,cols],axis=1) for z in (x,y)]
        valid = min(l.min(),r.min())>=8. and max(l.max(),r.max())<=18.
        e = np.median(l-r)
        mad = np.median(abs(l-r-e))
        state = ('missing' if not valid else 'dispersion' if mad>.15 else 'would_pull' if e>.12 else
                 'overstretch_veto' if e<-.12 else 'in_band')
        measurements[k] = dict(mm=float(e),mad=float(mad),action=state)
    shifts = 1000.*(b-a)
    return dict(rows=list(indices),centre=[indices[i] for i in middle],terms=contribution.tolist(),
                per_row=terms.tolist(),outer=shifts[:,0].tolist(),inner=shifts[:,1].tolist(),spans=measurements)


def observe(g,n,tags,ask,prior,cache):
    files = read(DATA/g/'lock.json')
    folder = DATA/g/n
    d = read(dual.evidence(folder,files,'run.json'))
    first = d['observations']['arrival']
    axes = first['call']['result']
    check(axes['bound'] and axes['observed'] and axes['digest']==first['digest'] and first['steps']==144
          and d[PARK]['steps']==353 and d[END]['consumed'],'changed optical origin')
    def frame(k):
        return dual.image(folder,files,k,(first if k=='arrival' else d[k])['digest'])
    a,b = d['hold']['arrival']['reply'],d['cycles']['2']['hold'][END]['reply']['current']
    loaded,park,arrived = [frame(k) for k in base.ANCHORS]
    B = basis(axes)
    out = {}
    for k,t in tags.items():
        now = frame(k)
        ids = [first['digest'],d[PARK]['digest'],d[END]['digest'],d[k]['digest']]
        check(t==d[k]['steps'] and len(set(ids))==4,'different shutter')
        key = (*ids,sha256(str((a,b,axes)).encode()).hexdigest())
        if key not in cache:
            _,single = exp.adjacent.PRIMARY(ask,None,now)
            fit = vision.evaluate((loaded,a),(arrived,b),now,single['reply'],axes['u'])
            aperture = vision.aperture(axes,a,park,now)
            m = fit['methods']['fixed']['summary']
            origin = m['rows']
            result = dict(images=ids,aperture=aperture,summary=m,optical=None,authority=False)
            if m['complete']:
                idx = np.array(origin)-4
                inner = vision.points(single['reply'])[idx,1]
                current = np.stack((np.array([z['point'] for z in m['nearest']]),inner),axis=1)
                anchors = [vision.points(q)[idx] for q in (a,b)]
                changes = [components(x@B,current@B,origin) for x in anchors]
                check(all(abs(q['spans']['chord']['mm']-m['mm'][j])<=1.e-6 for j,q in enumerate(changes)),
                      'different unmodified distance')
                result['optical'] = changes
            cache[key] = result
        item = cache[key]
        if prior is not None:
            old = prior[k]
            check(item['images']==old['images'] and item['summary']==old['methods']['fixed']
                  and item['aperture']==old['aperture'],'different archived reading')
        out[k] = item
    return out


def predict(cfg):
    hd = exp.hd
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    prior = read(base.OUT/'predictions.json')
    for group in prior.values():
        for seq in group.values():
            for item in seq.values():
                item['methods'] = {k:v['summary'] for k,v in item['fit']['methods'].items()}
    values,cache = {},{}
    with (run.optics(),run.route.development(),
          patch.multiple(hd.io,RGB=(*hd.SHAPE,3),DEPTH=hd.SHAPE,send=hd.source.transmit),
          hd.hold.warm(hd.source.sensor.ADAPTER.v.optical.PY,hd.hold.WORKER) as ask):
        check(hd.hold.WORKER==flow.CALIBRATED,'changed optical channel')
        for g,names in cfg['slots'].items():
            values[g] = {n:observe(g,n,tags,ask,prior.get(g,{}).get(n),cache) for n,tags in names.items()}
            print('images',g,len(cache),flush=True)
    check(cfg==plan(),'changed inputs')
    emit(OUT/'predictions.json',values)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    p = DATA/g
    files = read(p/'lock.json')
    d = read(dual.evidence(p/n,files,'run.json'))
    with np.load(dual.evidence(p/n,files,'support.npz'),allow_pickle=False) as f:
        nodes = f['nodes']
    R,centre = sensor.sensor.validate_camera(read(p/'registration.json')['station'])
    B = basis(d['observations']['arrival']['call']['result'])
    if g in deeper.GROUPS:
        with np.load(deeper.evidence(run.ID,n,'support.npz'),allow_pickle=False) as ref:
            check(np.array_equal(nodes[:353],ref['nodes'][:353]),'unmatched deeper start')
    results = {}
    for k,x in seq.items():
        t,j = d[k]['steps'],d[END]['steps']
        idx = x['summary']['rows']
        samples = nodes[[143,j-1,t-1]]
        coords = (samples[:,idx][:,:,COLUMNS,:]-centre)@R@B
        physical = [components(y,coords[-1],idx) for y in coords[:2]]
        check(t==schedule()[g][n][k] and x['images'][-1]==d[k]['digest'] and t>=j+53,
              'unverified geometry')
        results[k] = dict(images=x['images'],optical=x['optical'],tick=t,physical=physical,
            rows=idx,aperture=x['aperture'],authority=False,geometry=sha256(samples.tobytes()).hexdigest(),
            initial=sha256(nodes[:353].tobytes()).hexdigest(),actual=material.spans(samples[0],samples[2]))
    return results


def validate(c,indices):
    x = np.array(c['per_row'])
    delta = x.sum(1)
    order = np.argsort(delta,kind='stable')
    mid = order[(len(order)-1)//2:len(order)//2+1]
    check(c['rows']==indices and len(indices) in (3,4) and x.shape==(len(indices),3)
          and np.isfinite(x).all() and list(c['spans'])==list(MODES)
          and [indices[i] for i in mid]==c['centre']
          and np.allclose(x[mid].mean(0),c['terms'],rtol=0.,atol=1.e-8)
          and abs(np.median(delta)-c['spans']['chord']['mm'])<1.e-8,'mismatched components')


def summarize(rows):
    groups = schedule()
    check(list(rows)==list(groups),'different cohorts')
    samples = []
    for g,seq in rows.items():
        check(list(seq)==list(groups[g]),'missing history')
        for n,h in seq.items():
            check(list(h)==list(groups[g][n]),'different exposures')
            for k,x in h.items():
                check(x['tick']==groups[g][n][k] and not x['authority'] and len(set(x['images']))==4
                      and len(x['physical'])==2 and (x['optical'] is None or len(x['optical'])==2),
                      'different record')
                for value in x['physical']+(x['optical'] or []):
                    validate(value,x['rows'])
                samples.append((g,x))
    collections = {}
    for label,accept in (('ordinary',(CONTROL,)),('nominal',tuple(deeper.GROUPS)),
                         ('symmetric',(run.ID,)),('reserved',(study.ID,)),('challenge',tuple(PROBES)),
                         ('all',tuple(groups))):
        batch = [v for g,v in samples if g in accept]
        measured = [v for v in batch if v['optical']]
        result = {}
        for mode in MODES:
            ok = [v for v in measured if all(x['spans'][mode]['action']=='in_band' for x in v['optical'])]
            def unsafe(x):
                return any(q['action']!='in_band' for q in x['actual'].values())
            errors = [abs(v['optical'][0]['spans'][mode]['mm']-v['physical'][0]['spans']['chord']['mm'])
                      for v in measured]
            result[mode] = dict(n=len(ok),false=sum(map(unsafe,ok)),
                missed_local=sum(q['physical'][0]['spans']['chord']['action']!='in_band' for q in ok),
                mae=float(np.mean(errors)) if errors else None)
        collections[label] = dict(n=len(batch),unique=len({tuple(x['images']) for x in batch}),
            geometries=len({x['geometry'] for x in batch}),valid=len(measured),methods=result,
            slit=sum(x['aperture']['quiet'] for x in batch))
    return dict(groups=collections,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and read(OUT/'start.json')==cfg
          and not (OUT/'scores.json').exists(),'unverified observations')
    rows = {g:{n:grade(g,n,v) for n,v in group.items()}
            for g,group in read(OUT/'predictions.json').items()}
    report = summarize(rows)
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
