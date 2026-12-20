"""Would the permitted view change clear the current wall for the original post-cut rays?"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_post_section as parent
import phase4_post_view_cone_optics as optic
import phase4_parallax_request as camera
from phase4_post_section import (ROOT,DATA,HOME,read,sha,emit,check,dual,sensor,vision,run,study,
                                 END,PARK,CONTROL,lock,PROBES,schedule)

ID = 'phase4_post_view_cone_v1'
OUT = DATA/ID
PIN = '34ca2660fb1c11207cf40ae8060cb26aded23f08d18834d153e84724411966a3'
KEYS = ('loaded','arrival')
DISTANCES = ('possible','far')


def plan():
    p = parent.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/parent.ID/'summary.json')
          and read(p/'summary.json')['scores']==sha(p/'scores.json')==sha(HOME/parent.ID/'scores.json')
          and read(p/'summary.json')['lock']==sha(p/'lock.json') and read(p/'lock.json')==lock(p)
          and read(p/'start.json')==parent.plan(),'unverified reference cohort')
    paths = [Path(m.__file__) for m in (parent,optic,camera,camera.model,vision.tracking,vision.local,dual,
                                        sensor.sensor)]
    paths += [Path(__file__),ROOT/'config/instruments/rcm_config.json',ROOT/'config/endoscope/ecm_plan.json']
    return dict(id=ID,inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths},parent=PIN,
        slots=schedule(),directions=list(camera.model.grid(1)),far=optic.FAR,authority=False,qualification=False,
        independent_trials=0,design='Evaluate the original outer ray from each supported source row. '
        'Use the observed foreground as a local constant-depth plane, frozen reference depth and a separate '
        '3 mm deeper sensitivity case. Compare the closest observed front cell to a continuous displacement '
        'bound and to all 72 allowed one-step samples including the crop. A hit cannot establish depth or '
        'material identity. Grade after sealing with projected nominal node displacement. No re-render or motion.')


def inputs(g,n):
    p = DATA/g
    f = read(p/'lock.json')
    d = read(dual.evidence(p/n,f,'run.json'))
    a,b = d['hold']['arrival']['reply'],d['cycles']['2']['hold'][END]['reply']['current']
    rows = b['measurement']['rows']
    check(set(rows)<=set(a['measurement']['rows']) and a['measurement']['pair']==b['measurement']['pair']
          ==parent.COLUMNS and d[END]['consumed'],'changed anchors')
    return f,d,[vision.points(q) for q in (a,b)],rows


def observe(g,n,tags,views):
    f,d,anchors,rows = inputs(g,n)
    first = d['observations']['arrival']
    records = {}
    for k,t in tags.items():
        ids = [first['digest'],d[PARK]['digest'],d[END]['digest'],d[k]['digest']]
        check(first['steps']==144 and t==d[k]['steps'] and len(set(ids))==4,'wrong exposure')
        image = dual.image(DATA/g/n,f,k,ids[-1])
        records[k] = dict(optic.measure(image,anchors,rows,views),images=ids,tick=t)
    return records


def predict(cfg):
    views = optic.directions()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    batches = {}
    for g,group in cfg['slots'].items():
        batches[g] = {n:observe(g,n,tags,views) for n,tags in group.items()}
        print('optical',g,flush=True)
    check(cfg==plan(),'changed inputs')
    emit(OUT/'predictions.json',batches)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def grade(g,n,seq):
    f,d,anchors,rows = inputs(g,n)
    p = DATA/g
    ref = read(parent.OUT/'scores.json')[g][n]
    check(f['registration.json']==sha(p/'registration.json'),'changed recording')
    R,t = sensor.sensor.validate_camera(read(p/'registration.json')['station'])
    A,b = camera.model.pose(camera.model.HOME,*camera.calibration())
    check(np.allclose(R,A,rtol=0.,atol=1.e-6) and np.allclose(t,b,rtol=0.,atol=1.e-6),'unexpected view')
    with np.load(dual.evidence(p/n,f,'support.npz'),allow_pickle=False) as data:
        nodes = data['nodes']
    for k,x in seq.items():
        sample = nodes[[143,d[END]['steps']-1,d[k]['steps']-1]]
        digest = sha256(sample.tobytes()).hexdigest()
        check(digest==ref[k]['geometry'] and x['images']==ref[k]['images'] and rows==ref[k]['rows']==x['rows'],
              'different audit case')
        coords = (sample[:,rows,1]-t)@R
        for i,key in enumerate(KEYS):
            xyz = anchors[i][np.array(rows)-4,0]
            uv = optic.project(xyz)
            after = optic.project(xyz+coords[-1]-coords[i])
            for j,r in enumerate(x['anchors'][key]):
                check(np.allclose(r['uv'],uv[j],rtol=0.,atol=1.e-7),'different original ray')
                r['node_motion_px'] = float(np.linalg.norm(after[j]-uv[j]))
        x['geometry'] = digest
    return seq


def validate(r):
    check(r['label'] in ('front','wall','metal','other') and 0.<=r['gap']<=optic.RADIUS
          and r['node_motion_px']>=0. and np.isfinite(r['node_motion_px']),'invalid row')
    for name,d in zip(DISTANCES,(0.,optic.FAR),strict=True):
        e = r[name]
        expected = r['label'] in ('metal','wall') and 0.<r['front']<r['depth']+d
        check((e is not None)==expected,'wrong layer order')
        if e is not None:
            check(0.<=e['maximum']<=e['limit']+1.e-9 and e['excluded']==(r['gap']>e['limit']+1.e-9)
                  and sorted(set(e['hits']))==e['hits'] and set(e['hits'])<=set(range(72)) and
                  (not e['hits'] or r['gap']<=e['maximum']+1.e-9),'unphysical parallax')


def stats(items,name):
    missing = [r for rays in items for r in rays if r['label']!='front']
    resolved = [r for r in missing if r[name] is not None]
    exclusions = [r for r in resolved if r[name]['excluded']]
    def common(rays):
        ids = set(range(72))
        for r in rays:
            if r['label']!='front':
                ids.intersection_update(r[name]['hits'] if r[name] else [])
        return bool(ids)
    return dict(missing=len(missing),unknown=len(missing)-len(resolved),excluded=len(exclusions),
                sampled_hit=sum(bool(r[name]['hits']) for r in resolved),
                motion_above_bound=sum(r['node_motion_px']>r[name]['limit'] for r in resolved),
                clear=sum(all(r['label']=='front' for r in u) for u in items),
                gained=sum(any(r['label']!='front' for r in u) and common(u) for u in items))


def summarize(rows):
    slots = schedule()
    check(list(rows)==list(slots),'missing comparison')
    samples = []
    for g,group in rows.items():
        check(list(group)==list(slots[g]),'missing probe')
        for n,h in group.items():
            check(list(h)==list(slots[g][n]),'missing exposure')
            for k,x in h.items():
                check(x['tick']==slots[g][n][k] and not x['authority'] and len(set(x['images']))==4
                      and list(x['anchors'])==list(KEYS) and len(x['rows']) in (3,4)
                      and x['rows']==sorted(set(x['rows'])) and set(x['rows'])<=set(range(4,8)),'wrong rows')
                for station in x['anchors'].values():
                    check(len(station)==len(x['rows']),'incomplete record')
                    for r in station:
                        validate(r)
                samples.append((g,x))
    result = {}
    for key,names in (('ordinary',(CONTROL,)),('nominal',parent.deeper.GROUPS),('challenge',tuple(PROBES)),
                      ('symmetric',(run.ID,)),('reserved',(study.ID,)),('all',tuple(rows))):
        group = [x for g,x in samples if g in names]
        by_anchor = {}
        for source in (*KEYS,'both'):
            rays = [x['anchors'][source] if source!='both' else sum(x['anchors'].values(),[]) for x in group]
            by_anchor[source] = {name:stats(rays,name) for name in DISTANCES}
        result[key] = dict(n=len(group),unique=len({tuple(x['images']) for x in group}),
                           geometries=len({x['geometry'] for x in group}),sources=by_anchor)
    return dict(groups=result,authority=False,qualification=False,independent_trials=0)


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
