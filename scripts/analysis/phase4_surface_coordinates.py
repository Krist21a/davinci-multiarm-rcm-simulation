"""Post hoc material-coordinate audit. No imports by the controller or optical channel."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('task','analysis','tests','vision','learn','build')]
import phase4_across_cut_rows as source
import phase4_wide_foreground as skin
from phase4_across_cut_rows import (run,ROOT,HOME,DATA,read,sha,emit,check,lock,SLOTS,evidence,
                                    END,PARK,APPROACH,TICKS,SCHEDULE)

ID = 'phase4_surface_coordinates_v1'
OUT = DATA/ID
PIN = '9e727b784cc5f21c778040979a73d5e1c9e97595131ee633462bfd8ef6f022b3'
SCORES = '30cf54e658b2d4f7c0160680b36c94252037b33429808c5e3882aaa21aae2f19'
COLUMNS = (1,14)


def plan():
    p = source.OUT
    check(sha(p/'summary.json')==PIN==sha(HOME/source.ID/'summary.json') and
          read(p/'start.json')==source.plan() and lock(p)==read(p/'lock.json') and
          read(p/'summary.json')['lock']==sha(p/'lock.json'),'changed optical inputs')
    files = [Path(__file__),*(Path(m.__file__) for m in (skin,skin.surface,source,run.history.rays))]
    return dict(id=ID,parent=PIN,scores=SCORES,slots=SCHEDULE,authority=False,qualification=False,
        independent_trials=0,inputs={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        design='Retrospective diagnostic after viewing the nominal node and nearest node discrepancy. '
        'Lock the unmodified two endpoint coordinates from third arrival, park and all available '
        'fourth approaches. Then intersect each direction with the corresponding reconstructed '
        'two-sided contact skin, compare first sheet depth with independent raster interpolation, '
        'carry barycentric weights only on surviving triangles, and report actual point displacement '
        'separately from the change of the sampled material site and the nominal node. Do not assume '
        'the nearest node is the feature. No metal occlusion inference or control authority.')


def predict(cfg):
    p = run.OUT
    files = read(p/'lock.json')
    chain = read(p/'chain/predictions.json')
    rows = {}
    for n,count in SCHEDULE.items():
        d = read(evidence(p/n,files,'run.json'))
        seq = rows[n] = {}
        if not count:
            check(not any(k in d for k in APPROACH),'unexpected continuation')
            continue
        cycles = chain[n]['cycles']
        for k in (END,PARK,*APPROACH[:count]):
            v = cycles['2' if k in (END,PARK) else '3']['hold'][k]
            here = v['reply']['current'] if k in (END,PARK) else v['history_check']['result']['current']
            m = here['measurement']
            xyz = run.history.rays.points(here)[np.asarray(m['rows'])-4]
            length = np.linalg.norm(xyz[:,0]-xyz[:,1],axis=1)
            check(m['pair']==list(COLUMNS) and m['rows']==[5,6,7] and (xyz[:,:,2]>0.).all()
                  and np.allclose(1000.*length,m['cur_mm'],atol=1.e-9,rtol=0.),'changed exposed points')
            seq[k] = dict(tick=d[k]['steps'],image=d[k]['digest'],xyz=xyz.tolist(),rows=m['rows'])
    check(cfg==plan(),'different points')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',cfg)
    emit(OUT/'predictions.json',rows)
    emit(OUT/'lock.json',lock(OUT))
    print('seal',sha(OUT/'lock.json'),flush=True)


def intersection(camera,faces,point):
    """Camera ray to nearest sheet triangle. Barycentrics are in space, not in the image."""
    check(np.isfinite(camera).all() and camera[:,2].min()>0. and point[2]>0.,'invalid camera')
    p = np.asarray(point)
    a,b,c = camera[faces].transpose(1,0,2)
    ray = p/p[2]
    e,f = b-a,c-a
    h = np.cross(ray,f)
    det = (e*h).sum(1)
    q = np.cross(-a,e)
    with np.errstate(divide='ignore',invalid='ignore'):
        u = -(a*h).sum(1)/det
        v = (q@ray)/det
        z = (f*q).sum(1)/det
    w = np.column_stack([1.-u-v,u,v])
    ids = np.flatnonzero((abs(det)>1.e-14)&(w>=-1.e-9).all(1)&(z>0.))
    if not len(ids):
        return None
    j = ids[np.argmin(z[ids])]
    indices = faces[j]
    xyz = w[j]@camera[indices]
    check(np.allclose(xyz,ray*z[j],atol=1.e-10,rtol=0.),'invalid barycentric intersection')
    nodes = indices%skin.N
    grid = w[j]@np.column_stack([nodes//24,nodes%24])
    kind = 'positive' if (indices<skin.N).all() else 'negative' if (indices>=skin.N).all() else 'wall'
    return dict(face=indices.tolist(),weights=w[j].tolist(),skin_mm=float(xyz[2]*1000.),
                layer=kind,grid=grid.tolist(),depth_gap_mm=float((p[2]-xyz[2])*1000.))


def coordinates(camera,faces,x):
    sites = np.asarray(x['xyz']).reshape(-1,3)
    test = skin.cast(camera,faces,255.5-skin.window.FOCAL*sites[:,:2]/sites[:,2,None])
    records = []
    for p,(kind,mm) in zip(sites,test,strict=True):
        hit = intersection(camera,faces,p)
        check((hit is None and kind=='miss') or (hit and hit['layer']==kind and
              abs(hit['skin_mm']-mm)<1.e-6),'independent surface disagreement')
        records.append(hit)
    return records


def displacement(earlier,current,reference,present,faces,nominal):
    """Measure motion at the original surface coordinates and residual sampling displacement."""
    record = dict(nominal_mm=float(1000.*np.linalg.norm(nominal)))
    if earlier is None or current is None or tuple(earlier['face']) not in faces:
        return record
    a = np.array(earlier['weights'])
    origin = a@reference[earlier['face']]
    transported = a@present[earlier['face']]
    observed = np.array(current['weights'])@present[current['face']]
    return dict(record,material_mm=float(1000.*np.linalg.norm(transported-origin)),
                selection_mm=float(1000.*np.linalg.norm(observed-transported)),
                grid_change=(np.array(current['grid'])-earlier['grid']).tolist())


def grade(rows):
    p = run.OUT
    files = read(p/'lock.json')
    q = p/'recovery'
    check(sha(q/'summary.json')==SCORES and sha(q/'scores.json')==read(q/'summary.json')['scores'],
          'unsealed physical comparison')
    scores = read(q/'scores.json')
    station = read(p/'registration.json')['station']
    R,t = [np.array(station[k]) for k in ('cam_R','cam_t')]
    check(np.allclose(R.T@R,np.eye(3),rtol=0.,atol=1.e-7),'invalid station')
    for n,seq in rows.items():
        if not seq:
            continue
        folder = p/n
        d = read(evidence(folder,files,'run.json'))
        r = read(evidence(folder,files,'result.json'))
        with np.load(evidence(folder,files,'support.npz'),allow_pickle=False) as f:
            nodes,tcp,u,v = (f[k] for k in ('nodes','tcp','u','v'))
        damage = scores[n]['damage']
        check(damage['exact'] and damage['lost']==14 and [h['target'] for h in damage['events']]==[3,5,7]
              and all(h['passed'] and h['exact'] for h in damage['events']) and
              all(np.allclose(d[k]['returned'][j],station[j],rtol=0.,atol=1.e-7)
                  for k in ('third','fourth') for j in station),'incorrect station or topology')
        surfaces = {}
        for k,x in seq.items():
            idx = x['tick']-1
            check(d[k]['digest']==x['image'] and x['tick']==d[k]['steps'] and
                  x['tick']==({END:534,PARK:588,**dict(zip(APPROACH,TICKS,strict=True))}[k]),'wrong frame')
            closed = 5 if k==END else 7
            lost = [[24*i+11,24*i+11+j] for i in range(closed) for j in (1,25)]
            faces,_ = skin.topology(lost)
            verts = skin.vertices(nodes[idx],[u,v],r['effective_grip']['layer_m'],r['monitor'][idx]['contacts'],tcp[idx])
            surfaces[k] = verts
            x['hits'] = coordinates((verts-t)@R,faces,x)
            present = set(map(tuple,faces))
            x['changes'] = {}
            for j in (END,PARK):
                if j==k or j not in surfaces:
                    continue
                old = seq[j]
                travel = (nodes[idx]-nodes[old['tick']-1])[x['rows']][:,COLUMNS].reshape(-1,3)
                x['changes'][j] = [displacement(a,b,surfaces[j],verts,present,delta)
                        for a,b,delta in zip(old['hits'],x['hits'],travel,strict=True)]
    return rows


def summarize(rows):
    check(list(rows)==list(SCHEDULE),'dropped history')
    groups = {k:[] for k in ('cross_cut','after_park')}
    count = hits = 0
    for n,seq in rows.items():
        size = SCHEDULE[n]
        check(list(seq)==(list((END,PARK,*APPROACH[:size])) if size else []),'missing images')
        for k,x in seq.items():
            check(len(x['hits'])==6,'lost points')
            count += 6
            hits += sum(bool(h) for h in x['hits'])
            if k==PARK:
                groups['cross_cut'].extend(x['changes'][END])
            elif k in APPROACH:
                groups['after_park'].extend(x['changes'][PARK])
    stats = {}
    for g,items in groups.items():
        stats[g] = {}
        for i,side in enumerate(('outer','inner')):
            part = items[i::2]
            values = [v for v in part if 'material_mm' in v]
            rec = stats[g][side] = dict(points=len(part),comparable=len(values))
            for key in ('nominal_mm','material_mm','selection_mm'):
                a = [v[key] for v in values]
                rec[key] = dict(median=float(np.median(a)),peak=max(a)) if a else None
    return dict(groups=stats,count=count,hits=hits,authority=False,qualification=False,independent_trials=0)


def score(cfg,pin):
    check(pin==sha(OUT/'lock.json') and lock(OUT)==read(OUT/'lock.json') and
          read(OUT/'start.json')==cfg and not (OUT/'scores.json').exists(),'unsealed or repeated')
    rows = grade(read(OUT/'predictions.json'))
    s = summarize(rows)
    check(cfg==plan() and lock(OUT)==read(OUT/'lock.json'),'changed source')
    emit(OUT/'scores.json',rows)
    emit(OUT/'summary.json',dict(s,lock=pin,scores=sha(OUT/'scores.json')))
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    cfg = plan()
    if sys.argv[1:]==['--predict']:
        predict(cfg)
    else:
        check(len(sys.argv)==3 and sys.argv[1]=='--score','expected prediction seal')
        score(cfg,sys.argv[2])
