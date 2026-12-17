"""Static PSM1 reseat opportunities on locked interrupted and undisturbed rehearsals."""
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/p) for p in ('tests','task','analysis','vision','learn')]
import run_phase4_relax_probe_v2 as exp
import bilateral_continuous_policy as physical
import bilateral_multipoint_policy as geometry
from run_phase4_relax_probe_v2 import ROOT,HOME,DATA,SLOTS,sha,read,check,emit

ID = 'phase4_left_reserve_v1'
SPEC = ROOT/'config/task'/(ID+'.json')
PIN = 'e41d3865750b0f3605921fe7da36ac503b52c43aafa67c3da12c9df865aa471d'
OUT = DATA/ID
STAGES = ('entry','candidate_0','visual_second_park','final')


def register():
    cfg = read(SPEC)
    start = HOME/exp.ID
    metrics = start/'recovery/summary.json'
    check(sha(SPEC)==PIN and cfg['id']==ID and cfg['source']==exp.ID and cfg['cases']==list(SLOTS)
          and sha(metrics)==cfg['summary'] and read(metrics)['physical']==sha(start/'lock.json')
          and sha(start/'lock.json')==sha(exp.OUT/'lock.json'),'changed trial or design')
    modules = (Path(__file__),Path(physical.__file__),Path(geometry.__file__),Path(geometry.audit.__file__))
    return dict(plan=cfg,physical=sha(start/'lock.json'),
                sources={p.relative_to(ROOT).as_posix():sha(p) for p in modules})


def grid(cfg):
    def axis(lim):
        lo,hi,step = lim
        return np.linspace(lo,hi,round((hi-lo)/step)+1).round(6)
    return [[float(d),float(s)] for d in axis(cfg['depth_grid_mm']) for s in axis(cfg['shift_grid_mm'])
            if np.linalg.norm(np.array([d,s])-cfg['entry_mm'])<=cfg['radius_mm']+1.e-10]


def face(points,normal,mesh,sign):
    """Batched version of the original world-space inner_face. Missing hits are infinite."""
    vertices,indices = mesh
    a,b,c = vertices[indices].transpose(1,0,2)
    e,f = b-a,c-a
    p = np.cross(normal,f)
    det = (e*p).sum(1)
    result = np.full(len(points),np.inf)
    # Only visit triangles whose projected bounding box contains this ray.
    unit = np.eye(3)[np.argmin(abs(normal))]
    x = np.cross(unit,normal)
    axes = np.column_stack((x,np.cross(x,normal)))
    coords = (vertices@axes)[indices]
    lo,hi = coords.min(1)-1.e-10,coords.max(1)+1.e-10
    uv = points@axes
    for start in range(0,len(points),256):
        part = uv[start:start+256,None]
        i,j = np.nonzero((part[:,:,0]>=lo[:,0]) & (part[:,:,0]<=hi[:,0])
                      & (part[:,:,1]>=lo[:,1]) & (part[:,:,1]<=hi[:,1]) & (abs(det)>1.e-16))
        i += start
        s = points[i]-a[j]
        q = np.cross(s,e[j])
        u,v = (s*p[j]).sum(1)/det[j],(q@normal)/det[j]
        hit = (u>=-1.e-9)&(v>=-1.e-9)&(u+v<=1.+1.e-9)
        t = (f[j]*q).sum(1)/det[j]
        np.minimum.at(result,i[hit],sign*t[hit])
    return result


def opportunities(xyz,tcp,meshes,u,v,layer,delta,minimum):
    edge = xyz[:,0]
    points = xyz[:13].reshape(-1,3)
    ids = np.flatnonzero((points@v>=edge[0]@v)&(points@v<=edge[-1]@v))
    ids = ids[geometry.audit.edge_depths(edge,points[ids],u,v)>=minimum]
    rays = points[ids][None,:,:]-.001*(delta@np.stack((u,v)))[:,None,:]
    # Discard rays outside either projected mesh before the triangle calculation.
    local = rays@tcp[:,[0,2]]
    valid = np.ones(rays.shape[:2],bool)
    for vertices,_ in meshes:
        bound = vertices@tcp[:,[0,2]]
        valid &= ((local>=bound.min(0)-1.e-10)&(local<=bound.max(0)+1.e-10)).all(-1)
    i,j = np.nonzero(valid)
    top,bottom = [face(rays[i,j],tcp[:,1],mesh,sign) for mesh,sign in zip(meshes,(1,-1),strict=True)]
    gap = top+bottom
    hit = (gap>0.)&(gap<layer)&(np.minimum(top,bottom)>=-layer/2.)
    out = [{} for _ in delta]
    for k in np.flatnonzero(hit):
        out[i[k]][str(ids[j[k]])] = float(500.*(layer-gap[k]))
    return out


def snapshots(key,pins):
    def source(name):
        path = exp.OUT/key/name
        check(sha(path)==pins[key+'/'+name],'changed physical record')
        return path
    result = read(source('result.json'))
    grip = result['effective_grip']
    check(grip['layer_m']==.000575 and grip['arms']['psm1']==dict(
        depth_mm=3.2,shift_mm=1.4,close_rad=.00975,angle_deg=20),'changed reference grasp')
    layer = grip['layer_m']
    with np.load(source('support.npz'),allow_pickle=False) as z:
        xyz,tcp,u,v = [z[k] for k in ('nodes','tcp','u','v')]
    for stage in STAGES[:-1]:
        with np.load(source('psm1_'+stage+'.npz'),allow_pickle=False) as z:
            pose = z['tcp']
            nodes = z['nodes'].reshape(14,24,3)
            meshes = [(z[k],z[k+'_faces']) for k in geometry.FACES]
            check(np.array_equal(z['u'],u) and np.array_equal(z['v'],v),'changed sheet axes')
        if stage=='entry':
            start = pose
        elif stage=='candidate_0':
            check(np.linalg.norm(pose[:,3]-start[:,3]-.001*(-.25*u+.0625*v))<1.e-5,
                  'wrong reference displacement')
        else:
            check(np.allclose(nodes,xyz[352],rtol=0.,atol=1.e-8) and
                  np.allclose(pose,tcp[352,0],rtol=0.,atol=1.e-8),'unmatched second return')
        yield stage,nodes,pose,meshes,u,v,layer,None
    # The aperture remains locked. Carry the measured jaw vertices to the last observed TCP.
    end = tcp[-1,0]
    moved = [((points-pose[:,3])@pose[:,:3]@end[:,:3].T+end[:,3],indices)
             for points,indices in meshes]
    for i,matrix,faces in ((352,pose,meshes),(-1,end,moved)):
        cs = result['monitor'][i]['contacts']
        geometry.audit.verify(xyz[i].reshape(-1,3),matrix,*faces,cs['psm1'],layer,3)
        deep = physical.supports(xyz[i],cs,u,v,layer)['psm1']
        if i==352:
            original = [n['node'] for n in deep]
    yield 'final',xyz[-1],end,moved,u,v,layer,dict(park=original,final=[n['node'] for n in deep])


def summarize(cfg,rows):
    check(list(rows)==list(SLOTS),'missing trajectory')
    placements = grid(cfg)
    cases = []
    for slot,row in rows.items():
        check(list(row['stages'])==list(STAGES) and row['observed']['park']==[171,195]
              and row['observed']['final']==([171] if slot in SLOTS[1::2] else [171,195]),
              'missing stage or unsupported physical claim')
        for values in row['stages'].values():
            check(len(values)==len(placements) and all(0.<x<.2875 and str(int(k))==k and 0<=int(k)<312
                  for value in values for k,x in value.items()),'wrong contact table')
            cases.append(values)
    candidates = []
    for i,position in enumerate(placements):
        common = set.intersection(*(set(row[i]) for row in cases))
        scores = sorted((min(row[i][k] for row in cases) for k in common),reverse=True)
        candidates.append(dict(position_mm=position,minimum_count=min(len(row[i]) for row in cases),
                               common=sorted(map(int,common)),third_margin_mm=scores[2] if len(scores)>=3 else None))
    eligible = [x for x in candidates if x['third_margin_mm'] is not None]
    def rank(item):
        displacement = np.linalg.norm(np.array(item['position_mm'])-cfg['reference_mm'])
        return len(item['common']),item['third_margin_mm'],-displacement
    return dict(trajectories=len(rows),stages=len(cases),tested=len(placements),eligible=len(eligible),
                reference=candidates[placements.index(cfg['reference_mm'])],
                selected=max(eligible,key=rank,default=None),best_common=max(len(r['common']) for r in candidates),
                measured={k:v['observed'] for k,v in rows.items()},new_grips=0,qualification=False)


def evaluate(plan):
    cfg = plan['plan']
    pins = read(exp.OUT/'lock.json')
    rows = {}
    for key in SLOTS:
        values = {}
        for stage,nodes,pose,meshes,u,v,layer,measured in snapshots(key,pins):
            origin = cfg['entry_mm'] if stage=='entry' else cfg['reference_mm']
            delta = np.asarray(grid(cfg))-origin
            values[stage] = opportunities(nodes,pose,meshes,u,v,layer,delta,cfg['required_depth_mm'])
        rows[key] = dict(stages=values,observed=measured)
    return rows


if __name__=='__main__':
    plan = register()
    check(not OUT.exists(),'existing screen')
    results = evaluate(plan)
    report = summarize(plan['plan'],results)
    check(register()==plan,'changed source')
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    emit(OUT/'candidates.json',results)
    emit(OUT/'summary.json',dict(report,registration=sha(OUT/'start.json'),candidates=sha(OUT/'candidates.json')))
    print(report,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)
