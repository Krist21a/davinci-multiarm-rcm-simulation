"""Establish local enclosing boxes for the exact rigid ECM collision inventory, with no motion."""
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation

import run_phase4_ecm_groups_v2 as previous
from run_phase4_ecm_groups_v2 import ROOT,HOME,DATA,read,sha,check,emit,pilot,scene

ID = 'phase4_ecm_bounds_v1'
OUT = DATA/ID
BASE = HOME/previous.ID
PIN = '105f391b3d6aedc2f9951a32db0a8dd5ba74c115f1f486298e2f3e38e58487b1'
PAD = .0001


def registration():
    inv = previous.verify_inventory()
    edges,_,_ = previous.partition(scene.expected())
    names = sorted({name for pair in edges for name in pair})
    check(len(names)==79 and sha(BASE/'summary.json')==PIN and read(BASE/'summary.json')['physical']
          and sha(BASE/'lock.json')==read(BASE/'summary.json')['lock'],'unverified controller')
    sources = inv['sources'].copy()
    files = [Path(__file__),Path(previous.__file__),BASE/'summary.json',BASE/'lock.json',
             previous.INVENTORY/'summary.json',previous.INVENTORY/'start.json']
    sources.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    return dict(id=ID,sources=sources,scene=sha(scene.SCENE),objects=names,pad_m=PAD,
                design='Stopped copy only. For every shape referenced by the 779 articulated ECM pairs '
                       'check the native oriented box against all mesh vertices, in object coordinates. '
                       'Require a proper rigid transform and at most one micrometre protrusion. '
                       'All later world extents must add a further 0.1 mm per face. No camera, motion, '
                       'new mechanical family or control authority.')


def verify(size,pose,vertices,indices):
    extent,offset = np.asarray(size,float),np.asarray(pose,float)
    points = np.asarray(vertices,float).reshape(-1,3)
    triangles = np.asarray(indices).reshape(-1,3)
    check(extent.shape==(3,) and np.isfinite(extent).all() and (extent>=0.).all()
          and offset.shape==(7,) and np.isfinite(offset).all() and abs(np.linalg.norm(offset[3:])-1.)<1.e-9
          and len(points)>=3 and np.isfinite(points).all() and len(triangles)>0
          and np.issubdtype(triangles.dtype,np.integer) and 0<=triangles.min()<=triangles.max()<len(points),
          'invalid mesh or box')
    basis = Rotation.from_quat(offset[3:]).as_matrix()
    local = (points-offset[:3])@basis
    residual = float((np.abs(local)-extent*.5).max())
    return dict(size=extent.tolist(),pose=offset.tolist(),vertices=len(points),faces=len(triangles),
                max_excess_m=residual,covered=residual<=1.e-6,
                mesh=sha256(points.astype('<f8').tobytes()+triangles.astype('<i8').tobytes()).hexdigest())


def summary(plan,rows):
    check(list(rows)==plan['objects'] and len(rows)==79 and plan['pad_m']==PAD,'missing shape or padding')
    for item in rows.values():
        check(item['covered']==(item['max_excess_m']<=1.e-6) and np.isfinite(item['max_excess_m'])
              and item['vertices']>=3 and item['faces']>0,'bad local evidence')
    return dict(shapes=len(rows),vertices=sum(v['vertices'] for v in rows.values()),
                max_excess_m=max(v['max_excess_m'] for v in rows.values()),
                passed=all(v['covered'] for v in rows.values()),authority=False,qualification=False)


def inspect(args):
    check(args.out.resolve()==args.stage_dir.resolve()==OUT and args.port==24780 and args.workers==1
          and args.host=='127.0.0.1' and scene.SCENE==scene.simtools.ARTICULATED_SCENE,'unexpected scene')
    plan = registration()
    OUT.mkdir(exist_ok=False)
    emit(OUT/'start.json',plan)
    rows = {}
    with scene.optics.lane.dedicated(args.launch_simulator,args.port,OUT/'simulator.log') as proc:
        client,s = scene.simtools.connect(args)
        copy = scene.simtools.load_scene(client,s,args,scene.SCENE,'stopped.ttt')
        check(s.getSimulationState()==s.simulation_stopped and sha(copy)==plan['scene'],'unexpected state')
        by = scene.simtools.aliases(s)
        check(len({by[k] for k in plan['objects']})==79,'aliased shapes')
        for name in plan['objects']:
            h = by[name]
            check(s.getObjectType(h)==s.object_shape_type and s.getObjectAlias(h)==name,'not a shape')
            rows[name] = verify(*s.getShapeBB(h),*s.getShapeMesh(h)[:2])
        check(s.getSimulationState()==s.simulation_stopped,'unexpected movement')
    check(plan==registration() and proc['exited'] and proc['ports_free'],'incomplete inspection')
    emit(OUT/'boxes.json',rows)
    result = dict(summary(plan,rows),start=sha(OUT/'start.json'),boxes=sha(OUT/'boxes.json'),exited=True)
    emit(OUT/'summary.json',result)
    print(result,flush=True)
    print('seal',sha(OUT/'summary.json'),flush=True)


if __name__=='__main__':
    inspect(pilot.parser().parse_args())
