"""Offline attribution of the 33 occluded ep349 WORK rays. Never a reader or control input."""
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

import s2q2_live_slat_witness_v1 as hist
import s2q2_stopped_id_camera_v1 as cam
from simtools import aliases


v=hist.v
old=hist.old
NAME='s2q2_work_ray_owner_v1'
OUT=hist.OUT.with_name(NAME)
PROTO=hist.PROTO.with_name(NAME+'.json')
REG,START,DEC,MAN=[OUT/p.name for p in (hist.REG,hist.START,hist.DEC,hist.MAN)]
PIN='a7308763814bace391f6fd2f9ecfef24bebf216b77fb68e0eb4121bea64021c9'
SCENE=hist.folder(349)/'scratch/cut_task.ttt'
GEO=hist.stopped.GEO
RP=hist.folder(349)/'receipt.json'
PACK=hist.folder(349)/'WORK.npz'
RCM=old.ac.lane.frozen.META[0]
EPS=.00005
SRC=[Path(__file__).resolve(),Path(cam.__file__),Path(hist.__file__),Path(old.dual.render.__file__),
     Path(old.ac.lane.u.Stage.start.__code__.co_filename),Path(old.slat.session.__file__)]


def setup(mode):
    outputs=[PROTO,REG] if mode=='plan' else [START,DEC,MAN]
    v.restrict(v.ROOT,v.EXT,[hist.MAN,hist.DEC,REG,PROTO,RCM,*outputs,
        *([SCENE,GEO,RP,PACK] if mode=='run' else [])],outputs,[OUT] if mode=='plan' else [])
    m=v.read(v.CHECK(hist.MAN,PIN));parent=v.read(v.CHECK(hist.DEC,m['files'][v.KEY(hist.DEC)]))
    assert parent['status']=='LIVE_SLAT_NOT_IN_FRONT' and parent['first_failed_view']=='WORK' and parent['integrity']
    pixels=parent['rows']['WORK']['pixels']
    xy=[(r['x'],r['y']) for r in pixels];assert len(set(xy))==len(xy)==33 and all(not r['front'] for r in pixels)
    spec=dict(parent=PIN,source={v.KEY(p):v.sha(p) for p in SRC},scene=hist.x.pre.SCENE_PIN,
        geo=hist.stopped.GEOPIN,receipt=parent['receipt'],packet=parent['packets']['WORK'],rcm=v.sha(RCM),rays=xy,
        scope='Scorer-only offline metrology on the 33 fixed isolated-slat WORK rays of training ep349. Stopped pristine scene copy, no step, controller initialization, closure or new episode. No slat in reconstruction: compare unobstructed (by the slat) historical bare WORK depth. No masks changed except reproducing the three historical diagnostic marker exclusions. No optical classifier, holdout or new evaluation.',
        restore='Recover all 53 physical joint positions in original sorted arm-prefixed alias order; max error <=1e-7. Rebuild only the frozen sheet from checked nodes/edges using original surviving triangles. Verify unchanged recorded camera world matrix to 2e-7, shared shutter intrinsics and terminal identity. Restore original hidden TCP marker flags. No pose fitting to depth. Fail closed on mismatch.',
        resolve='At original WORK pose sample whole-scene default and object-handle-coded raster, and depth. Require every native depth in fixed target bounding box plus 2px border to match archived bare WORK within 0.05mm (RGB descriptive only). Compare archived 33 rays with full normal, full ID, isolated normal/ID and independent nearest double-sided ray/triangle intersection in near/far range. All depth differences to live <=0.05mm per attributed ray. Resolve handle bytes little-endian, verify isolated ID matches actual handle and full-scene ID. Scan every renderable shape whose oriented bounding box intersects any near-to-live+0.05mm ray segment; no other isolated shape may have a front depth <= live+0.05mm on an attributed ray. Any unmatched or ambiguous ray UNKNOWN. Single-owner conclusion only for all 33 same unique owner; absence or mixed owners reported separately. No evidence about underlying cut state.')
    if mode=='run':
        pr=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert {**spec,'rays':[list(p) for p in xy]}==pr
    return spec,parent


def plan():
    spec,_=setup('plan')
    assert not OUT.exists() and not PROTO.exists() and old.q.p1.process_check()['ok']
    OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO),parent=PIN))


def matrix(s,h):
    return np.asarray(s.getObjectMatrix(h,-1)).reshape(3,4)


def near_box(size,pose,m,origin,world_dir,lo,hi):
    # A conservative broad phase: disjoint component intervals cannot contain a hit.
    center=m[:,:3]@pose[:3]+m[:,3]
    basis=m[:,:3]@Rotation.from_quat(pose[3:]).as_matrix()
    o=(origin-center)@basis;direction=world_dir@basis
    a=o+lo*direction;b=o+hi[:,None]*direction
    half=np.asarray(size)*.5+1e-6
    return bool(np.any(np.all((np.minimum(a,b)<=half)&(np.maximum(a,b)>=-half),axis=1)))


def intersect(tris,rays,near,far):
    a=tris[:,0];e=tris[:,1]-a;f=tris[:,2]-a
    q=np.cross(-a,e);num=np.einsum('ij,ij->i',f,q);out=[]
    for d in rays:
        p=np.cross(d,f);det=np.einsum('ij,ij->i',e,p);ok=np.abs(det)>1e-16
        inv=np.divide(1.,det,out=np.zeros_like(det),where=ok)
        u=np.einsum('ij,ij->i',-a,p)*inv;b=(q@d)*inv;z=num*inv
        ok&=(u>=-1e-9)&(b>=-1e-9)&(u+b<=1+1e-9)&(z>=near)&(z<=far)
        out.append(float(z[ok].min()) if ok.any() else np.inf)
    return np.array(out)


def restore(s,rec,nodes,edges,info):
    by=aliases(s)
    names=sorted(n for n,h in by.items() if n.startswith(('psm1_','psm2_','psm3_','ecm_')) and s.getObjectType(h)==s.object_joint_type)
    q=rec['before']['held']['joints'];assert len(names)==len(q)==53
    for n,val in zip(names,q,strict=True):s.setJointPosition(by[n],val)
    delta=max(abs(s.getJointPosition(by[n])-val) for n,val in zip(names,q,strict=True))
    base=by['EndoscopeCamera'];ref=np.array(rec['before']['camera']).reshape(3,4)
    info.update(joints=names,max_joint_error=delta,max_camera_matrix_error=float(np.abs(matrix(s,base)-ref).max()))
    assert delta<=1e-7 and info['max_camera_matrix_error']<=2e-7,'terminal kinematics not reproduced'
    for arm,props in rec['frames'][8]['hidden'].items():
        h=by[arm+'_tool_tip_visual'];before=old.ac.lane.u.optics(s,h)
        assert before[0]&~s.objectspecialproperty_renderable==props[0] and props[1]==0 and before[2:]==props[2:]
        s.setObjectInt32Param(h,s.objintparam_visibility_layer,0);s.setObjectSpecialProperty(h,props[0])
        assert old.ac.lane.u.optics(s,h)==props
    sheet=old.dual.render.mesh(s,nodes,old.dual.faces(edges));s.setObjectAlias(sheet,'frozen_ep349_sheet')
    return base


def measure(spec,parent,info):
    rec=v.read(v.CHECK(RP,spec['receipt']))
    assert rec['before']==rec['after'] and rec['before']['held']['closures']==4 and rec['gate_site']
    with np.load(v.CHECK(GEO,spec['geo']),allow_pickle=False) as g:nodes,edges=g['nodes'],g['edges']
    for key,a in [('nodes',nodes),('edges',edges)]:assert old.slat.sha_a(a)==rec['before']['held'][key]
    fr=rec['frames'][8];assert fr['serial']==8 and fr['role']=='work'
    R,t,k=map(np.array,(fr['R'],fr['t'],fr['K']))
    xy=np.array(spec['rays']);x0,y0=xy.min(0)-2;x1,y1=xy.max(0)+2
    yy,xx=np.mgrid[y0:y1+1,x0:x1+1];patch=np.column_stack((xx.ravel(),yy.ravel()))
    idx=(xy[:,1]-y0)*(x1-x0+1)+xy[:,0]-x0
    with np.load(v.CHECK(PACK,spec['packet']),allow_pickle=False) as z:
        uv=np.argwhere(z['layer_z']<.299)[:,::-1];assert np.array_equal(uv,xy)
        px,py=patch.T;live=z['bare_z'][py,px];color=z['bare_rgb'][py,px]
    target=live[idx];assert np.array_equal(target,[p['bare_z'] for p in parent['rows']['WORK']['pixels']])
    rcam=np.c_[(k[:2]*.5-xy-.5)/k[2],np.ones(len(xy))];world=rcam@R.T
    rcm=v.read(v.CHECK(RCM,spec['rcm']));roles={r['tool_shape']:r['arm'] for r in rcm}
    with old.slat.session.stopped() as (s,_):
        s.loadScene(str(v.CHECK(SCENE,spec['scene'])));base=restore(s,rec,nodes,edges,info)
        near=s.getObjectFloatParam(base,s.visionfloatparam_near_clipping);far=s.getObjectFloatParam(base,s.visionfloatparam_far_clipping)
        f=.5*k[0]/np.tan(.5*s.getObjectFloatParam(base,s.visionfloatparam_perspective_angle))
        assert abs(f-k[2])<1e-3 and abs(far-k[3])<1e-6 and 0<near<target.min()
        handles=s.getObjectsInTree(s.handle_scene,s.object_shape_type,0)
        with cam.probe(s,base,R,t,patch) as sample:
            rgb,z=sample(0);codes,zc=sample(2)
            live_err=np.abs(z-live);patch_ok=bool(np.all(live_err<=EPS))
            ids=codes[idx].astype(np.int64)@np.array([1,256,65536])
            info.update(patch=list(map(int,(x0,y0,x1,y1))),patch_n=len(patch),patch_max_depth_error_mm=float(live_err.max()*1000),
                patch_depth_ok=patch_ok,patch_equal_rgb=int(np.all(rgb==color,axis=1).sum()),shape_count=len(handles),candidates=[])
            competitors=[[] for _ in xy];data={};eligible=0
            for h in handles:
                if not s.getObjectSpecialProperty(h)&s.objectspecialproperty_renderable:continue
                eligible+=1;m=matrix(s,h);size,pose=s.getShapeBB(h)
                if not near_box(size,pose,m,t,world,near,target.astype(float)+EPS):continue
                alias=s.getObjectAlias(h);info['candidates'].append(alias)
                _,iso=sample(0,h);iso=iso[idx]
                for i in np.flatnonzero(iso<=target+EPS):competitors[i].append(h)
                if h not in ids:continue
                code,iz=sample(2,h);ident=code[idx].astype(np.int64)@np.array([1,256,65536])
                points,faces=s.getShapeMesh(h)[:2];points=np.array(points).reshape(-1,3)@m[:,:3].T+m[:,3]
                tri=((points-t)@R)[np.asarray(faces).reshape(-1,3)]
                geom=intersect(tri,rcam,near,far)
                data[h]=(alias,iso,ident,iz[idx],geom)
            info.update(renderable_shapes=eligible,identified_objects={})
            for h,(alias,*_) in data.items():
                chain=[];a=h
                while a!=-1:chain.append(s.getObjectAlias(a));a=s.getObjectParent(a)
                info['identified_objects'][str(h)]=dict(alias=alias,path=s.getObjectAlias(h,2),ancestry=chain,tool_shape_arm=roles.get(alias))
            rows=[]
            for i,(x,y) in enumerate(xy):
                h=int(ids[i]);entry=dict(x=int(x),y=int(y),historical_m=float(target[i]),normal_m=float(z[idx[i]]),
                    id_depth_m=float(zc[idx[i]]),renderer_id=h,competitors=[s.getObjectAlias(a) for a in competitors[i]],owner=None)
                if h in data:
                    alias,iso,isolated_ids,isolated_id_z,geom=data[h]
                    entry.update(isolated_m=float(iso[i]),mesh_m=float(geom[i]) if np.isfinite(geom[i]) else None)
                    zz=np.array([z[idx[i]],zc[idx[i]],iso[i],isolated_id_z[i],geom[i]])
                    if patch_ok and competitors[i]==[h] and isolated_ids[i]==h and np.all(np.abs(zz-target[i])<=EPS):
                        entry['owner']=alias
                rows.append(entry)
            info['rows']=rows
        assert s.getSimulationState()==s.simulation_stopped and s.getSimulationTime()==0


def run():
    spec,parent=setup('run');v.put(START,dict(protocol=v.sha(PROTO),parent=PIN))
    info={};error=None
    try:measure(spec,parent,info)
    except Exception:error=traceback.format_exc()
    clean=old.q.p1.process_check()
    rows=info.get('rows',[]);owners=[r['owner'] for r in rows if r['owner'] is not None]
    status=('RAY_OWNER_HARD_STOP' if error or not clean['ok'] else 'RAY_OWNER_INCONCLUSIVE' if len(owners)!=33 else
            'RAY_OWNER_SINGLE' if len(set(owners))==1 else 'RAY_OWNER_MIXED')
    v.put(DEC,dict(status=status,owner=owners[0] if status=='RAY_OWNER_SINGLE' else None,attributed=len(owners),planned=33,
        evidence=info,error=error,cleanup=clean,protocol=v.sha(PROTO),start=v.sha(START),episodes=0,closures=0,
        holdout_access=False,online_actions=0))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,DEC]}))
    print(status,len(owners),sorted(set(owners)),error,v.sha(MAN))


if __name__=='__main__':{'plan':plan,'run':run}[sys.argv[1]]()
