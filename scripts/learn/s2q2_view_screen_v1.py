"""Predeclared optical sightlines at one frozen full-cut training state; no controller or labels."""
from contextlib import contextmanager
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

import s2q2_work_ray_owner_v1 as owner


old=owner.old
v=owner.v
h=owner.hist
NAME='s2q2_view_screen_v1'
OUT=owner.OUT.with_name(NAME)
PROTO=owner.PROTO.with_name(NAME+'.json')
REG,START,DEC,MAN=[OUT/p.name for p in (owner.REG,owner.START,owner.DEC,owner.MAN)]
PIN='8118dc9b357e35058a2080fd00fbd4536d662da15337b2d3692abb1a2cb80032'
EPS=owner.EPS
DIRS=[('X+',1,0),('X-',-1,0),('Y+',0,1),('Y-',0,-1),('X+Y+',1,1),('X+Y-',1,-1),('X-Y+',-1,1),('X-Y-',-1,-1)]
BANKS=[(202,203,227),(204,229,228)]
SRC=[Path(__file__).resolve(),*owner.SRC]
TAPE=OUT/'ray_observations.npz'


def poses(rec):
    a=np.array(rec['before']['camera']).reshape(3,4);R,t=a[:,:3],a[:,3]
    fr=rec['frames'][8];assert (fr['role'],fr['serial'])==('work',8)
    out={'REVIEW':a.tolist(),'WORK':np.column_stack((fr['R'],fr['t'])).tolist()}
    for key,x,y in DIRS:
        lateral=.012*np.array([x,y,0])/np.hypot(x,y)
        b=np.array([0.,0.,.130])-lateral;b/=np.linalg.norm(b)
        axis=np.cross([0,0,1],b);angle=np.arctan2(np.linalg.norm(axis),b[2])
        Q=R@Rotation.from_rotvec(axis*angle/np.linalg.norm(axis)).as_matrix()
        out[key]=np.column_stack((Q,t+R@lateral)).tolist()
    return out


def setup(mode):
    writes=[PROTO,REG] if mode=='plan' else [START,TAPE,DEC,MAN]
    req=[owner.MAN,owner.DEC,owner.PROTO,h.MAN,h.PROTO,h.DEC,owner.RP,PROTO,REG,*writes]
    if mode=='run':req.extend([owner.SCENE,owner.GEO,*[h.folder(349)/(n+'.npz') for n in ('REVIEW','WORK')]])
    v.restrict(v.ROOT,v.EXT,req,writes,[OUT] if mode=='plan' else [])
    m=v.read(v.CHECK(owner.MAN,PIN));om=v.read(v.CHECK(owner.PROTO,m['files'][v.KEY(owner.PROTO)]))
    assert v.read(v.CHECK(owner.DEC,m['files'][v.KEY(owner.DEC)]))['owner']=='ecm_insertion_visual'
    for p in owner.SRC:v.CHECK(p,m['files'][v.KEY(p)])
    prev=v.read(v.CHECK(h.MAN,om['parent']))
    hp=v.read(v.CHECK(h.PROTO,prev['files'][v.KEY(h.PROTO)]));hd=v.read(v.CHECK(h.DEC,prev['files'][v.KEY(h.DEC)]))
    rec=v.read(v.CHECK(owner.RP,om['receipt']))
    assert rec['before']==rec['after'] and rec['before']['held']['closures']==4 and hd['status']=='LIVE_SLAT_NOT_IN_FRONT'
    spec=dict(parent=PIN,source={v.KEY(p):v.sha(p) for p in SRC},scene=om['scene'],geo=om['geo'],receipt=om['receipt'],
        packets=hd['packets'],center=hp['center'],tint=hp['tint'],size=old.slat.optics.SIZE.tolist(),poses=poses(rec),
        order=[r[0] for r in DIRS],banks=BANKS,episode=349,additional_closures=0,
        scope='Offline line-of-sight geometry only. Restore the same full-cut nodes/edges, 53 joints and original main REVIEW camera; no arm reposition, physics, optical classifier, holdout or control action. Only reproduce the original 3 marker flags. No hidden competing geometry. No claim of camera packaging, collision-free access, IK, sensor-valid connectivity, or generalization.',
        candidates='Fixed 12mm radius circle in the native REVIEW camera XY plane; cardinal directions in +/-X then +/-Y order, then diagonals (++,+-,-+,--), no roll relative to minimal rotation aiming at the REVIEW optical axis at 130mm. Exact transforms locked now. Process all; recommend FIRST passing entry in order, never rerank or replace a failed candidate.',
        targets='Full sensor pixel centers within frozen 512x512 crop. Case-specific world-fixed cuboid unchanged. Both material banks are the two row-9 surviving triangles incident to the cut edges at columns 11,12, respectively (zero-based row 8). Sample the half triangle nearest its cut edge: opposite barycentric weight <=0.5. Project all corners with 2-pixel margin. Require independent surface first-hit triangle and full-scene sheet ID with both native and ID depth within 0.05mm. Slat requires isolated support, strict front of bare, matching full-scene object ID, native+ID depth within 0.05mm, full RGB within 2 of fixed tint. Never fill missing pixels.',
        gate='At least 3 pixels in a single 8-connected component for EACH of slat, left and right bank in the SAME slatted scene. Additionally, zero ECM or PSM first-hits in front of projected target depths (including ties within 0.05mm) in bare or slatted scene. Counts include every projected target, not just visible survivors. Report all reasons. Out-of-crop is not eligible. Geometry only, not proof of a tracked connection or effective classifier negative.',
        controls='At archived REVIEW and WORK, reproduce exact isolated slat footprint and original geometric visible mask within bounded patch (archived footprint must be completely contained), full and bare native depths on the isolated footprint within 0.05mm, and live colors on visible slat within 2. REVIEW 30/35, WORK 0/33 plus all 33 bare WORK IDs on the shaft. Control failure censors all candidate outcomes. Re-read original camera and all joints after capture and verify cleanup.')
    if mode=='run':
        assert v.read(v.CHECK(PROTO,v.read(REG)['protocol']))=={**spec,'banks':[list(b) for b in BANKS]}
    return spec,rec


def plan():
    spec,_=setup('plan');assert not OUT.exists() and not PROTO.exists() and old.q.p1.process_check()['ok']
    OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO),parent=PIN))


def coordinates(verts,M,k):
    pc=(verts-M[:,3])@M[:,:3]
    assert np.all(pc[:,2]>0)
    return k[:2]/2-.5-k[2]*pc[:,:2]/pc[:,2,None]


def sheet_target(verts,faces,xy,M,k):
    # All surviving triangles compete at native pixel centers, including same-sheet occluders.
    tris=((verts-M[:,3])@M[:,:3])[faces]
    rays=np.c_[(k[:2]/2-xy-.5)/k[2],np.ones(len(xy))]
    depth=np.full(len(xy),np.inf);nearest=np.full(len(xy),-1);targets=[]
    for i,(a,b,c) in enumerate(tris):
        e=b-a;f=c-a;p=np.cross(rays,f);det=p@e
        inv=np.divide(1.,det,out=np.zeros_like(det),where=np.abs(det)>1e-16)
        u=(p@(-a))*inv;q=np.cross(-a,e);w=(rays@q)*inv;z=(q@f)*inv
        hit=(inv!=0)&(u>=0)&(w>=0)&(u+w<=1)&(z>=.002)&(z<=k[3])
        use=hit&(z<depth);depth[use]=z[use];nearest[use]=i
        face=tuple(faces[i])
        if face in BANKS:
            right=face==BANKS[1];weight=u if right else 1-u-w
            targets.append((int(right),i,np.where(hit&(weight<=.5),z,np.inf)))
    assert len(targets)==2
    return [(zs,nearest==i) for _,i,zs in sorted(targets,key=lambda r:r[0])]


@contextmanager
def slat(s,M,tint):
    obj=s.createPrimitiveShape(s.primitiveshape_cuboid,old.slat.optics.SIZE.tolist(),0)
    try:
        s.setObjectInt32Param(obj,s.shapeintparam_static,1);s.setObjectInt32Param(obj,s.shapeintparam_respondable,0)
        s.setObjectSpecialProperty(obj,s.objectspecialproperty_renderable)
        s.setObjectMatrix(obj,-1,M.ravel().tolist())
        assert np.allclose(owner.matrix(s,obj),M,atol=2e-7,rtol=0)
        assert s.getObjectInt32Param(obj,s.shapeintparam_static)==1 and s.getObjectInt32Param(obj,s.shapeintparam_respondable)==0
        assert s.getObjectSpecialProperty(obj)==s.objectspecialproperty_renderable
        for c in (s.colorcomponent_ambient_diffuse,s.colorcomponent_specular):s.setShapeColor(obj,None,c,[0.,0.,0.])
        s.setShapeColor(obj,None,s.colorcomponent_emission,(np.array(tint)/255.).tolist())
        yield obj
    finally:s.removeObjects([obj])


def ids(rgb):
    return rgb.astype(np.int64)@np.array([1,256,65536])


def largest(mask,xy):
    x,y=xy.T;grid=mask.reshape(int(np.ptp(y))+1,int(np.ptp(x))+1)
    labs,n=label(grid,np.ones((3,3),int))
    return int(np.bincount(labs.ravel())[1:].max()) if n else 0


def classify(a,sheet,obj,arms,tint):
    xy=a['xy'];layer=a['layer'];support=layer<.299
    geom=support&(layer<a['bare'])&(abs(layer-a['full'])<EPS)
    good=geom&(a['fid']==obj)&(abs(layer-a['fid_z'])<=EPS)&(np.max(abs(a['rgb'].astype(int)-tint),axis=1)<=2)
    masks=[good];blocked=np.zeros(len(xy),bool);shaft=np.zeros(len(xy),bool)
    arm_ids=list(arms)
    for tag in ('slat','left','right'):
        z=np.where(support,layer,np.inf) if tag=='slat' else a[tag]
        target=np.isfinite(z)
        for idkey,zk in [('bid','bare'),('fid','full')]:
            near=target&(a[zk]<=z+EPS)
            blocked|=near&np.isin(a[idkey],arm_ids)
            shaft|=near&(a[idkey]==next(i for i in arms if arms[i]=='ecm_insertion_visual'))
        if tag!='slat':
            masks.append(target&a[tag+'_first']&(a['fid']==sheet)&(abs(a['full']-z)<=EPS)&(abs(a['fid_z']-z)<=EPS))
    cc=[largest(mask,xy) for mask in masks]
    reasons=[name for name,n in zip(('slat','left_bank','right_bank'),cc,strict=True) if n<3]
    if blocked.any():reasons.append('instrument_in_front')
    return dict(eligible=not reasons,reasons=reasons,slat_footprint=int(support.sum()),
        visible=[int(m.sum()) for m in masks],largest_components=cc,instrument_pixels=int(blocked.sum()),shaft_pixels=int(shaft.sum()))


def control(name,a,spec,shaft):
    xy=a['xy'];x,y=xy.T;support=a['layer']<.299
    with np.load(v.CHECK(h.folder(349)/(name+'.npz'),spec['packets'][name]),allow_pickle=False) as arc:
        az=arc['layer_z'];alive=az<.299;bare=arc['bare_z'][y,x];full=arc['full_z'][y,x]
        expected=(alive[y,x])&(az[y,x]<bare)&(abs(az[y,x]-full)<EPS)
        actual=support&(a['layer']<a['bare'])&(abs(a['layer']-a['full'])<EPS)
        rgb=a['rgb'][actual];historic=arc['full_rgb'][y[actual],x[actual]]
        err=float(max(np.abs(a['bare'][support]-bare[support]).max(),np.abs(a['full'][support]-full[support]).max())) if support.any() else None
        n=35 if name=='REVIEW' else 33
        ok=bool(int(alive.sum())==int(support.sum())==n and np.array_equal(alive[y,x],support)
            and np.array_equal(expected,actual) and actual.sum()==(30 if name=='REVIEW' else 0) and err<=EPS
            and np.all(abs(rgb.astype(int)-historic)<=2) and (name=='REVIEW' or np.all(a['bid'][support]==shaft)))
    return dict(ok=ok,footprint=int(support.sum()),geometric_visible=int(actual.sum()),max_depth_error_mm=None if err is None else 1000*err)


def screen(spec,rec,info):
    with np.load(v.CHECK(owner.GEO,spec['geo']),allow_pickle=False) as a:nodes,edges=a['nodes'],a['edges']
    for name,val in [('nodes',nodes),('edges',edges)]:assert old.slat.sha_a(val)==rec['before']['held'][name]
    verts=nodes.reshape(-1,3);faces=np.array(old.dual.faces(edges));k=np.asarray(rec['frames'][8]['K'])
    P=np.array(spec['poses']['REVIEW']);R=P[:,:3];C=P[:,3]+R@spec['center'];S=np.column_stack((R,C))
    signs=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    targets=np.vstack((C+(signs*np.array(spec['size'])/2)@R.T,verts[np.unique(BANKS)]))
    tape={};rows={};controls={}
    with old.slat.session.stopped() as (s,_):
        s.loadScene(str(v.CHECK(owner.SCENE,spec['scene'])))
        base=owner.restore(s,rec,nodes,edges,info);by=owner.aliases(s);sheet=by['frozen_ep349_sheet']
        arms={hh:n for n,hh in by.items() if n.startswith(('ecm_','psm1_','psm2_','psm3_')) and s.getObjectType(hh)==s.object_shape_type}
        info.update(sheet=sheet,arms={str(i):n for i,n in arms.items()})
        for keys in (['REVIEW','WORK'],spec['order']):
            data={}
            for key in keys:
                M=np.array(spec['poses'][key]);uv=coordinates(targets,M,k)
                x0,y0=np.floor(uv.min(0)).astype(int)-2;x1,y1=np.ceil(uv.max(0)).astype(int)+2
                if x0<384 or x1>=896 or y0<224 or y1>=736:
                    assert key not in ('REVIEW','WORK');rows[key]=dict(eligible=False,reasons=['out_of_crop']);continue
                yy,xx=np.mgrid[y0:y1+1,x0:x1+1];xy=np.c_[xx.ravel(),yy.ravel()]
                with owner.cam.probe(s,base,M[:,:3],M[:,3],xy) as sample:
                    _,bare=sample(0);code,bz=sample(2)
                (left,firstl),(right,firstr)=sheet_target(verts,faces,xy,M,k)
                data[key]=dict(xy=xy,bare=bare,bid=ids(code),bid_z=bz,left=left,left_first=firstl,right=right,right_first=firstr)
            with slat(s,S,spec['tint']) as obj:
                for key,a in data.items():
                    M=np.array(spec['poses'][key])
                    with owner.cam.probe(s,base,M[:,:3],M[:,3],a['xy']) as sample:
                        rgb,full=sample(0);code,fz=sample(2);_,layer=sample(0,obj)
                    a.update(rgb=rgb,full=full,fid=ids(code),fid_z=fz,layer=layer,obj=np.array(obj))
                    if key in ('REVIEW','WORK'):controls[key]=control(key,a,spec,by['ecm_insertion_visual'])
                    rows[key]=classify(a,sheet,obj,arms,np.array(spec['tint']))
                    tape.update({key+'_'+n:val for n,val in a.items()})
            if keys==['REVIEW','WORK']:
                info['controls']=controls
                if not all(r['ok'] for r in controls.values()):break
        assert s.getSimulationState()==s.simulation_stopped and s.getSimulationTime()==0
        assert np.array_equal(owner.matrix(s,base),P)
        assert max(abs(s.getJointPosition(by[n])-q) for n,q in zip(info['joints'],rec['before']['held']['joints'],strict=True))<=1e-7
    with TAPE.open('xb') as stream:np.savez_compressed(stream,**tape)
    info.update(rows=rows,tape=v.sha(TAPE))


def run():
    spec,rec=setup('run');assert old.q.p1.process_check()['ok'];v.put(START,dict(protocol=v.sha(PROTO)))
    info={};error=None
    try:screen(spec,rec,info)
    except Exception:error=traceback.format_exc()
    clean=old.q.p1.process_check()
    ok=bool(not error and clean['ok'] and all(info.get('controls',{}).get(n,{}).get('ok') for n in ('REVIEW','WORK'))
            and all(n in info.get('rows',{}) for n in spec['order']))
    passed=[n for n in spec['order'] if info['rows'][n]['eligible']] if ok else []
    status='VIEW_SCREEN_HARD_STOP' if not ok else 'VIEW_SCREEN_CANDIDATES' if passed else 'VIEW_SCREEN_NONE_AT_FIXED_OFFSETS'
    v.put(DEC,dict(status=status,passed=passed if ok else None,selected=passed[0] if passed else None,
        planned=8,eligible=len(passed) if ok else None,evidence=info,error=error,cleanup=clean,protocol=v.sha(PROTO),
        start=v.sha(START),episodes=0,closures=0,online_actions=0,holdout_access=False))
    files=[*SRC,PROTO,REG,START,DEC]+([TAPE] if TAPE.is_file() else [])
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in files}))
    print(status,passed,info.get('controls'),info.get('rows'),error,v.sha(MAN))


if __name__=='__main__':{'plan':plan,'run':run}[sys.argv[1]]()
