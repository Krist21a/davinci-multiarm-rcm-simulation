"""Stopped rendering metrology only: separate missing coverage, color drift and depth ties."""
from pathlib import Path
import sys
import traceback

import numpy as np

import s2q2_direct_view_v1_1 as x


old=x.old
v=x.v
NAME='s2q2_slat_witness_preflight_v1'
OUT=x.OUT.with_name(NAME)
PROTO=x.PROTO.with_name(NAME+'.json')
REG=OUT/'registration.json'
START=OUT/'started.json'
DEC=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
PIN='247445ffe021583b3c862b7e9bc48eb2caed7ba8532f4c8a6b4f217b0f9216dd'
SCENE=x.folder(349)/'scratch/cut_task.ttt'
GEO=old.q.STORE/'ep349/scorer/edges_009.npz'
GEOPIN='8608874d9b510175f4462134c45ab3cee9cd17d8c564a9f15131a712aaae8536'
SRC=[Path(__file__).resolve(),Path(old.camera.__file__),Path(old.dual.render.__file__),Path(old.slat.session.__file__)]


def setup(mode):
    writes=[OUT,REG,PROTO] if mode=='plan' else [START,DEC,MAN]
    v.restrict(v.ROOT,v.EXT,[x.MAN,x.DEC,old.dual.CAP,old.dual.MAN,old.slat.BASE,old.slat.LAYERS,old.slat.MAN,
        GEO,SCENE,PROTO,REG,*writes],writes,[OUT] if mode=='plan' else [])
    prior=v.read(v.CHECK(x.MAN,PIN))
    assert v.read(v.CHECK(x.DEC,prior['files'][v.KEY(x.DEC)]))['status']=='DIRECT_REPLAY_HARD_STOP'
    ma=v.read(v.CHECK(old.dual.MAN,old.PIN))
    cap=next(r for r in v.read(v.CHECK(old.dual.CAP,ma['files'][v.KEY(old.dual.CAP)]))['rows'] if r['ep']==349)
    sm=v.read(v.CHECK(old.slat.MAN,old.dual.PIN))
    base=next(r for r in v.read(v.CHECK(old.slat.BASE,sm['files'][v.KEY(old.slat.BASE)]))['controls'] if r['ep']==349)
    layer=v.read(v.CHECK(old.slat.LAYERS,sm['files'][v.KEY(old.slat.LAYERS)]))['rows'][23]
    assert layer['job']['ep']==349 and cap['pose1']['serial']==9 and cap['pose2']['serial']==8
    if mode!='plan':
        pr=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert pr['parent']==PIN and pr['sources']=={v.KEY(p):v.sha(p) for p in SRC}
    return cap,np.array(base['tint']),np.array(layer['center'])


def plan():
    setup('plan');assert not OUT.exists() and not PROTO.exists();OUT.mkdir()
    v.put(PROTO,dict(parent=PIN,sources={v.KEY(p):v.sha(p) for p in SRC},scoring_geometry_sha256=GEOPIN,scene_sha256=x.pre.SCENE_PIN,
        scope='Stopped replica ONLY: original camera optics, identical saved terminal-mesh vertices/faces and central slat world pose, full scene with stock (not replayed) non-sheet geometry. No home, grasp, physics, closure, training/eval runner or reread optical outcomes. Single two-view mechanical diagnostic, no threshold selection or claim of identical live failure. Report exact old visible count separately from max RGB error to registered tint, isolated RGB, bare-to-full RGB/depth change, and mismatching coordinates/depths. A stopped counterexample explains the check there only. Keep all outcomes; never relax actual gate.'))
    v.put(REG,dict(protocol=v.sha(PROTO),parent=PIN))


def run():
    cap,tint,center=setup('run');rows=[];error=None
    v.CHECK(SCENE,x.pre.SCENE_PIN)
    with np.load(v.CHECK(GEO,GEOPIN),allow_pickle=False) as z:N,E=z['nodes'],z['edges']
    assert old.slat.sha_a(N)==cap['frozen_nodes'] and old.slat.sha_a(E)==cap['frozen_edges']
    v.put(START,dict(protocol=v.sha(PROTO)))
    try:
        with old.slat.session.stopped() as (s,_):
            s.loadScene(str(SCENE));stamp=s.getSimulationTime()
            assert s.getSimulationState()==s.simulation_stopped
            sheet=old.dual.render.mesh(s,N,old.dual.faces(E))
            for c in (s.colorcomponent_ambient_diffuse,s.colorcomponent_specular):s.setShapeColor(sheet,None,c,[0.,0.,0.])
            s.setShapeColor(sheet,None,s.colorcomponent_emission,[.86,.42,.48])
            ref=s.getObject('/EndoscopeCamera')
            views=[(np.array(cap[key]['R']),np.array(cap[key]['t'])) for key in ('pose1','pose2')]
            with old.camera.passive(s,ref) as snap:
                bare=[snap(R,t) for R,t in views];R,t=views[0]
                h=s.createPrimitiveShape(s.primitiveshape_cuboid,old.slat.optics.SIZE.tolist(),0)
                s.setObjectInt32Param(h,s.shapeintparam_static,1);s.setObjectInt32Param(h,s.shapeintparam_respondable,0)
                s.setObjectSpecialProperty(h,s.objectspecialproperty_renderable)
                s.setObjectMatrix(h,-1,np.column_stack((R,R@center+t)).ravel().tolist())
                for c in (s.colorcomponent_ambient_diffuse,s.colorcomponent_specular):s.setShapeColor(h,None,c,[0.,0.,0.])
                s.setShapeColor(h,None,s.colorcomponent_emission,(tint/255.).tolist())
                for name,(R,t),(base,z0) in zip(('REVIEW','WORK'),views,bare,strict=True):
                    physical,native=snap(R,t);color,layer=snap(R,t,h)
                    keep=layer<.299;vis=keep&(layer<z0)&(np.abs(layer-native)<.00005)
                    error_px=np.max(np.abs(physical.astype(int)-tint),axis=2)
                    fail=vis&(error_px>2);yy,xx=np.nonzero(fail)
                    rows.append(dict(view=name,isolated=int(keep.sum()),visible=int(vis.sum()),bad=int(fail.sum()),
                        isolated_max=int(np.abs(color[keep].astype(int)-tint).max()) if keep.any() else None,
                        max_rgb_error=int(error_px[vis].max()) if vis.any() else None,
                        changed_color=int(np.any(physical[vis]!=base[vis],axis=1).sum()),
                        failed=[dict(x=int(x),y=int(y),raw=physical[y,x].tolist(),isolated=color[y,x].tolist(),
                                     bare=base[y,x].tolist(),native_m=float(native[y,x]),layer_m=float(layer[y,x]),bare_m=float(z0[y,x]))
                                for x,y in zip(xx,yy,strict=True)]))
            assert s.getSimulationTime()==stamp==0 and s.getSimulationState()==s.simulation_stopped
    except Exception:
        error=traceback.format_exc()
    clean=old.q.p1.process_check()
    v.put(DEC,dict(protocol=v.sha(PROTO),scope='stopped render diagnostic, not a live episode',scene_restored_to_terminal=False,
        tint=tint.tolist(),rows=rows,error=error,cleanup=clean,closures=0,episodes=0))
    v.put(MAN,dict(parent=PIN,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,DEC]}))
    print('stopped results',[(r['view'],r['visible'],r['bad'],r['max_rgb_error'],r['isolated_max']) for r in rows],error,v.sha(MAN))


if __name__=='__main__':{'plan':plan,'run':run}[sys.argv[1]]()
