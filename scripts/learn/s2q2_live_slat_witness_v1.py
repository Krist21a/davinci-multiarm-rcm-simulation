"""Single ep349 instrumentation replay; record the inputs to the unmodified slat assertion."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import numpy as np

import s2q2_direct_view_v1_1 as x
import s2q2_slat_witness_preflight_v1 as stopped


old=x.old
v=x.v
EP=349
NAME='s2q2_live_slat_witness_v1'
OUT=x.OUT.with_name(NAME)
STORE=v.EXT/NAME
PROTO=x.PROTO.with_name(NAME+'.json')
REG,START,CAP,DEC,MAN=[OUT/p.name for p in (x.REG,x.START,x.CAP,x.DEC,x.MAN)]
PARENT='247445ffe021583b3c862b7e9bc48eb2caed7ba8532f4c8a6b4f217b0f9216dd'
STOPPED='6f08b28145196991b257c457e72b16305f9e7777f939640937d9705d26e6ea0c'
SRC=(Path(__file__).resolve(),*x.SRC)
folder=x.bind(old.folder,EP=(EP,),STORE=STORE)
guard=x.bind(old.bind_guard,EP=(EP,),folder=folder,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,START=START,CAP=CAP,
             DEC=DEC,MAN=MAN,META=x.META)
NAMES=('REVIEW','WORK')
GATE='assert visible.any() and np.abs(physical[visible].astype(int)-tint).max()<=2'


def inputs(mode):
    active=[None];caps=guard(mode,active)
    caps.update([x.MAN,x.PROTO,stopped.MAN])
    parent=v.read(v.CHECK(x.MAN,PARENT));assert parent['status']=='DIRECT_REPLAY_HARD_STOP'
    prior=v.read(v.CHECK(x.PROTO,parent['files'][v.KEY(x.PROTO)]))
    v.CHECK(stopped.MAN,STOPPED)
    for p in x.SRC:v.CHECK(p,parent['files'][v.KEY(p)])
    assert prior['meta']=={v.KEY(p):v.sha(p) for p in x.META}
    qm=v.read(v.CHECK(old.q.OUT/'delivery_manifest.json',v.qb.Q1))
    qspec=v.read(v.CHECK(old.q.PROTO,qm['files'][v.KEY(old.q.PROTO)]))
    for n,h in qspec['sources'].items():
        p=v.ROOT/n;caps.add(p);v.CHECK(p,h)
    job=qspec['jobs'][EP];assert (job['index'],job['split'],job['contrast_row'],job['guide_band_m'])==(EP,'train',9,.0005)
    dm=v.read(v.CHECK(old.dual.MAN,old.PIN));sm=v.read(v.CHECK(old.slat.MAN,old.dual.PIN))
    locked=lambda path,m:v.read(v.CHECK(path,m['files'][v.KEY(path)]))
    b=next(r for r in locked(old.dual.CAP,dm)['rows'] if r['ep']==EP)
    controls=[r for r in locked(old.slat.BASE,sm)['controls'] if r['ep']==EP]
    layers=locked(old.slat.LAYERS,sm)['rows'];l=layers[old.dual.SLOTS[EP]]
    assert len(controls)==1 and l['job']['ep']==EP and (l['job']['uv'],l['job']['front'])==(list(old.slat.ANCHOR),.13)
    spec=dict(parent=PARENT,stopped=STOPPED,source={v.KEY(p):v.sha(p) for p in SRC},meta=prior['meta'],
        episodes=[EP],attempts=1,closures=4,additional_terminal_closures=0,tint=controls[0]['tint'],center=l['center'],
        identity=prior['identity'],scope='Instrumentation only. Original Q1 training ep349, all ten untouched RGB/noisy/native/K and scorer arrays, poses/ticks, edge label (9,9), precontrast commands, subsequent strict safety and cleanup. No retry, optical worker, prediction, certificate, online actions or new specimen.',
        shutter='Hold terminal REVIEW. Same clone, world-fixed slat and native render settings as direct v1.1. Collect bare WORK then REVIEW; slatted full and isolated REVIEW then WORK. Record both views before returning to original first assertion; reuse captured WORK pair if reached, never reshoot. Hash primary sensor buffers, verify main camera, joint, grip, command, node/edge, closure and clock equality after cleanup even on assertion. A diagnostic packet is not an accepted optical exposure.',
        split_gate='Separately record isolated support (layer<0.299), in front of bare (layer<bare), and agreement (abs(layer-full)<0.00005). Only their intersection enters original color test (max absolute RGB-channel error <=2). Classify empty support, occluded, no matching full depth, RGB mismatch, or pass per view. Empty not zero color error. Save all six raw RGB/depth arrays per view, pixel coordinates and RGB before any optical assertion. Compare bare vs full RGB/depth and isolated color; near-tie depth agreement is not proof an object owns a pixel. No alternative thresholds.',
        decision='Attribute original failure only with same terminal/primary state, all ten identity receipts, invariant and cleanup gates, exact original assertion site and matching first failing view. Other errors, unmatched stop, or changed held state are inconclusive. If neither view fails, say not reproduced. No performance or P2/Q3 inference.')
    if mode!='plan':
        assert spec==v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
    return spec,active,caps,qm,job,controls,layers,b


def plan():
    spec,*_=inputs('plan');assert not any(p.exists() for p in (PROTO,STORE,OUT))
    assert old.q.p1.process_check()['ok'] and old.shutil.disk_usage(v.EXT).free>4*1024**3
    OUT.mkdir();STORE.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO),parent=PARENT))


def masks(a):
    obj=a['layer_z']<.299
    front=obj&(a['layer_z']<a['bare_z'])
    vis=front&(np.abs(a['layer_z']-a['full_z'])<.00005)
    return obj,front,vis


def save_view(root,name,frames):
    a={}
    for prefix,(im,z) in zip(('bare','full','layer'),frames,strict=True):
        assert im.shape==(960,1280,3) and im.dtype==np.uint8 and z.shape==(960,1280) and z.dtype==np.float32
        assert np.isfinite(z).all() and (z>0).all()
        a[prefix+'_rgb']=im;a[prefix+'_z']=z
    _,_,vis=masks(a)
    a['visible_xy']=np.argwhere(vis)[:,::-1];a['visible_rgb']=a['full_rgb'][vis]
    path=root/(name+'.npz')
    with path.open('xb') as stream:np.savez_compressed(stream,**a)
    return v.sha(path)


def shutter(w,p,j,N,E,fs,record,root,tint,center):
    assert j['index']==EP and len(record['identity'])==10 and center is not None
    views=[(np.array(fs[n]['R']),np.array(fs[n]['t'])) for n in (9,8)]
    s=w.sim
    def main_state():
        parts=[read(w.cam) for read in (s.getVisionSensorImg,s.getVisionSensorDepth)]
        return dict(held=old.state(w,p),status=s.getSimulationState(),camera=s.getObjectMatrix(w.cam,-1),
            primary=[(list(size),hashlib.sha256(buf).hexdigest()) for buf,size in parts])
    initial=main_state();record.update(before=initial,packets={},gate_site=False)
    @contextmanager
    def instrument(sim,base):
        assert sim is s and base==w.cam
        with old.camera.passive(sim,base) as real:
            shots=[];slat=None
            def observe(R,t,entity=-1):
                nonlocal slat
                n=len(shots);k=(1,0,0,0,1,1)[n];expected=views[k]
                assert np.array_equal(R,expected[0]) and np.array_equal(t,expected[1])
                if n<3 or n==4:assert entity==-1
                if n==3:assert entity>=0;slat=entity
                if n==5:assert entity==slat
                if n<4:
                    pair=real(R,t,entity)
                    if n==3:
                        # Keep both first-shot measurements even if the REVIEW assertion aborts its caller.
                        record['packets']['REVIEW']=save_view(root,'REVIEW',(shots[1],shots[2],pair))
                        wfull=real(*views[1]);wlayer=real(*views[1],entity)
                        record['packets']['WORK']=save_view(root,'WORK',(shots[0],wfull,wlayer))
                        cache.extend((wfull,wlayer))
                else:pair=cache[n-4]
                shots.append(pair);record['original_reads']=len(shots)
                return pair
            cache=[]
            yield observe
    try:
        x.bind(old.frozen_shots,camera=SimpleNamespace(passive=instrument))(w,p,j,N,E,fs,record,root,tint,center)
    except AssertionError as exc:
        last=traceback.extract_tb(exc.__traceback__)[-1]
        record['gate_site']=Path(last.filename).resolve()==Path(old.__file__).resolve() and last.line.strip()==GATE
        raise
    finally:
        record['after']=main_state();assert record['after']==initial,'passive instrumentation changed primary or held state'


run_one=x.bind(old.run_one,folder=folder,frozen_shots=shutter)


def capture():
    _,active,caps,qm,job,controls,layers,b=inputs('capture')
    assert old.q.p1.process_check()['ok']
    v.put(START,dict(protocol=v.sha(PROTO),episode=EP));active[0]=EP
    row=None;error=None
    try:row=run_one(caps,qm,job,controls,layers,b)
    except Exception:error=traceback.format_exc()
    active[0]=None
    clean=old.q.p1.process_check()
    v.put(CAP,dict(protocol=v.sha(PROTO),start=v.sha(START),row=row,error=error,cleanup=clean))
    print('capture',row,error,'cleanup',clean['ok'])


def describe(path,pin,tint):
    with np.load(v.CHECK(path,pin),allow_pickle=False) as z:a=dict(z)
    obj,front,vis=masks(a)
    rgb,raw=a['full_rgb'],a['full_z'];bare,z0=a['bare_rgb'],a['bare_z']
    xy=np.argwhere(vis)[:,::-1]
    assert np.array_equal(xy,a['visible_xy']) and np.array_equal(rgb[vis],a['visible_rgb'])
    delta=np.max(np.abs(rgb.astype(int)-tint),axis=2)
    changed=np.any(rgb!=bare,axis=2);dz=raw!=z0
    outcome=('NO_LAYER' if not obj.any() else 'NOT_IN_FRONT' if not front.any() else 'DEPTH_DISAGREEMENT'
             if not vis.any() else 'RGB_MISMATCH' if np.any(delta[vis]>2) else 'PASS')
    yy,xx=np.nonzero(obj)
    points=[dict(x=int(x),y=int(y),front=bool(front[y,x]),visible=bool(vis[y,x]),bare_z=float(z0[y,x]),
        full_z=float(raw[y,x]),layer_z=float(a['layer_z'][y,x]),bare=bare[y,x].tolist(),full=rgb[y,x].tolist(),
        layer=a['layer_rgb'][y,x].tolist()) for x,y in zip(xx,yy,strict=True)]
    return dict(status=outcome,layer=len(points),front=int(front.sum()),visible=len(xy),
        bad=int(np.sum(delta[vis]>2)),max_rgb_error=int(delta[vis].max()) if vis.any() else None,
        isolated_max_error=int(np.max(np.abs(a['layer_rgb'][obj].astype(int)-tint))) if obj.any() else None,
        changed_in_front_rgb=int(changed[front].sum()),changed_in_front_depth=int(dz[front].sum()),
        changed_full_rgb=int(changed.sum()),changed_full_depth=int(dz.sum()),pixels=points)


def score():
    root=folder(EP);rp=root/'receipt.json'
    paths=[root/(n+'.npz') for n in NAMES]
    v.restrict(v.ROOT,v.EXT,[PROTO,REG,START,CAP,rp,*paths,DEC,MAN],[DEC,MAN],[])
    spec=v.read(v.CHECK(PROTO,v.read(REG)['protocol']));cap=v.read(CAP)
    assert spec['source']=={v.KEY(p):v.sha(p) for p in SRC} and cap['protocol']==v.sha(PROTO) and cap['start']==v.sha(START)
    rows={};rec={};valid=False;status='LIVE_SLAT_INCONCLUSIVE';first=None
    if cap['row']:
        rec=v.read(v.CHECK(rp,cap['row']['receipt']))
        for n,path in zip(NAMES,paths,strict=True):
            if n in rec.get('packets',{}):rows[n]=describe(path,rec['packets'][n],np.array(spec['tint']))
        valid=(len(rows)==2 and rec.get('before') is not None and rec['before']==rec.get('after') and
            len(rec['identity'])==10 and rec['strict'] and rec['unauthorized']==0 and rec['closed'] and
            rec['closures']==4 and not rec['mechanical_veto'] and not rec['final_tissue']['torn'] and
            not rec['final_tissue']['torn_events'] and len(rec['final_rcm'])==4 and
            all(not r['failures'] and not r['collision_blocks'] and r['max_drift_m']<=.0005 for r in rec['final_rcm']) and
            rec['sim_exited'] and rec['ports_free'] and not rec['cleanup_errors'] and not cap['error'] and cap['cleanup']['ok'])
        first=next((n for n in NAMES if n in rows and rows[n]['status']!='PASS'),None)
        if valid and rec['outcome']=='hard_stop' and rec['gate_site'] and first and rec['original_reads']==(4 if first=='REVIEW' else 6):
            status='LIVE_SLAT_'+rows[first]['status']
        if valid and rec['outcome']=='complete' and not first:status='LIVE_SLAT_NOT_REPRODUCED'
    clean=old.q.p1.process_check();assert clean['ok']==cap['cleanup']['ok']
    v.put(DEC,dict(status=status,first_failed_view=first,rows=rows,integrity=bool(valid),capture=v.sha(CAP),
        packets=rec.get('packets',{}),receipt=cap['row']['receipt'] if cap['row'] else None,episode=EP,
        matched=len(rec.get('identity',[])),closures=rec.get('closures'),cleanup=clean,predictions=0,holdout_access=False))
    v.put(MAN,dict(status=status,parent=PARENT,stopped=STOPPED,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,CAP,DEC]}))
    print(status,first,{n:{k:v for k,v in r.items() if k!='pixels'} for n,r in rows.items()},v.sha(MAN))


if __name__=='__main__':{'plan':plan,'capture':capture,'score':score}[sys.argv[1]]()
