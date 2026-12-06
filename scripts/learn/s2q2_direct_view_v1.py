"""First-shot direct WORK shutter at the identical terminal REVIEW tick of six Q1 training replays."""
import os
from pathlib import Path
import shutil
import sys
import traceback
from types import SimpleNamespace

import numpy as np

import s2q2_direct_camera_v1 as camera
import s2q2_dual_view_v1 as dual
from s2q2_pipe_v1 import channel


v,slat=dual.v,dual.slat
q=v.q
ac=q.acquisition
NAME='s2q2_direct_view_v1'
OUT=dual.OUT.with_name(NAME)
STORE=v.EXT/NAME
PROTO=dual.PROTO.with_name(NAME+'.json')
REG=OUT/'registration.json'
START=OUT/'scan_started.json'
CAP=OUT/'capture.json'
PRED=OUT/'sensor_lock.json'
DEC=OUT/'decision.json'
MAN=OUT/'delivery_manifest.json'
PIN='d906b61c1e073b92efadad2ad051bfd1cd4ba084d9ba3ecdc9f5c4c6d997570c'
EP=dual.EPISODES
SRC=(Path(__file__).resolve(),Path(camera.__file__),*dual.SRC)
META=(*ac.lane.frozen.META,v.ROOT/'config/endoscope/task.json',v.ROOT/'config/endoscope/endoscope.json')


def folder(i):
    assert i in EP
    return STORE/f'ep{i:03d}'


def bind_guard(mode,active):
    assert __debug__ and sys.flags.dont_write_bytecode
    allowed={PROTO,REG,dual.MAN,dual.CAP,dual.PRED,slat.MAN,slat.LAYERS,slat.BASE,q.PROTO,q.OUT/'delivery_manifest.json'}
    if mode in ('capture','predict','score'):allowed.update([START,CAP])
    if mode=='score':allowed.add(PRED)
    if mode in ('plan','capture'):allowed.update(META)
    writes={'plan':{PROTO,REG},'capture':{START,CAP},'predict':{PRED},'score':{DEC,MAN}}[mode]
    allowed.update(writes)
    if mode=='score':
        allowed.update(p for i in EP for p in (folder(i)/'receipt.json',folder(i)/'measured.npz'))
    watch=[q.ROOT/'config',q.ROOT/'validation',v.EXT]
    def guard(event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rmdir','os.truncate','os.rename','os.link','os.symlink','os.utime','os.chmod'):return
        for raw in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(raw,(os.PathLike,str,bytes)):continue
            p=Path(os.path.realpath(os.path.abspath(os.fsdecode(raw))))
            if any(x in p.as_posix().lower() for x in ('h1_holdout','holdout_h1','h2_confirm','confirm_h2')):raise PermissionError('locked split')
            if not(p.is_relative_to(v.ROOT) or p.is_relative_to(v.EXT)):continue
            i=active[0];dst=folder(i) if i is not None else None
            owned=dst is not None and p.is_relative_to(dst)
            if event in ('os.listdir','os.scandir'):
                if (mode=='capture' and owned and p==dst/'scratch') or not any(p.is_relative_to(a) for a in watch):continue
            elif event=='open':
                flags=args[2]
                if not flags&(os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREAT|os.O_TRUNC):
                    if p in allowed or not any(p.is_relative_to(a) for a in watch) or (
                        mode in ('capture','predict','score') and owned):continue
                elif flags&os.O_EXCL and flags&os.O_CREAT and (p in writes or mode=='capture' and owned):continue
                elif mode=='capture' and owned and p==dst/'scratch/cut_task.ttt' and not p.exists():continue
            elif event=='os.mkdir' and (mode=='plan' and p in (OUT,STORE) or mode=='capture' and owned and p in (dst,dst/'scratch',dst/'scorer')):continue
            elif mode=='capture' and owned and p==dst/'scratch/cut_task.ttt' and event in ('os.utime','os.chmod'):continue
            raise PermissionError(f'{event} not permitted: {p}')
    sys.addaudithook(guard);return allowed


def setup(mode):
    active=[None];caps=bind_guard(mode,active)
    parent=v.read(v.CHECK(dual.MAN,PIN));assert parent['status']=='DUAL_INCONCLUSIVE_RECONSTRUCTION'
    for p in dual.SRC:v.CHECK(p,parent['files'][v.KEY(p)])
    baseline=v.read(v.CHECK(dual.CAP,parent['files'][v.KEY(dual.CAP)]))['rows']
    sm=v.read(v.CHECK(slat.MAN,dual.PIN))
    controls=v.read(v.CHECK(slat.BASE,sm['files'][v.KEY(slat.BASE)]))['controls']
    layers=v.read(v.CHECK(slat.LAYERS,sm['files'][v.KEY(slat.LAYERS)]))['rows']
    m=v.read(v.CHECK(q.OUT/'delivery_manifest.json',v.qb.Q1))
    spec=v.read(v.CHECK(q.PROTO,m['files'][v.KEY(q.PROTO)]))
    assert [r['ep'] for r in baseline]==list(EP)
    jobs={i:spec['jobs'][i] for i in EP}
    assert all((j['split'],j['index'],j['contrast_row'],j['guide_band_m'])==('train',i,9,.0005) for i,j in jobs.items())
    historic=[v.ROOT/k for k in spec['sources']]
    if mode in ('plan','capture'):
        for p in historic:
            caps.add(p);v.CHECK(p,spec['sources'][v.KEY(p)])
    if mode!='plan':
        pr=v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
        assert pr['parent']==PIN and pr['episodes']==list(EP) and pr['source']=={v.KEY(p):v.sha(p) for p in SRC}
        if mode=='capture':
            assert pr['meta']=={v.KEY(p):v.sha(p) for p in META}
    return active,caps,m,jobs,controls,layers,baseline,parent


def plan():
    setup('plan');assert not any(p.exists() for p in (PROTO,OUT,STORE))
    assert q.p1.process_check()['ok'] and shutil.disk_usage(v.EXT).free>4*1024**3
    OUT.mkdir();STORE.mkdir()
    v.put(PROTO,dict(parent=PIN,source={v.KEY(p):v.sha(p) for p in SRC},meta={v.KEY(p):v.sha(p) for p in META},
        q1=v.qb.Q1,episodes=list(EP),family=[13,13,22,22,61,61],max_replay_closures=4,additional_terminal_closures=0,
        cohort='Only six preselected released Q1 train trajectories, original jobs/seed/preloads/port assignments, serial in fixed order, no new seeds, retries or substitute views. This truth replay is not a new independent trial. Hard stop with completed, failed and unattempted slots retained on any replay, hash, truth-accounting, safety, first-view integrity or process failure.',
        identity='Use Q1 original initializer/collector and all guards, wrapping only the exposure callback. Compare all ten archived original packet arrays RGB, noisy depth, native depth and K, scorer nodes/edges, role, stamp, pose, tick exactly before any passive exposure at serial9. Compare precontrast command digest, final closed state, RCM limits and no tear. Independent edge label as before. No motion from observations.',
        capture='At terminal closed REVIEW tick take first-shot full-scene HD RGB and metric depth at original WORK camera transform with a detached explicit clone, not the serial8 image or a reconstructed background. Same FOV/clipping/poses, original texture and sigma/seed for each view. For hard clean controls place the same centered, bank-tint 130mm cuboid fixed in world, static and nonrespondable and noncollidable. Record measured bare and slatted scene and isolated slat depth; preserve sheet appearance from same-tick bare textured image where object not visible, actual object RGB where it is first. Require visible changed depths agree with isolated object within 0.05mm and slat first-view ray witness identity after locking. Direct raw WORK contains no fabricated/disocclusion background, natural sensor dropout remains UNKNOWN. Independently attribute target using world ray/triangles or cuboid. Remove only temporary cloned sensor and slat before resuming original last return. Assert ticks, sim time, joints, closure count, grip, nodes/edges, commands unchanged during all passive captures.',
        decision='Inherit frozen optical code, reference protocol, three adjacent gap-bank pairs and reciprocal tracking thresholds verbatim. Predict before score-side attribution. Any clean tracked candidate falsifies rule. With all six identity gates, >=2/3 independently residual-attributed tracked candidates and zero clean candidates permits only fresh development. Otherwise recommend P2 mechanics screening, not adoption of new specimen and not proof all sensors fail. If replay integrity, first-view state, isolation or cleanup fails -> hard stop, no route conclusion. Never count UNKNOWN as correct. Not a latency or certification trial. No calibration, Q3, H1/H2, online, M6 or M7.'))
    v.put(REG,dict(protocol=v.sha(PROTO),parent=PIN))


def hist(caps,m,i):
    j={'set':'q1','ep':i}
    f,rec=v.input_receipt(caps,m,j)
    read=lambda p,h:v.read(v.CHECK(p,h))
    ep=f/'episode.json';ix=f/'sensors.json';caps.update([ep,ix])
    old=read(ep,rec['episode']);fs=read(ix,rec['sensors'])
    assert old['job']['split']=='train' and old['job']['index']==i and old['outcome']=='complete'
    for fr in old['frames']:
        n=fr['serial'];assert fr['file']==f'sensor_{n:03d}.npz' and fr['scorer']==f'scorer/edges_{n:03d}.npz'
        assert all(x==fr[k] for k,x in fs[n].items())
    return f,old


def state(w,p):
    with w.truth.purpose('sensor_render'):
        n=w.truth.nodes();e=np.array(w.call('tissueConstraints'),np.int64)
    assert w.truth.strict and not w.markers and p.closed() and p.stationary() and p.closures==4
    return dict(tick=w.ticks,time=w.sim.getSimulationTime(),joints=[w.sim.getJointPosition(h) for h in w.joints],
                grip=list(p.grip()),nodes=slat.sha_a(n),edges=slat.sha_a(e),closures=p.closures,commands=q.digest(w.commands))


def frozen_shots(w,p,j,N,E,fs,record,root,tint,center):
    s=w.sim;initial=state(w,p);i=j['index'];k=np.array(fs[9]['K'])
    views=[(np.array(fs[n]['R']),np.array(fs[n]['t'])) for n in (9,8)]
    assert all(np.array_equal(a,b) for a,b in zip(views[0],w.camera(),strict=True))
    assert np.allclose(k,[1280,960,dual.F,.3],atol=1e-7,rtol=0)
    with np.load(root/'sensor_009.npz',allow_pickle=False) as first:
        primary=(first['rgb'],first['native_depth'],first['depth'])
    data={};is_slat=center is not None
    with camera.passive(s,w.cam) as snap:
        a,z=snap(*views[1])
        tex=dual.twin.render_unprinted_twin(a,z,k,(N.reshape(-1,3)-views[1][1])@views[1][0],E,j['appearance_seed'])
        bare=[primary[:2],(tex,z)]
        if is_slat:
            # Measure clone/primary differences separately; do not attribute pose roundoff to the slat.
            pre,pre_z=snap(*views[0])
            R,t=views[0]
            bare[0]=(dual.twin.render_unprinted_twin(pre,pre_z,k,(N.reshape(-1,3)-t)@R,E,j['appearance_seed']),pre_z)
            record['clone_review_depth_different_px']=int((primary[1]!=pre_z).sum())
            h=s.createPrimitiveShape(s.primitiveshape_cuboid,slat.optics.SIZE.tolist(),0)
        try:
            if is_slat:
                s.setObjectInt32Param(h,s.shapeintparam_static,1);s.setObjectInt32Param(h,s.shapeintparam_respondable,0)
                s.setObjectSpecialProperty(h,s.objectspecialproperty_renderable)
                assert s.getObjectSpecialProperty(h)==s.objectspecialproperty_renderable and s.getObjectInt32Param(h,s.shapeintparam_static)==1 and s.getObjectInt32Param(h,s.shapeintparam_respondable)==0
                R,t=views[0];M=np.column_stack((R,R@center+t));s.setObjectMatrix(h,-1,M.ravel().tolist())
                assert np.allclose(np.array(s.getObjectMatrix(h,-1)).reshape(3,4),M,atol=2e-7,rtol=0)
                for c in (s.colorcomponent_ambient_diffuse,s.colorcomponent_specular):s.setShapeColor(h,None,c,[0.,0.,0.])
                s.setShapeColor(h,None,s.colorcomponent_emission,(np.array(tint)/255.).tolist())
            for ix,((R,t),(rgb,base_z),n) in enumerate(zip(views,bare,(9,8),strict=True),1):
                if is_slat:
                    physical,native=snap(R,t);_,layer=snap(R,t,h)
                    visible=(layer<.299)&(layer<base_z)&(np.abs(layer-native)<.00005)
                    assert visible.any() and np.abs(physical[visible].astype(int)-tint).max()<=2
                    # The reference RGB-D pipeline textures sheet pixels after the simulator's render.
                    # Apply that texture only to unobstructed pixels, never on top of a physical slat.
                    rgb=rgb.copy();rgb[visible]=physical[visible]
                    away=~visible
                    assert np.max(np.abs(native[away]-base_z[away]))<.00005,'clone/primary or non-slat depth drift'
                    data[f'object{ix}']=layer
                    data[f'bare{ix}']=base_z
                else:native=base_z
                assert np.isfinite(native).all() and (native>0).all()
                im,noisy,_=dual.twin.make_stream_rgbd(rgb,native,k,j['sigma_m'],j['rgbd_seed_base']+n)
                if ix==1 and not is_slat:assert np.array_equal(noisy,primary[2])
                assert not any(ac.lane.u.colour_counts(im).values())
                data.update({f'im{ix}':slat.crop(im,noisy)[0],f'z{ix}':slat.crop(im,noisy)[1],f'native{ix}':native})
        finally:
            if is_slat:s.removeObjects([h])
    after=state(w,p);assert initial==after,'passive capture changed held state'
    with (root/'measured.npz').open('xb') as f:np.savez_compressed(f,**data)
    record.update(stamp=initial,same_state_after=True,poses=[fs[n] for n in (9,8)],measured=v.sha(root/'measured.npz'))


def run_one(caps,m,j,controls,layers,baseline):
    i=j['index'];root=folder(i);root.mkdir();scratch=root/'scratch';scratch.mkdir()
    oldpath,old=hist(caps,m,i);fs=old['frames'];assert old['job']==j
    rec=dict(ep=i,outcome='hard_stop',attempt=1,frames=[],identity=[]);L=None;tint=None
    if i in dual.SLOTS:
        L=layers[dual.SLOTS[i]];tint=next(b['tint'] for b in controls if b['ep']==i)
        assert L['job']['ep']==i and L['job']['uv']==list(slat.ANCHOR) and L['job']['front']==.130
    def verified_snap(w,p,job,serial,folder_,role):
        f,side=ac.host.snap(w,p,job,serial,folder_,role);prior=fs[serial]
        assert all(f[k]==prior[k] for k in ('serial','role','tick','R','t','K','stamp','rgbd_seed','hidden','palette'))
        for name in ('file','scorer'):caps.add(oldpath/prior[name])
        with np.load(v.CHECK(oldpath/prior['file'],prior['sha256']),allow_pickle=False) as oldz,np.load(root/f['file'],allow_pickle=False) as live:
            assert set(live.files)==set(oldz.files) and all(np.array_equal(live[k],oldz[k]) for k in oldz.files),'archived exposure differs'
        N=np.asarray(side['nodes']);E=np.asarray(side['edges'])
        with np.load(v.CHECK(oldpath/prior['scorer'],prior['scorer_sha256']),allow_pickle=False) as g:
            assert np.array_equal(N,g['nodes']) and np.array_equal(E,g['edges']),'mechanical replay differs'
        rec['identity'].append(f['sha256'])
        if serial==9:
            assert p.closures==4 and rec['precontrast_checkpoint']==old['precontrast_checkpoint']
            assert baseline['frozen_nodes']==slat.sha_a(N) and baseline['frozen_edges']==slat.sha_a(E)
            dm=p.baseline.score(E);assert (dm['prefix_rows'],dm['farthest_partial_row_end'])==((9,9) if L else (8,9))
            frozen_shots(w,p,j,N,E,fs,rec,root,tint,np.array(L['center']) if L else None)
        return f,side
    collection=q.p1.bind(ac.collect,host=SimpleNamespace(snap=verified_snap))
    try:
        with ac.world(j['guide_band_m'],scratch,rec,q.PORTS[i%4],j['preload_um']) as (w,p,ready):
            collection(w,p,ready,j,root,rec)
        assert rec['strict'] and rec['unauthorized']==0 and rec['sim_exited'] and rec['ports_free'] and not rec['cleanup_errors']
        assert rec['closed'] and rec['closures']==4 and len(rec['frames'])==len(rec['identity'])==10 and not rec['mechanical_veto']
        assert rec['final_tissue']['torn']==0 and not rec['final_tissue']['torn_events']
        assert len(rec['final_rcm'])==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in rec['final_rcm'])
        assert rec['end_tick']==old['end_tick'] and rec['end_q']==old['end_q']
        rec['outcome']='complete'
    except Exception:
        rec['error']=traceback.format_exc()
    v.put(root/'receipt.json',rec)
    return dict(ep=i,outcome=rec['outcome'],reproduced=len(rec['identity']),receipt=v.sha(root/'receipt.json'),
                closures=rec.get('closures'),error=rec.get('error'))


def capture():
    active,caps,m,js,controls,layers,baseline,_=setup('capture')
    assert q.p1.process_check()['ok'];v.put(START,dict(protocol=v.sha(PROTO),episodes=list(EP)))
    out=[];error=None
    try:
        for i,b in zip(EP,baseline,strict=True):
            active[0]=i;row=run_one(caps,m,js[i],controls,layers,b);out.append(row)
            print(i,row['outcome'],'matched',row['reproduced'],flush=True)
            if row['error']:print(row['error'],flush=True);break
            active[0]=None;assert q.p1.process_check()['ok']
    except Exception:
        error=traceback.format_exc();print(error,flush=True)
    active[0]=None;clean=q.p1.process_check()
    complete=len(out)==6 and all(r['outcome']=='complete' for r in out) and error is None and clean['ok']
    v.put(CAP,dict(protocol=v.sha(PROTO),start=v.sha(START),rows=out,complete=complete,error=error,
        cleanup=clean,unattempted=[i for i in EP if not folder(i).exists()]))
    return complete


def captures():
    c=v.read(CAP);assert c['protocol']==v.sha(PROTO) and c['start']==v.sha(START)
    return c


def predict():
    active,caps,m,_,_,_,_,parent=setup('predict');cap=captures()
    if not cap['complete']:return
    out=[];old=v.read(v.CHECK(dual.PRED,parent['files'][v.KEY(dual.PRED)]))['rows']
    with channel(v.optical.PY,dual.WORKER) as ask:
        for c,o in zip(cap['rows'],old,strict=True):
            i=c['ep'];assert o['ep']==i;active[0]=i;root=folder(i)
            rec=v.read(v.CHECK(root/'receipt.json',c['receipt']));fs=rec['frames'];k=np.array(fs[9]['K']);assert rec['outcome']=='complete'
            with np.load(v.CHECK(root/'measured.npz',rec['measured']),allow_pickle=False) as d:
                views=[]
                for n,suf in ((1,'1'),(0,'2')):
                    im,z=v.optical.d.algorithm.pixels(root,fs[n]);views.append(ask(k[2],[slat.crop(im,z),(d['im'+suf],d['z'+suf])]))
            poses=[(np.array(fs[n]['R']),np.array(fs[n]['t'])) for n in (9,8)]
            tracks=dual.match(*views,*poses,k)
            identity=views[0]['reason']==o['views'][0]['reason'] and [h[:2] for h in views[0]['veto']]==[h[:2] for h in o['views'][0]['veto']]
            out.append(dict(ep=i,identity=identity,views=views,segments=len(dual.segments(views[1])),tracks=tracks))
            if not identity:break
    v.put(PRED,dict(protocol=v.sha(PROTO),capture=v.sha(CAP),rows=out,worker_exited=True))


def score():
    active,_,_,_,_,_,_,_=setup('score');cap=captures();out=[];tp=fp=0;ok=False
    if cap['complete']:
        pred=v.read(PRED);assert pred['capture']==v.sha(CAP) and pred['protocol']==v.sha(PROTO) and pred['worker_exited']
        ok=len(pred['rows'])==6 and all(p['identity'] for p in pred['rows'])
        for p,c in zip(pred['rows'],cap['rows']):
            i=p['ep'];assert i==c['ep'];active[0]=i;root=folder(i);rec=v.read(v.CHECK(root/'receipt.json',c['receipt']))
            fr=rec['frames'][9];f2=rec['frames'][8];R,t,k=map(np.array,(f2['R'],f2['t'],f2['K']))
            with np.load(v.CHECK(root/fr['scorer'],fr['scorer_sha256']),allow_pickle=False) as g:N,E=g['nodes'],g['edges']
            with np.load(v.CHECK(root/'measured.npz',rec['measured']),allow_pickle=False) as z:
                raw=z['native2'];target=[]
                for tr in p['tracks']:
                    pt=np.array(tr['matched'])+dual.CROP;x,y=pt
                    if i in dual.SLOTS:
                        covered=bool(z['object2'][y,x]<z['bare2'][y,x] and abs(z['object2'][y,x]-raw[y,x])<.00005)
                    else:
                        depth,face=slat.fg.previous.hit(pt,N,E,R,t,k);covered=bool(face==(9,11,1) and abs(raw[y,x]-depth)<=.0015)
                    target.append(covered)
            a,b=p['views'];candidate=bool(p['tracks']);is_slat=i in dual.SLOTS
            tp+=int(not is_slat and any(target));fp+=int(is_slat and candidate)
            out.append(dict(ep=i,kind='slat' if is_slat else 'residual',first_view_verified=p['identity'],first_veto=len(a['veto']),
                reason=b['reason'],valid_gap=b['valid_gap'],contacts=len(b['contacts']),segments=p['segments'],tracks=len(target),
                attributed=sum(target),call='CONTACT_CANDIDATE' if candidate else 'UNKNOWN'))
    status=('DIRECT_REPLAY_HARD_STOP' if not ok else 'DIRECT_CLEAN_MIMIC' if fp else 'DIRECT_TRAIN_CONTACT_ONLY' if tp>=2 else 'DIRECT_NO_SUPPORTED_CONTACT_AT_THIS_POSE')
    clean=q.p1.process_check();assert clean['ok']==cap['cleanup']['ok']
    v.put(DEC,dict(status=status,capture=v.sha(CAP),predictions=v.sha(PRED) if cap['complete'] else None,rows=out,
        true_candidates=tp if ok else None,false_candidates=fp if ok else None,unattempted=cap['unattempted'],cleanup=clean,
        online_attempts=0,extra_closures_at_terminal=0,holdout_access=False,no_M7=True))
    files=[*SRC,PROTO,REG,START,CAP,DEC]+([PRED] if cap['complete'] else [])
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in files},
        receipts={str(r['ep']):r['receipt'] for r in cap['rows']}))
    print(status,out,v.sha(MAN),flush=True)


if __name__=='__main__':{'plan':plan,'capture':capture,'predict':predict,'score':score}[sys.argv[1]]()
