"""New fixed row-9 training cohort. Optical outputs locked before structural labels."""
from collections import Counter
from pathlib import Path
import os
import shutil
import sys
import traceback
from types import SimpleNamespace

import numpy as np

import s2q1b_dispatch_v1 as dispatch
import s2q2_direct_view_v1_1 as lifecycle
import s2q3_refdiag_v1 as diag
import s2q3_train_packet_v1 as transport


v=diag.v
q=v.q
pf=diag.pf
old=diag.old
NAME='s2q3_mimic_train_v1'
OUT=pf.OUT.with_name(NAME)
STORE=q.STORE.with_name(NAME)
PROTO=pf.PROTO.with_name(NAME+'.json')
REG,START,CAP,PBEGIN,LOCK,DEC,MAN=[OUT/n for n in ('registration.json','scan_started.json','scan_receipt.json',
    'prediction_started.json','prediction_lock.json','decision.json','delivery_manifest.json')]
PARENT='76c430d9da5e0034ec299f9aab97acb43c9754fdfd75a63b2ab7f2237fe46869'
SELF=Path(__file__).resolve()
SRC=[SELF,Path(transport.__file__),Path(dispatch.__file__),Path(lifecycle.old.__file__),Path(lifecycle.__file__),*pf.SRC]
PORTS=q.PORTS
read,put,sha=v.read,v.put,v.sha
audit_episode=q.audit_episode
process_check=q.p1.process_check
N=32
BASE=4118000


def jobs():
    rows=[]
    for pair in range(16):
        g=(5*pair+3)%16;a,b=divmod(g,4)
        for side in range(2):
            n=len(rows)
            rows.append(dict(index=n,family=128+g,split='train',guide_band_m=.0005,contrast_row=9,
                preload_um=[[166,175,184,193][a],[168,176,184,192][b]],phases_um=[75,75,75,(50,75)[(side+g)%2]],
                targets=list(q.ROWS),seed=BASE+n,appearance_seed=BASE+100+g,rgbd_seed_base=512*(BASE+200+g),sigma_m=.0005))
    return rows


def folder(i):
    assert type(i) is int and 0<=i<N
    return STORE/f'ep{i:03d}'


def registry():
    public=[]
    for root,dirs,names in os.walk(v.ROOT/'config'):
        ok=lambda n:not any(k in n.lower() for k in ('holdout','confirm'))
        dirs[:]=[n for n in dirs if ok(n)]
        public.extend(Path(root)/n for n in names if n.endswith('.json') and ok(n) and Path(root)/n!=PROTO)
    return sorted(public)


def seed_check(files,js):
    vals={j['seed'] for j in js}|{j['appearance_seed'] for j in js}|{j['rgbd_seed_base']//512 for j in js}
    assert len(vals)==64 and all(q.BASE<=x<q.BASE+10000 for x in vals)
    frames={j['rgbd_seed_base']+n for j in js for n in range(10)};assert len(frames)==160
    vals.update(frames)
    def walk(o):
        if type(o) is dict:
            for k,x in o.items():
                if 'seed' in k.lower():
                    for y in x if type(x) is list else [x]:
                        if type(y) is int or type(y) is str and y.isdecimal():assert int(y) not in vals
                    if k in ('rgbd_seed_base','fk_seed_base') and type(x) is int:assert all(not x<=s<x+512 for s in vals)
                walk(x)
            if type(o.get('seed_base')) is int and type(o.get('n')) is int:assert all(not o['seed_base']<=s<o['seed_base']+o['n'] for s in vals)
        elif type(o) is list:
            for x in o:walk(x)
    for p in files:walk(read(p))
    return {v.KEY(p):sha(p) for p in files}


def boundary(mode,index=None):
    global CAPS
    assert __debug__ and sys.flags.dont_write_bytecode
    if mode in ('worker','plan'):
        fake=SimpleNamespace(MAN=diag.MAN,CAP=diag.MAN,PRED=diag.MAN)
        faket=SimpleNamespace(MAN=diag.MAN,BASE=diag.MAN,LAYERS=diag.MAN)
        guard=q.p1.bind(lifecycle.old.bind_guard,OUT=OUT,STORE=STORE,PROTO=PROTO,REG=REG,START=START,CAP=CAP,
            DEC=DEC,MAN=MAN,EP=range(N),folder=folder,dual=fake,slat=faket,META=lifecycle.META)
        CAPS=guard('capture' if mode=='worker' else 'plan',[index])
    else:
        writes={'capture':[START,CAP],'predict':[PBEGIN,LOCK],'score':[DEC,MAN]}[mode]
        paths=[REG,PROTO,START,*writes]
        if mode!='capture':paths.append(CAP)
        if mode=='score':paths.extend((PBEGIN,LOCK))
        # Capture manager reads only worker receipts and class-free mechanics.
        if mode=='capture':paths.extend(folder(i)/n for i in range(N) for n in ('receipt.json',q.MECHANICS))
        CAPS=v.restrict(v.ROOT,v.EXT,paths,writes,[])
    CAPS.update((diag.MAN,old.QM,q.PROTO,v.qb.PROTO,v.qb.MANIFEST,pf.MAN,pf.TH))


def verified():
    reg=read(REG);p=read(v.CHECK(PROTO,reg['protocol']))
    assert p['parent']==reg['parent']==PARENT and p['jobs']==jobs()
    for k,h in p['sources'].items():
        x=v.ROOT/k;CAPS.add(x);v.CHECK(x,h)
    for m,h in [(diag.MAN,PARENT),(old.QM,v.qb.Q1),(v.qb.MANIFEST,v.PARENTS[v.qb.MANIFEST]),(pf.MAN,diag.PIN)]:v.CHECK(m,h)
    return p


def plan():
    public=registry();boundary('plan');CAPS.update(public)
    assert not any(p.exists() for p in (OUT,STORE,PROTO)) and process_check()['ok'] and shutil.disk_usage(v.EXT).free>20*1024**3
    v.CHECK(diag.MAN,PARENT);qm=read(v.CHECK(old.QM,v.qb.Q1));bm=read(v.CHECK(v.qb.MANIFEST,v.PARENTS[v.qb.MANIFEST]))
    fm=read(v.CHECK(pf.MAN,diag.PIN));th=read(v.CHECK(pf.TH,fm['files'][v.KEY(pf.TH)]))
    base=read(v.CHECK(q.PROTO,qm['files'][v.KEY(q.PROTO)]));b=read(v.CHECK(v.qb.PROTO,bm['files'][v.KEY(v.qb.PROTO)]))
    js=jobs();prev=base['jobs']+b['jobs']
    assert len(js)==N and len({tuple(j['preload_um']) for j in js})==16 and len({j['family'] for j in js})==16
    assert {tuple(j['preload_um']) for j in js}.isdisjoint(tuple(j['preload_um']) for j in prev)
    assert {j['family'] for j in js}.isdisjoint(j['family'] for j in prev)
    for a,c in zip(js[::2],js[1::2],strict=True):
        assert all(a[k]==c[k] for k in ('family','preload_um','rgbd_seed_base','appearance_seed')) and set((a['phases_um'][-1],c['phases_um'][-1]))=={50,75}
    seeds=seed_check(public,js)
    src=dict(base['sources'])
    for k,h in src.items():CAPS.add(v.ROOT/k);v.CHECK(v.ROOT/k,h)
    for x in (*SRC,*lifecycle.META):src[v.KEY(x)]=sha(x)
    for x in pf.SRC:v.CHECK(x,fm['files'][v.KEY(x)])
    OUT.mkdir();STORE.mkdir()
    put(PROTO,dict(parent=PARENT,q1=v.qb.Q1,q1b=v.PARENTS[v.qb.MANIFEST],optics=diag.PIN,threshold=th['threshold'],jobs=js,
        sources=src,seed_registry_sha256=seeds,readout='Exact optical host/worker and CPU head frozen in Q3 preflight v1.1. Original noisy-RGBD only, first-shot bound uncut REVIEW serial 1 followed by current REVIEW serial 9. Use 6 original training warm-up pairs, never the new cohort, no retries. Sensor-ready to final optical decision limit 200 ms; timeout, absent commit or missing evidence -> UNKNOWN. No scoring file or seed/phase/etc as optical input. Seal all 32 optical outputs first, then release independent edge labels.',
        mechanics='Diagnostic non-anatomical train split only. Fixed 16 fresh pairs at band 0.0005 m from 4x4 preloads inside Q1 bounds. Actual original Q1 collection unchanged: 3/5/7/9 rows, 4 guarded closures, 10 work/review shutters, no extra closure, no change of pose or guard. Label-blind manager checks per pair bit-identical measured precontrast history, loaded nodes and K, terminal camera pose tolerance 1e-7, within-cohort max node displacement >=0.001mm across distinct families; no historical development geometry read. Stop new waves upon any safety, integrity, storage or cleanup fault. No refill. Require opposite row9 edge labels and <=0.15mm FK discrepancy for matched-control analysis; unmatched kept in all-case results.',
        criteria='Primary diagnostic: originally bound, timely non-abstaining true row9 partial with score below frozen 0.138110...; extreme <=0.001 separately. Report counts over ALL episodes, bound and scoreable; paired clean scores/optical endpoint positions and raw vs composed certificate, even if opposite control abstains. At least 2 different families with matched opposite labels and a bound false clean -> reproducible training comparison candidate; 1 -> isolated counterexample; 0 -> not reproduced in fixed cohort. No cut authorization, threshold/weight change, extra training, revision approval, evaluation access or significance claim.',ports=PORTS))
    put(REG,dict(protocol=sha(PROTO),parent=PARENT))


def capture():
    boundary('capture');verified();assert process_check()['ok']
    put(START,dict(protocol=sha(PROTO)));rows=[];err=None;loaded=[];mind=None
    try:
        with dispatch.ThreadPoolExecutor(4) as pool:
            for off in range(0,N,4):
                assert shutil.disk_usage(STORE).free>20*1024**3
                slots=range(off,off+4)
                codes=list(pool.map(lambda i:dispatch.subprocess.call([sys.executable,'-B',str(SELF),'worker',str(i)]),slots))
                for i,code in zip(slots,codes,strict=True):
                    path=folder(i)/'receipt.json'
                    rows.append(dict(ep=i,code=code,sha=sha(path) if path.exists() else None))
                assert all(not r['code'] and r['sha'] for r in rows[-4:]),'worker failure'
                data=[]
                for row in rows[-4:]:
                    root=folder(row['ep']);rec=read(v.CHECK(root/'receipt.json',row['sha']))
                    assert (rec['index'],rec['outcome'],rec['attempt'],rec['frames'])==(row['ep'],'complete',1,10)
                    with np.load(v.CHECK(root/q.MECHANICS,rec['mechanics']),allow_pickle=False) as z:data.append({k:z[k] for k in z.files})
                for a,b in zip(data[::2],data[1::2],strict=True):
                    assert all(np.array_equal(a[k],b[k]) for k in ('loaded','history','K')) and all(np.allclose(a[k],b[k],atol=1e-7,rtol=0) for k in ('R','t'))
                    if loaded:
                        dist=min(float(1000*np.linalg.norm(a['loaded']-x,axis=-1).max()) for x in loaded)
                        assert dist>=.001;mind=dist if mind is None else min(dist,mind)
                    loaded.append(a['loaded'])
                assert process_check()['ok'];print('collected',len(rows),'/',N,flush=True)
    except Exception:err=traceback.format_exc()
    clean=process_check();ok=not err and len(rows)==N and clean['ok']
    put(CAP,dict(complete=bool(ok),protocol=sha(PROTO),start=sha(START),rows=rows,error=err,cleanup=clean,min_loaded_distance_mm=mind,
        unstarted=list(range(len(rows),N))))
    print('capture',ok,err,flush=True)


def predict():
    boundary('predict');sp=verified();cap=read(CAP)
    assert cap['protocol']==sha(PROTO) and cap['start']==sha(START)
    put(PBEGIN,dict(protocol=sha(PROTO),capture=sha(CAP)))
    warm=[];rows=[];err=None
    try:
        assert cap['complete'] and cap['cleanup']['ok'] and process_check()['ok']
        qm=read(v.CHECK(old.QM,v.qb.Q1));cut=sp['threshold']
        with pf.run.__globals__['channel']() as p:
            for i in old.WARM:warm.append(old.pair(p,old.packet_pair(CAPS,qm,i),cut))
            for i,slot in enumerate(cap['rows']):
                assert slot['ep']==i;root=folder(i);path=root/'receipt.json';CAPS.add(path)
                rec=read(v.CHECK(path,slot['sha']))
                frames=old.pair(p,transport.packet(root,rec,i,v.CHECK,read,CAPS),cut)
                ref,now=frames;bound=ref['committed'] and ref['elapsed_ms']<=200
                timely=now['elapsed_ms']<=200 and now['reply']['action']!='timeout'
                call=v.heads.classify(now['reply']['partial_score'],cut) if bound and timely else 'unknown'
                rows.append(dict(ep=i,frames=frames,call=call,bound=bool(bound),timely=bool(timely),
                    target=bool(bound and timely and now['certificate'])))
    except Exception:err=traceback.format_exc()
    clean=process_check()
    put(LOCK,dict(protocol=sha(PROTO),start=sha(PBEGIN),capture=sha(CAP),complete=bool(not err and len(rows)==N and clean['ok']),
        warm=warm,rows=rows,error=err,cleanup=clean))
    print('prediction lock',len(rows),err,sha(LOCK),flush=True)


def score():
    boundary('score');sp=verified();l=read(LOCK);c=read(CAP);rows=[];pairs=[];err=None;counts=Counter()
    assert l['protocol']==sha(PROTO) and l['capture']==sha(CAP) and l['start']==sha(PBEGIN)
    try:
        assert l['complete'] and len(l['rows'])==N and c['complete'],'incomplete acquisition or prediction lock; labels not released'
        for pr,slot,j in zip(l['rows'],c['rows'],sp['jobs'],strict=True):
            i=pr['ep'];assert slot['ep']==j['index']==i
            root=folder(i);rp=root/'receipt.json';CAPS.update(root/n for n in ('receipt.json','packet_hashes.json','episode.json',q.MECHANICS))
            rec=read(v.CHECK(rp,slot['sha']));hr=read(v.CHECK(root/'packet_hashes.json',rec['packets']))
            ep=read(v.CHECK(root/'episode.json',rec['episode']))
            assert ep['job']==j and ep['protocol']==sha(PROTO) and ep['closures']==4 and ep['unauthorized']==0 and ep['strict'] and ep['closed']
            assert not ep['final_tissue']['torn'] and not ep['final_tissue']['torn_events'] and not ep['mechanical_veto'] and ep['sim_exited'] and ep['ports_free'] and not ep['cleanup_errors']
            assert len(ep['final_rcm'])==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in ep['final_rcm'])
            edges=[]
            for n in (0,8,9):
                assert hr[n]['serial']==n and hr[n]['scorer']==f'scorer/edges_{n:03d}.npz'
                path=root/hr[n]['scorer'];CAPS.add(path)
                with np.load(v.CHECK(path,hr[n]['scorer_sha256']),allow_pickle=False) as z:edges.append(z['edges'])
            assert np.array_equal(edges[1],edges[2])
            dm=v.DamageBaseline(edges[0]).score(edges[2]);assert v.within_envelope(dm,9)
            cls=v.inv.classification(9,dm['prefix_rows'],dm['farthest_partial_row_end'])
            ref,now=pr['frames'];assert ref['sha']==hr[1]['sha256'] and now['sha']==hr[9]['sha256']
            rep=now['reply']
            with np.load(v.CHECK(root/q.MECHANICS,rec['mechanics']),allow_pickle=False) as z:fk=float(z['fk'])
            counts[cls+'_'+pr['call']]+=1
            rows.append(dict(ep=i,family=j['family'],fk=fk,cls=cls,bound=pr['bound'],call=pr['call'],score=rep['partial_score'],
                target=pr['target'],raw=rep['raw_action'],center_crop=rep.get('center'),head_reason=rep.get('head_reason'),
                reference_reason=ref['reply']['reason'],elapsed_ms=now['elapsed_ms'],ref_ms=ref['elapsed_ms'],prefix=dm['prefix_rows'],
                far=dm['farthest_partial_row_end'],drift_m=max(x['max_drift_m'] for x in ep['final_rcm'])))
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            assert a['family']==b['family'];matched={a['cls'],b['cls']}=={'partial','clean'} and abs(a['fk']-b['fk'])<=.15
            p=next((x for x in (a,b) if x['cls']=='partial' and x['bound'] and x['call']=='clean'),None)
            pairs.append(dict(family=a['family'],episodes=[a['ep'],b['ep']],matched=matched,wrong_partial=None if p is None else p['ep'],
                extreme=p is not None and p['score']<=.001))
    except Exception:err=traceback.format_exc()
    clean=process_check();n=sum(p['matched'] and p['wrong_partial'] is not None for p in pairs)
    status='TRAIN_ACQUISITION_OR_LOCK_STOP' if err or not clean['ok'] else ('TRAIN_BOUND_MIMICS_REPRODUCED' if n>=2 else
        'TRAIN_SINGLE_MATCHED_COUNTEREXAMPLE' if n==1 else 'TRAIN_NO_MATCHED_MIMIC')
    put(DEC,dict(status=status,protocol=sha(PROTO),lock=sha(LOCK),rows=rows,pairs=pairs,counts=counts,error=err,cleanup=clean,
        acquisition_error=c['error'],prediction_error=l['error'],qualifying_families=n,evaluation_access=False,online_actions=0))
    put(MAN,dict(status=status,parents=[PARENT,diag.PIN],files={v.KEY(p):sha(p) for p in [*SRC,PROTO,REG,START,CAP,PBEGIN,LOCK,DEC]}))
    print(status,dict(counts),err,sha(MAN))


if __name__=='__main__':
    if sys.argv[1]=='worker':sys.exit(0 if q.acquisition.worker(int(sys.argv[2]),sys.modules[__name__]) else 1)
    {'plan':plan,'capture':capture,'predict':predict,'score':score}[sys.argv[1]]()
