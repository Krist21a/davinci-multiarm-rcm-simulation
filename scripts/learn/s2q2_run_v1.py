"""Q2: paired training, sensor-only calibration predictions, then calibration-only labels."""
import base64
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import s2o1_local_v1_5 as optical
from s2o1_temporal_io_v1_4 import restrict
import s2q1_pilot_v1 as q
import s2q1_train_inventory_v1 as inv
import s2q1b_gradient_v1 as qb
import s2q2_fit_v1 as heads
import s2q2_pipe_v1 as pipe
from seam_damage_v2 import DamageBaseline, within_envelope


ROOT,EXT=q.ROOT,q.EXT
NAME='s2q2_partial_heads_v1'
OUT=q.OUT.with_name(NAME)
PROTO=q.PROTO.with_name(NAME+'.json')
REG=OUT/'registration.json'
INDEX=OUT/'split_index.json'
HERE=Path(__file__).resolve().parent
WORKER=HERE/'s2q2_optics_v1.py'
DATA={'q1':q.STORE,'q1b':qb.STORE}
PARENTS={q.OUT/'delivery_manifest.json':qb.Q1,inv.MAN:qb.PARENT,qb.MANIFEST:'8e3d8717a62bd4bf3570d6650e202e691ab516b93638eaaf0e41a31dff477abb'}
SRC=list(dict.fromkeys([Path(__file__).resolve(),WORKER,Path(heads.__file__),Path(pipe.__file__),
    *optical.SRC,Path(q.__file__),Path(qb.__file__),Path(inv.__file__),HERE/'s2u3b_slit_reader_v5.py',
    HERE/'s2u3b1_planes.py',HERE/'s2u3b1_scale.py',HERE/'s2u3a_detector_world_b.py',HERE/'slit_lip_track_net.py',
    HERE/'slit_lip_track_net_v3.py',Path(sys.modules[DamageBaseline.__module__].__file__)]))
CHECK,KEY,read,sha,put=q.CHECK,q.KEY,q.read,q.sha,q.put
WRITES={'plan':(PROTO,REG,INDEX),'trainx':(OUT/'train_x.npz',OUT/'train_x.json'),
        'fit':(OUT/'heads.npz',OUT/'fit.json'),'calx':(OUT/'cal_x.npz',OUT/'cal_x.json'),
        'predict':(OUT/'cal_predictions.json',),'calibrate':(OUT/'calibration_rows.json',OUT/'decision.json',OUT/'delivery_manifest.json')}
PRE={'plan':(),'trainx':(),'fit':('trainx',),'calx':('fit',),'predict':('calx','fit'),
     'calibrate':('trainx','fit','calx','predict')}


def common(mode):
    req=[*PARENTS,PROTO,REG,INDEX,*WRITES[mode],*[p for s in PRE[mode] for p in WRITES[s]]]
    if mode=='plan':req.extend([inv.TABLE,qb.TABLE,q.PROTO,qb.PROTO,optical.ASSET,optical.BUNDLE,qb.DECISION])
    if mode=='calibrate':req.append(q.PROTO)
    caps=restrict(ROOT,EXT,req,WRITES[mode],[OUT] if mode=='plan' else [])
    manifests=[read(CHECK(p,d)) for p,d in PARENTS.items()]
    assert [m['status'] for m in manifests]==['Q1_ACQUIRED_LABELS_UNOPENED','Q1_INCONCLUSIVE_TRAIN_PAIRS','Q1B_TRAIN_PAIRS_AVAILABLE']
    assert manifests[2]['q1']==manifests[1]['acquisition_manifest']==qb.Q1 and manifests[2]['parent']==qb.PARENT
    index=None
    if mode!='plan':
        reg=read(REG);spec=read(CHECK(PROTO,reg['protocol']));index=read(CHECK(INDEX,spec['split_index']))
        assert spec['sources']=={KEY(p):sha(p) for p in SRC} and spec['parent_manifests']=={KEY(p):v for p,v in PARENTS.items()}
        if mode in ('trainx','calx','calibrate'):
            allowed={(r['set'],r['ep']) for r in index['train' if mode=='trainx' else 'cal']}
            def guard(event,args):
                if event not in ('open','os.listdir','os.scandir') or not isinstance(args[0],(str,bytes,os.PathLike)):return
                p=Path(os.path.abspath(os.fsdecode(args[0])))
                for name,root in DATA.items():
                    if not p.is_relative_to(root):continue
                    rel=p.relative_to(root).parts
                    if not rel or not rel[0].startswith('ep') or not rel[0][2:].isdigit() or (name,int(rel[0][2:])) not in allowed:
                        raise PermissionError('unreleased physical episode')
                    if p.name=='episode.json' or (mode!='calibrate' and ('scorer' in rel or p.name in ('packet_hashes.json',q.MECHANICS))):
                        raise PermissionError('private scorer/episode data denied')
            sys.addaudithook(guard)
    return caps,manifests,index


def plan():
    _,(m1,mt,mb),_=common('plan')
    assert not OUT.exists() and not PROTO.exists() and q.p1.process_check()['ok']
    CHECK(optical.ASSET,optical.NET_PIN);CHECK(optical.BUNDLE,'d29fc259917afd3376565f631a110f292dc032f8bbeb495e5f77e0b6a5a87690')
    assert read(CHECK(qb.DECISION,mb['files'][KEY(qb.DECISION)]))['coverage_passed']
    a=read(CHECK(inv.TABLE,mt['files'][KEY(inv.TABLE)]));b=read(CHECK(qb.TABLE,mb['files'][KEY(qb.TABLE)]))
    jobs={k:read(CHECK(f,m['files'][KEY(f)]))['jobs'] for k,f,m in (('q1',q.PROTO,m1),('q1b',qb.PROTO,mb))}
    by={(r['episode'],r['row']):r for r in a['rows']};train=[];cal=[]
    def add(name,pair,g,band,row,members,values):
        for label in ('partial','clean'):
            i=values[label];r=members[i];j=jobs[name][i]
            assert r['cls']==label and j['split']=='train' and j['family']==g and j['guide_band_m']==band and j['contrast_row']==row
            train.append(dict(set=name,ep=i,row=row,band_id=q.BANDS.index(band),pair=pair,family=g,
                previous=r['previous_review'],current=r['review'],**{'class':label}))
    for p in a['pairs']:
        add('q1',f"q1:{p['family']}:{q.BANDS.index(p['band'])}",p['family'],p['band'],p['row'],
            {p[k]:by[p[k],p['row']] for k in ('partial','clean')},p)
    for p in b['families']:
        if p['selected'] is None:continue
        add('q1b',f"q1b:{p['family']}",p['family'],p['band'],p['row'],{r['episode']:r for r in p['members']},p['selected'])
    train.sort(key=lambda r:(r['set'],r['ep']))
    for j in jobs['q1']:
        if j['split']=='calibration':
            assert j['contrast_row']==9
            cal.append(dict(set='q1',ep=j['index'],row=9,band_id=q.BANDS.index(j['guide_band_m']),family=j['family']))
    assert len(train)==len({(r['set'],r['ep']) for r in train})==332 and Counter(r['row'] for r in train)=={5:32,7:48,9:252}
    assert len({r['pair'] for r in train})==166 and len(cal)==128 and len({r['family'] for r in cal})==16
    assert {r['family'] for r in train}.isdisjoint(r['family'] for r in cal)
    OUT.mkdir();put(INDEX,dict(train=train,cal=cal))
    put(PROTO,dict(stage='Q2 head development and calibration ONLY on the non-anatomical PBD sheet',
        parent_manifests={KEY(p):v for p,v in PARENTS.items()},sources={KEY(p):sha(p) for p in SRC},
        split_index=sha(INDEX),slit_pin=optical.NET_PIN,head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        input='One training positive and negative from each of the sealed 166 pairs; all 128 row-9 Q1 calibration episodes, not just matched ones. Observer receives strictly previous/current REVIEW noisy RGB-D crops and focal only. Same pose and camera intrinsics, immediately preceding bite. No native depth, seeds, row/group, FK, structural truth, file IDs, or opposite-pair image. No evaluation packet, evaluation label, simulation, online control or formal seeds.',
        optics='Frozen HD slit_v5 asset, eval mode, TF32/autocast off. Current branch calls frozen forward with its own image as reference so it has NO prior input. Same for previous. Frozen aperture validates visible lips/apex, opposing banks, foreground and depth; midpoint-to-apex <=6*f/457.2, 4px disk tool veto, complete local ROI. Missing aperture or unusable ROI -> UNKNOWN. Depth validity is a measured input; missing endpoint depth is not imputed as structural evidence. This veto-head branch is separate from the original frozen READ algorithm and cannot loosen it.',
        features='Current: 64 channels of frozen up2 current tile pooled 2x2 over an 8x8 feature patch around lip midpoint; 32x32 native RGB, centered noisy depth residual x250 clipped +/-1 (zero for invalid), explicit validity, 4x4 block means. 576 floats. Temporal: same current plus current-minus-previous independently localized descriptors, plus registered same-current-pixel 32x32 RGB differences, common-valid clipped depth differences and both validity channels, total 1536. Previous evidence required for temporal only; no fallback.',
        fit='Each head trains only its complete optical pairs; failures retained in all denominators. At least two complete pairs for numerical fitting, otherwise no model. Per-coordinate train-only FP32 centering and SD floor .05, clipping +/-6. One 32-unit tanh hidden layer -> partial logit, sigmoid partial score (not a certified posterior). Full-batch 160 Adam steps, lr .003, betas .9/.999, eps 1e-8, fixed seeds 42131/42132. Equal class weights, target row weights 1:1:2 for 5:7:9, balance populated guide bands within row and pairs within band. Weighted binary cross entropy + .25 softplus(clean-minus-partial logit) + .0005 squared weight penalty, no augmentation, validation gradients, early stop or tuning.',
        calibration='Freeze both heads, predict all calibration raw scores before reading independent calibration edges. Select largest global partial-probability threshold with zero observed partial->clean among scoreable calibration partials (minimum observed partial score). Equality vetoes. Never grant for missing evidence; UNKNOWN not counted correct. Need >=2 actual FK-matched opposite pairs and at least one scoreable partial per band to establish a threshold. Choose among eligible variants by worst-band all-episode clean recall, then total clean correct, then worst-band partial recall, then single on tie. Report both variants, matched and all strata, other classes, unknowns and scores. Zero calibration misses by construction, not independent evidence. No Q3 labels. Report which variants meet descriptive 80%/80% by band without retuning or signing a project gate.',
        timing='Record every synchronized optical compute time (including first), combined worker round-trip and head-only CPU FP32 time. These offline timings are NOT complete READ+new-head online latency. Classifier output is veto-only; application still requires frozen same-exposure target and original interval (width <=.50 mm and 8.5<lo<=hi<10.5). Q3 must test composed pipeline and <=200 ms, and freeze predictions before independent scoring.',
        no_M7=True,holdout_access=False,new_simulation_episodes=0,online_attempts=0))
    put(REG,dict(protocol=sha(PROTO),index=sha(INDEX),parents=list(PARENTS.values())))


def input_receipt(caps,m,r):
    folder=DATA[r['set']]/f"ep{r['ep']:03d}";p=folder/'receipt.json';caps.add(p)
    rec=read(CHECK(p,m['episode_receipts'][str(r['ep'])]))
    assert (rec['index'],rec['outcome'],rec['attempt'],rec['frames'])==(r['ep'],'complete',1,10)
    return folder,rec


def pixels_for(caps,m,r):
    folder,rec=input_receipt(caps,m,r)
    idx=folder/'sensors.json';caps.add(idx);fs=read(CHECK(idx,rec['sensors']))
    optical.d.review_pair(fs)
    now=2*(1+q.ROWS.index(r['row']))+1
    a,b=fs[now-2],fs[now];assert a['role']==b['role']=='review' and a['tick']<b['tick']
    assert np.array_equal(a['K'],b['K']) and all(np.allclose(a[k],b[k],rtol=0,atol=1e-7) for k in ('R','t'))
    if 'previous' in r:assert (a['sha256'],b['sha256'])==(r['previous'],r['current'])
    imgs=[]
    for f in (a,b):
        caps.add(folder/f['file']);rgb,z=optical.d.algorithm.pixels(folder,f)
        imgs.append((rgb[224:736,384:896],z[224:736,384:896]))
    return b['K'][2],imgs,[a['sha256'],b['sha256']]


def extract(mode):
    caps,(m1,_,mb),index=common(mode);records=index['train' if mode=='trainx' else 'cal']
    if mode=='calx':
        assert read(OUT/'fit.json')['weights']==sha(OUT/'heads.npz')
    arr=[np.full((len(records),size),np.nan,np.float32) for size in heads.DIMS];rows=[]
    with pipe.channel(optical.PY,WORKER) as request:
        for i,r in enumerate(records):
            focal,imgs,hashes=pixels_for(caps,m1 if r['set']=='q1' else mb,r)
            t=time.perf_counter_ns();v=request(focal,imgs);wall=(time.perf_counter_ns()-t)/1e6
            assert len(v['features'])==len(v['reasons'])==len(v['compute_ms'])==2
            assert all(np.isfinite(ms) and ms>=0 for ms in v['compute_ms'])
            for j,(s,reason) in enumerate(zip(v['features'],v['reasons'],strict=True)):
                if s is None:assert isinstance(reason,str) and reason
                else:
                    a=np.frombuffer(base64.b64decode(s,validate=True),dtype='<f4');assert a.shape==(heads.DIMS[j],)
                    assert np.isfinite(a).all() and reason is None;arr[j][i]=a
            rows.append(dict(set=r['set'],ep=r['ep'],row=r['row'],shas=hashes,reasons=v['reasons'],compute_ms=v['compute_ms'],roundtrip_ms=wall))
            if (i+1)%64==0:print(mode,i+1,'/',len(records),flush=True)
    data,lock=WRITES[mode]
    with data.open('xb') as out:np.savez_compressed(out,**dict(zip(heads.NAMES,arr,strict=True)))
    put(lock,dict(protocol=sha(PROTO),index=sha(INDEX),features=sha(data),worker_exited=True,rows=rows))


def features(mode,records):
    data,lock=WRITES[mode];meta=read(lock);rs=meta['rows']
    assert meta['protocol']==sha(PROTO) and meta['index']==sha(INDEX) and meta['worker_exited'] and len(rs)==len(records)
    for a,b in zip(rs,records,strict=True):assert all(a[k]==b[k] for k in ('set','ep','row'))
    with np.load(CHECK(data,meta['features']),allow_pickle=False) as z:
        x={n:z[n] for n in heads.NAMES}
    for j,(n,dim) in enumerate(zip(heads.NAMES,heads.DIMS,strict=True)):
        v=np.array([r['reasons'][j] is None for r in rs])
        assert x[n].shape==(len(rs),dim) and x[n].dtype==np.float32 and np.isfinite(x[n][v]).all() and np.isnan(x[n][~v]).all()
    return x,rs


def fit():
    _,_,index=common('fit');rs=index['train'];xs,_=features('trainx',rs);params={};used={}
    assert os.environ.get('OPENBLAS_NUM_THREADS')=='1'
    for j,name in enumerate(heads.NAMES):
        m,ids,loss=heads.fit(xs[name],rs,j)
        params.update({name+'_'+k:v for k,v in m.items()})
        used[name]=dict(complete_pairs=len(ids),pairs=ids,scoreable_members=int(np.isfinite(xs[name]).all(1).sum()),
            strata={f'{row}:{b}':sum(r['class']=='partial' and r['row']==row and r['band_id']==b and r['pair'] in ids for r in rs)
                    for row in (5,7,9) for b in range(4)},fitted=bool(m),objective_first_last=loss)
    w,f=WRITES['fit']
    with w.open('xb') as out:np.savez(out,**params)
    put(f,dict(protocol=sha(PROTO),index=sha(INDEX),train_lock=sha(WRITES['trainx'][1]),weights=sha(w),original_pairs=166,heads=used))


def predict():
    _,_,index=common('predict');rs=index['cal'];xs,_=features('calx',rs);weights,f=WRITES['fit'];trained=read(f)
    assert trained['protocol']==sha(PROTO) and os.environ.get('OPENBLAS_NUM_THREADS')=='1'
    scores={};timing={}
    with np.load(CHECK(weights,trained['weights']),allow_pickle=False) as z:
        for name in heads.NAMES:
            m={k[len(name)+1:]:z[k] for k in z.files if k.startswith(name+'_')}
            assert bool(m)==trained['heads'][name]['fitted']
            scores[name]=[];timing[name]=[]
            for x in xs[name]:
                t=time.perf_counter_ns()
                prob=float(heads.sigmoid(heads.logits(x[None],m))[0]) if m and np.isfinite(x).all() else None
                timing[name].append((time.perf_counter_ns()-t)/1e6);scores[name].append(prob)
            assert all(v is None or 0<=v<=1 for v in scores[name])
    put(WRITES['predict'][0],dict(protocol=sha(PROTO),fit=sha(f),features=sha(WRITES['calx'][1]),scores=scores,head_ms=timing))


def cal_labels(caps,manifest,records):
    rows=[];groups={}
    for i,r in enumerate(records):
        folder,rec=input_receipt(caps,manifest,r)
        p=folder/'packet_hashes.json';caps.add(p);refs=read(CHECK(p,rec['packets']))
        assert len(refs)==10
        tables=[]
        for j in (0,8,9):
            f=refs[j];assert f['serial']==j and f['scorer']==f'scorer/edges_{j:03d}.npz'
            p=folder/f['scorer'];caps.add(p)
            with np.load(CHECK(p,f['scorer_sha256']),allow_pickle=False) as z:tables.append(z['edges'])
        assert np.array_equal(tables[1],tables[2]);d=DamageBaseline(tables[0]).score(tables[2]);assert within_envelope(d,9)
        pre,far=d['prefix_rows'],d['farthest_partial_row_end'];cls=inv.classification(9,pre,far)
        p=folder/q.MECHANICS;caps.add(p)
        with np.load(CHECK(p,rec['mechanics']),allow_pickle=False) as z:
            vals=(i,float(z['fk']),str(z['history']),z['K'],z['R'],z['t'])
        groups.setdefault((r['family'],r['band_id']),[]).append(vals)
        rows.append(dict(r,cls=cls,prefix=pre,farthest_touched=far,matched=False,review=refs[9]['sha256']))
    assert len(groups)==64
    for a,b in groups.values():
        assert a[2]==b[2] and np.array_equal(a[3],b[3]) and all(np.allclose(a[k],b[k],atol=1e-7,rtol=0) for k in (4,5))
        if abs(a[1]-b[1])<=.15 and {rows[a[0]]['cls'],rows[b[0]]['cls']}=={'partial','clean'}:
            rows[a[0]]['matched']=rows[b[0]]['matched']=True
    return rows


def counts(rows,pred,band,cls,matched):
    obs=[p for r,p in zip(rows,pred,strict=True) if r['band_id']==band and r['cls']==cls and (not matched or r['matched'])]
    n=len(obs);c=obs.count(cls);u=obs.count('unknown')
    return dict(n=n,correct=c,unknown=u,wrong=n-c-u,recall=c/n if n else None)


def calibrate():
    caps,(m1,_,_),index=common('calibrate')
    f=read(OUT/'fit.json');pred=read(WRITES['predict'][0]);lock=read(WRITES['calx'][1])
    assert f['weights']==sha(WRITES['fit'][0]) and f['train_lock']==sha(WRITES['trainx'][1])
    assert pred['fit']==sha(OUT/'fit.json') and pred['features']==sha(WRITES['calx'][1]) and pred['protocol']==sha(PROTO)
    js=read(CHECK(q.PROTO,m1['files'][KEY(q.PROTO)]))['jobs'];rs=index['cal']
    assert len(rs)==128 and [r['ep'] for r in rs]==[j['index'] for j in js if j['split']=='calibration']
    rows=cal_labels(caps,m1,rs)
    assert all(r['ep']==s['ep'] and r['review']==s['shas'][1] for r,s in zip(rows,lock['rows'],strict=True))
    report={};ranks={};original_pair_gate=all(sum(r['matched'] and r['cls']=='partial' and r['band_id']==b for r in rows)>=2 for b in range(4))
    for j,name in enumerate(heads.NAMES):
        probs=pred['scores'][name]
        ok=original_pair_gate and all(any(r['band_id']==b and r['cls']=='partial' and p is not None
            for r,p in zip(rows,probs,strict=True)) for b in range(4))
        cut=min(p for r,p in zip(rows,probs,strict=True) if p is not None and r['cls']=='partial') if ok else None
        calls=[heads.classify(p,cut) for p in probs];strata=[]
        for b in range(4):
            strata.append(dict(band=q.BANDS[b],**{s:{c:counts(rows,calls,b,c,matched) for c in ('partial','clean')}
                for s,matched in (('all',False),('matched',True))}))
        if ok:
            assert all(s['all']['partial']['wrong']==0 for s in strata)
            ranks[name]=(min(s['all']['clean']['recall'] for s in strata),sum(s['all']['clean']['correct'] for s in strata),
                min(s['all']['partial']['recall'] for s in strata),int(name=='single'))
        descriptive=bool(ok and all((s[d][c]['recall'] or 0)>=.80 for s in strata for d in ('all','matched') for c in ('partial','clean')))
        compute=np.array([r['compute_ms'][j] for r in lock['rows']]);head_ms=np.array(pred['head_ms'][name])
        unknown=Counter(r['reasons'][j] or 'unfitted_or_no_threshold' for r,c in zip(lock['rows'],calls,strict=True) if c=='unknown')
        report[name]=dict(threshold=cut,eligible=ok,calibration_80_80=descriptive,strata=strata,unknown_reasons=dict(unknown),
            compute_ms_p95=float(np.percentile(compute,95)),compute_ms_max=float(compute.max()),
            head_ms_p95=float(np.percentile(head_ms,95)),head_ms_max=float(head_ms.max()))
        for r,p,c in zip(rows,probs,calls,strict=True):r[name]=dict(partial_score=p,call=c)
    selected=max(ranks,key=ranks.get) if ranks else None
    status='Q2_CALIBRATION_INCONCLUSIVE' if selected is None else (
        'Q2_CANDIDATE_CALIBRATED' if report[selected]['calibration_80_80'] else 'Q2_CALIBRATED_WEAK_DEVELOPMENT_SIGNAL')
    cleanup=q.p1.process_check();assert cleanup['ok']
    label,out,manifest=WRITES['calibrate'];put(label,dict(prediction_lock=sha(WRITES['predict'][0]),rows=rows))
    put(out,dict(status=status,protocol=sha(PROTO),weights=f['weights'],fit_pairs={k:v['complete_pairs'] for k,v in f['heads'].items()},
        predictions=sha(WRITES['predict'][0]),calibration_table=sha(label),selected=selected,variants=report,
        calibration_classes=dict(Counter(r['cls'] for r in rows)),matched_pairs=sum(r['matched'] for r in rows)//2,
        pipe_roundtrip_ms_p95=float(np.percentile([r['roundtrip_ms'] for r in lock['rows']],95)),
        evaluation_access=False,online_attempts=0,new_simulation_episodes=0,P1_qualified=False,
        full_READ_veto_latency_measured=False,qualified_for_control=False,holdout_access=False,no_M7=True,cleanup=cleanup))
    files=[*SRC,*[p for vs in WRITES.values() for p in vs if p!=manifest]]
    put(manifest,dict(status=status,files={KEY(p):sha(p) for p in files},parent=PARENTS[qb.MANIFEST],parent_manifests=list(PARENTS.values()),
        weights=f['weights'],frozen_slit=optical.NET_PIN,evaluation_access=False,holdout_access=False,no_M7=True))
    print(status,selected,sha(manifest),flush=True)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ('trainx','calx'):extract(mode)
    else:{'plan':plan,'fit':fit,'predict':predict,'calibrate':calibrate}[mode]()
