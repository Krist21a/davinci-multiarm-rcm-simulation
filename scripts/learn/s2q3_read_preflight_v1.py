"""Offline first-shot READ composition. Do not use evaluation packets for a preflight."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import os
import subprocess
import sys
import time
from threading import Thread
import traceback

import numpy as np

import s2q2_run_v1_1 as q2
import s2c_preflight_v3_6 as live


v=q2.v
NAME='s2q3_read_preflight_v1'
OUT=q2.OUT.with_name(NAME)
PROTO=q2.PROTO.with_name(NAME+'.json')
REG,TH,START,PRED,DEC,MAN=[OUT/n for n in ('registration.json','threshold_lock.json','started.json','prediction_lock.json','decision.json','delivery_manifest.json')]
PREV=q2.OUT/'delivery_manifest.json'
PIN='6b795ea183af0d230da57d2da67e8ec389613c1a6322f93fabf76b6720c08327'
QM=v.q.OUT/'delivery_manifest.json'
W=Path(__file__).with_name('s2q3_read_adapter_v1.py').resolve()
SRC=[Path(__file__).resolve(),W,v.HERE/'s2c_online_perception_v3_6.py',v.HERE/'s2c_online_perception_v1.py',
     Path(live.__file__),Path(live.runner.__file__),*q2.SRC]
WARM=[528,532]*3


def setup(mode):
    writes={'plan':[REG,PROTO],'threshold':[TH],'run':[START,PRED],'score':[DEC,MAN]}[mode]
    files={'threshold':['calibration_rows.json','heads.npz','train_x.npz','train_x.json','split_index.json','cal_x.json'],
           'run':['split_index.json'],'score':['calibration_rows.json','cal_x.json','cal_predictions.json'],'plan':[]}
    need=[PREV,QM,q2.PROTO,v.q.PROTO,PROTO,REG,*writes,*(q2.OUT/n for n in files[mode])]
    if mode in ('run','score'):need.append(TH)
    if mode=='score':need.extend((START,PRED))
    caps=v.restrict(v.ROOT,v.EXT,need,writes,[OUT] if mode=='plan' else [])
    parent=v.read(v.CHECK(PREV,PIN));qm=v.read(v.CHECK(QM,v.qb.Q1))
    def prior(name):
        p=q2.OUT/name;return v.CHECK(p,parent['files'][v.KEY(p)])
    qspec=v.read(v.CHECK(q2.PROTO,parent['files'][v.KEY(q2.PROTO)]))
    for p,h in qspec['sources'].items():v.CHECK(v.ROOT/p,h)
    js=v.read(v.CHECK(v.q.PROTO,qm['files'][v.KEY(v.q.PROTO)]))['jobs']
    ids=[j['index'] for j in js if j['split']=='calibration']
    assert len(ids)==128 and len({js[i]['family'] for i in ids})==16
    assert all(js[i]['contrast_row']==9 for i in ids+WARM) and all(js[i]['split']=='train' for i in WARM)
    spec=dict(scope='Simulation optical subsystem only, original Q1 training/calibration RGB/noisy depth, no closed-loop station or actuator. Second-view work archived unchanged; no new view or same-color material branch. No evaluation, H1/H2, Q3 gate signing or Q5 action.',
        parent=PIN,q1=v.qb.Q1,sources={v.KEY(p):v.sha(p) for p in SRC},calibration=ids,warm=WARM,
        chain='Unchanged deployed v3.6 worker READ.decide, same-episode uncut READ explicitly committed using the P1 frozen observer replay convention, then unchanged full read_geometry/scale.issue plus unchanged Q2.1 describe including foreground veto, selected CPU-FP32 single head. Reuse one up2 activation and one forward only from the same call, no cached score. Cross-check every score/reject to sealed Q2.1 up to 1e-6. Same exposure target only if target_allowed() true. This is the optical cert decision, not full FSM (no simulated WORK credential).',
        timing='Five frozen synthetic startup warmups then six complete training reference/terminal pairs (3 repeats of predeclared partial/clean pair), reset optical state after EACH pair including last. All 128 first-shot calibration reference and terminal frames timed individually without overlap or retries. Sensor-ready (already decoded archived RGB + noisy metric depth) through wake, shared-memory copy, IPC, READ+head and downstream decision or reference commit ack. Include timeouts; max per frame <=200ms, report p50/p95/max and misses. Neither disk IO nor simulator rendering belongs in sensor-ready time. No bypass of a missing reference, a veto, or the frozen interval. GPU contention: no concurrent sim or other experiment.',
        threshold='Inspect Q2 locked 0.201 weakest partial, counterpart, other bands of family, remaining same-band families, scoreable train row9 in same stratum, temporal head diagnostic. Count recurring low scores at or below that value including equality. Exact packet/score identity; repeated pixels or in-sample training scores not fresh tests. If intact scoreable matched partial and nonoverlapping calibration class extremes, choose sigmoid(midpoint of logits of highest clean and lowest partial) to provide conservative partial-side margin; no optimization sweep. Otherwise retain threshold and report ambiguity. Lock before running pipeline; classify equality as partial, missing as unknown. No new weights.',
        release='Complete all 128, zero false composed targets among 64 partials, nonvacuous at least one original target on a partial and one surviving clean target, no incomplete binding, numerical mismatch or latency >200ms. Report clean composed yield separately; Q3 per-band class gates not thresholds for calibration. On deadline failure engineering-only changes separately versioned; no development data opened. Independent 32-group Q3 only after preflight and separate mechanics experiment complete.')
    if mode!='plan':assert v.read(v.CHECK(PROTO,v.read(REG)['protocol']))==spec
    return caps,prior,qm,spec,js


def plan():
    _,_,_,spec,_=setup('plan')
    assert not PROTO.exists() and not OUT.exists() and v.q.p1.process_check()['ok']
    OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO),parent=PIN))


def threshold():
    _,prior,_,_,_=setup('threshold');rows=v.read(prior('calibration_rows.json'))['rows']
    by=lambda r:r['single']['partial_score']
    parts=[r for r in rows if r['cls']=='partial' and by(r) is not None]
    clean=[r for r in rows if r['cls']=='clean' and by(r) is not None]
    low=min(parts,key=by);old=by(low);high=max(map(by,clean))
    assert low['ep']==764 and old==.20108330249786377 and low['matched']
    cx=v.read(prior('cal_x.json'))['rows'];i=next(i for i,r in enumerate(rows) if r==low)
    assert cx[i]['ep']==low['ep'] and cx[i]['shas'][1]==low['review'] and cx[i]['reasons'][0] is None
    with np.load(prior('heads.npz'),allow_pickle=False) as z:model={k[7:]:z[k] for k in z.files if k.startswith('single_')}
    with np.load(prior('train_x.npz'),allow_pickle=False) as z:xx=z['single']
    tr=v.read(prior('split_index.json'))['train'];meta=v.read(prior('train_x.json'))['rows']
    train=[]
    for x,r,f in zip(xx,tr,meta,strict=True):
        assert (f['set'],f['ep'])==(r['set'],r['ep'])
        if r['set']=='q1' and r['row']==9 and r['band_id']==0 and r['class']=='partial' and np.isfinite(x).all():
            train.append(float(v.heads.sigmoid(v.heads.logits(x[None],model))[0]))
    peers=[by(r) for r in parts if r['ep']!=low['ep'] and r['band_id']==low['band_id']]
    logit=lambda x:np.log(x/(1-x))
    cut=float(1/(1+np.exp(-.5*(logit(old)+logit(high))))) if 0<high<old<1 else old
    v.put(TH,dict(protocol=v.sha(PROTO),parent=PIN,selected='single',old=old,threshold=cut,highest_clean=high,
        next_partial=sorted(map(by,parts))[1],low=low,matched_family=[r for r in rows if r['family']==low['family']],
        same_band_other_partial=dict(n=len(peers),at_or_below=sum(x<=old for x in peers),min=min(peers)),
        same_band_train_partial=dict(n=len(train),at_or_below=sum(x<=old for x in train),min=min(train)),
        calibration_decisions_changed=sum(v.heads.classify(by(r),old)!=v.heads.classify(by(r),cut) for r in rows)))


@contextmanager
def channel():
    p=live.runner.Pipe(0)
    try:
        p.proc=subprocess.Popen([str(v.optical.PY),'-B',str(W),p.mem.name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            text=True,encoding='ascii',bufsize=1,env=dict(os.environ,OPENBLAS_NUM_THREADS='1'))
        def read():
            try:
                for line in p.proc.stdout:p.q.put(line)
            finally:p.q.put(None)
        Thread(target=read,daemon=True).start()
        assert p.receive(180)=={'ready':True,'warmups':5};yield p
    finally:
        p.close();assert p.proc is not None and p.proc.returncode==0


def packet_pair(caps,qm,i):
    folder,rec=v.input_receipt(caps,qm,dict(set='q1',ep=i))
    ix=folder/'sensors.json';caps.add(ix);fs=v.read(v.CHECK(ix,rec['sensors']))
    v.optical.d.review_pair(fs);out=[]
    for j,role in ((1,'review_ref'),(9,'review')):
        f=fs[j];assert (f['role'],f['serial'])==(role,j) and f['file']==f'sensor_{j:03d}.npz'
        caps.add(folder/f['file']);im,z=v.optical.d.algorithm.pixels(folder,f)
        out.append((f,im,z))
    assert all(np.allclose(fs[1][k],fs[9][k],atol=1e-7,rtol=0) for k in ('R','t')) and fs[1]['K']==fs[9]['K']
    return out


def pair(p,pkt,cut):
    assert p.request({'reset':True})=={'reset':True};results=[]
    for f,rgb,z in pkt:
        ref=f['serial']==1
        q=dict(state='READ',epoch=0,tick=f['tick'],reference=ref,K=f['K'],R=f['R'],t=f['t'])
        t0=time.perf_counter_ns();r=live.timed(p.request,p,q,rgb,z)
        valid=(r['action']=='UNCUT') if ref else None
        if ref:assert p.request(dict(commit=valid,tick=f['tick'],state='READ'))==dict(committed=valid)
        prob=r['partial_score'];interval=r.get('interval_mm') or [None,None]
        cert=v.heads.target_allowed(r['action'],*interval,prob,cut) if not ref else False
        elapsed=(time.perf_counter_ns()-t0)/1e6
        results.append(dict(sha=f['sha256'],elapsed_ms=elapsed,reply=r,committed=valid,certificate=cert and elapsed<=200))
    return results


def run():
    caps,_,qm,spec,_=setup('run');th=v.read(TH);assert th['protocol']==v.sha(PROTO)
    assert v.q.p1.process_check()['ok'];v.put(START,dict(protocol=v.sha(PROTO),threshold_sha=v.sha(TH)))
    warm=[];rows=[];err=None
    try:
        with channel() as p:
            for i in WARM:warm.append(dict(ep=i,frames=pair(p,packet_pair(caps,qm,i),th['threshold'])))
            for i in spec['calibration']:
                rows.append(dict(ep=i,frames=pair(p,packet_pair(caps,qm,i),th['threshold'])))
    except Exception:err=traceback.format_exc()
    v.put(PRED,dict(protocol=v.sha(PROTO),start=v.sha(START),warm=warm,rows=rows,error=err,cleanup=v.q.p1.process_check()))
    print('warm/calibration',len(warm),len(rows),err,flush=True)


def score():
    _,prior,_,spec,_=setup('score');p=v.read(PRED);th=v.read(TH);assert p['start']==v.sha(START)
    truth=v.read(prior('calibration_rows.json'))['rows'];cx=v.read(prior('cal_x.json'))['rows']
    counters=Counter();ms=[];bad=[];per=[]
    assert [r['ep'] for r in truth]==spec['calibration']
    for row,tr,meta in zip(p['rows'],truth,cx):
        assert row['ep']==tr['ep']==meta['ep'];ref,now=row['frames'];r=now['reply'];x=r['partial_score'];y=tr['single']['partial_score']
        assert now['sha']==tr['review']==meta['shas'][1] and ref['sha']==meta['shas'][2]
        agree=bool((x is None and y is None and r['head_reason']==meta['reasons'][0]) or
            (x is not None and y is not None and abs(x-y)<=1e-6 and r['head_reason'] is None))
        key=tr['cls'];counters[key]+=1;counters['uncommitted']+=not ref['committed']
        counters['score_mismatch']+=not agree;counters['raw_target_'+key]+=r.get('raw_action')=='TARGET_CERT'
        counters['composed_target_'+key]+=now['certificate'];counters['estimated_'+v.heads.classify(x,th['threshold'])+'_'+key]+=1
        for name,fr in zip(('reference','current'),(ref,now),strict=True):
            ms.append(fr['elapsed_ms'])
            if ms[-1]>200:bad.append(dict(ep=row['ep'],role=name,ms=ms[-1]))
        per.append(dict(ep=row['ep'],cls=key,band=tr['band_id'],agree=agree,estimate=x,allow=now['certificate']))
    complete=not p['error'] and p['cleanup']['ok'] and [r['ep'] for r in p['rows']]==spec['calibration'] and len(p['warm'])==6
    integrity=complete and counters['partial']==counters['clean']==64 and not counters['uncommitted'] and not counters['score_mismatch']
    status=('PREFLIGHT_INCOMPLETE' if not complete else 'PREFLIGHT_LATENCY_FAIL' if bad else 'PREFLIGHT_IDENTITY_FAIL' if not integrity
        else 'PREFLIGHT_CERTIFICATE_FAIL' if counters['composed_target_partial'] or not counters['raw_target_partial'] or not counters['composed_target_clean']
        else 'PREFLIGHT_OPTICAL_OK')
    clean=v.q.p1.process_check();assert clean['ok']
    v.put(DEC,dict(status=status,protocol=v.sha(PROTO),predictions=v.sha(PRED),threshold=v.sha(TH),counts=counters,
        frames=len(ms),timing_percentiles_ms=np.percentile(ms,[50,95,100]).tolist() if ms else None,late=bad,
        low=next((r for r in per if r['ep']==764),None),rows=per,cleanup=clean,error=p['error'],evaluation_access=False))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(f):v.sha(f) for f in [*SRC,PROTO,REG,TH,START,PRED,DEC]}))
    print(status,dict(counters),len(bad),max(ms,default=None),v.sha(MAN))


if __name__=='__main__':{'plan':plan,'threshold':threshold,'run':run,'score':score}[sys.argv[1]]()
