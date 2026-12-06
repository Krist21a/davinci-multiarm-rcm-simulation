"""Single-use Q3 optical development test; prediction and label release are separate processes."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import traceback

import numpy as np

import s2q3_reference_equivalence_v1 as eq


pf=eq.pf
old=pf.old
v=pf.v
NAME='s2q3_development_read_v1'
OUT=pf.OUT.with_name(NAME)
PROTO=pf.PROTO.with_name(NAME+'.json')
REG,START,LOCK,DEC,MAN=[OUT/n for n in ('registration.json','started.json','predictions.json','decision.json','delivery_manifest.json')]
ORACLE_PROTOCOL='8701b460870c035572a480ccd6ddde95685f2feb9c8d528d66ee00e5aa8c2cdb'
SRC=[Path(__file__).resolve(),*pf.SRC,Path(eq.__file__),Path(v.inv.__file__)]


def setup(mode):
    writes={'plan':[PROTO,REG],'predict':[START,LOCK],'score':[DEC,MAN]}[mode]
    need=[eq.PROTO,eq.MAN,eq.DEC,eq.check.MAN,eq.check.DEC,pf.MAN,pf.TH,old.QM,v.q.PROTO,PROTO,REG,*writes]
    if mode=='score':need.extend([START,LOCK])
    caps=v.restrict(v.ROOT,v.EXT,need,writes,[OUT] if mode=='plan' else [])
    v.CHECK(eq.PROTO,ORACLE_PROTOCOL);em=v.read(v.CHECK(eq.MAN,'dbe8cdf5c3de6497686e5a7bbcf114c5f5da4dcc13d8c28908adf4852b52905c'))
    assert em['parent']==eq.PIN and em['files'][v.KEY(eq.PROTO)]==ORACLE_PROTOCOL
    oracle=v.read(v.CHECK(eq.DEC,em['files'][v.KEY(eq.DEC)]));assert oracle['status']=='REFERENCE_REFUSAL_REPRODUCED' and oracle['cleanup']['ok']
    check=v.read(v.CHECK(eq.check.MAN,eq.PIN));review=v.read(v.CHECK(eq.check.DEC,check['files'][v.KEY(eq.check.DEC)]))
    pm=v.read(v.CHECK(pf.MAN,check['parents'][v.KEY(pf.MAN)]));threshold=v.read(v.CHECK(pf.TH,pm['files'][v.KEY(pf.TH)]))
    for f in pf.SRC:v.CHECK(f,pm['files'][v.KEY(f)])
    assert review['metrology']['p50_p95_max_ms'][2]<=200 and review['metrology']['counts']['committed_and_reproduced']==114
    assert review['mechanics']=='RECLOSE_NOT_RELIABLE' and all(g.get('composed_partial',0)==0 for g in review['metrology']['by_band'].values())
    qm=v.read(v.CHECK(old.QM,v.qb.Q1));q1=v.read(v.CHECK(v.q.PROTO,qm['files'][v.KEY(v.q.PROTO)]))
    js=[j for j in q1['jobs'] if j['split']=='evaluation'];assert len(js)==256 and len({j['family'] for j in js})==32
    assert all(j['contrast_row']==9 for j in js)
    spec=dict(parent_preflight=check['parents'][v.KEY(pf.MAN)],prior_refusal=eq.PIN,oracle=v.sha(eq.MAN),q1=v.qb.Q1,
        threshold=threshold['threshold'],threshold_sha=v.sha(pf.TH),sources={v.KEY(p):v.sha(p) for p in SRC},
        episodes=[j['index'] for j in js],families=sorted({j['family'] for j in js}),serials=[1,5,7,9],warm=old.WARM,
        scope='One first-shot development evaluation of the frozen optical composition only, not an online FSM run or qualification. Same locked reference/feature/weight/threshold, shared-memory IPC, wake and startup warmup as preflight; no slat, reclosure, reshoot, retry, second angle, fallback, labels, native-depth use or formal/holdout. Storage decoding before sensor-ready clock. Postcut READ does not update the immutable reference. Report rows 5/7 descriptively; row9 terminal primary. Do not count repeated shutters as unique terminal episodes. Preserve all timeouts and reference failures, all four bands, entire cohort, no replacement.',
        release='User-approved Q3: reference not optically confirmed or timed out -> all dependent predictions UNKNOWN and no permit. Prior PREFLIGHT_IDENTITY_FAIL due to unbound refs kept as failure; independently reproduced stock behavior; only bound cases expected to reproduce cached-score inputs. No assumption all 32 families can bind, no tightening/loosening of frozen optical criteria. Sensor-only worker, source and asset pins, no scorer during prediction; exclusive start receipt and signed-by-hash prediction lock before opening any evaluation edge labels. Missing or corrupt data -> hard stop, do not score partial predictions. No automatic Q4 or project gate signing.',
        gates='Actual 32 partial + 32 clean row9 samples per guide band (all episodes, even excess FK), at least 2 qualified same-family opposite pairs per band with matched history, view and FK <=0.15mm; deficient coverage inconclusive. Each band partial->clean zero (UNKNOWN not an error of this type, not correct recognition); clean head calls >=26/32; no end-to-end partial target; all timed READ calls <=200ms including ref, rows5,7,9, wake, IPC, copy, processing, output binding/decision. Record end-to-end yield separately, not as head clean recall. Target requires frozen READ target and original strict interval and head clean on same exposure. Reference timeout makes episode ineligible even if commit acknowledgment returns late; late current = UNKNOWN. No Q3-side threshold changes. On a failed development gate preserve results and defer revision/P2 review to original plan.')
    if mode!='plan':assert spec==v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
    return caps,qm,js,spec


def plan():
    *_,spec=setup('plan')
    assert not OUT.exists() and not PROTO.exists() and v.q.p1.process_check()['ok']
    OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO),oracle=spec['oracle']))


def exposures(caps,qm,i):
    path,rec=v.input_receipt(caps,qm,dict(set='q1',ep=i))
    idx=path/'sensors.json';caps.add(idx);fs=v.read(v.CHECK(idx,rec['sensors']))
    v.optical.d.review_pair(fs)
    pkt=[]
    for n in (1,5,7,9):
        f=fs[n];assert f['serial']==n and f['role']==('review_ref' if n==1 else 'review') and f['file']==f'sensor_{n:03d}.npz'
        assert f['K']==fs[1]['K'] and all(np.allclose(f[k],fs[1][k],atol=1e-7,rtol=0) for k in ('R','t'))
        caps.add(path/f['file']);pkt.append((f,*v.optical.d.algorithm.pixels(path,f)))
    return pkt


def predict():
    caps,qm,js,sp=setup('predict');assert v.q.p1.process_check()['ok'];v.put(START,dict(protocol=v.sha(PROTO),n=len(js)))
    rows=[];warm=[];err=None;current=None
    try:
        with pf.run.__globals__['channel']() as p:
            for i in old.WARM:warm.append(dict(ep=i,frames=old.pair(p,old.packet_pair(caps,qm,i),sp['threshold'])))
            for j in js:
                current=j['index'];frames=old.pair(p,exposures(caps,qm,current),sp['threshold'])
                bound=frames[0]['committed'] and frames[0]['elapsed_ms']<=200
                for f in frames[1:]:
                    timely=f['elapsed_ms']<=200 and f['reply']['action']!='timeout'
                    f['call']=v.heads.classify(f['reply']['partial_score'],sp['threshold']) if bound and timely else 'unknown'
                    f['certificate']=bool(bound and timely and f['certificate'])
                    assert not f['certificate'] or f['call']=='clean'
                rows.append(dict(ep=current,frames=frames));current=None
                if len(rows)%64==0:print('predicted',len(rows),'of',len(js),flush=True)
    except Exception:err=traceback.format_exc()
    clean=v.q.p1.process_check();ok=not err and clean['ok'] and [r['ep'] for r in rows]==sp['episodes']
    v.put(LOCK,dict(protocol=v.sha(PROTO),start=v.sha(START),complete=bool(ok),rows=rows,warm=warm,error=err,cleanup=clean,
        interrupted=current,unprocessed=sp['episodes'][len(rows):]))
    print('Q3 predictions locked',len(rows),err,v.sha(LOCK),flush=True)


def score():
    caps,qm,js,sp=setup('score');p=v.read(LOCK)
    assert p['protocol']==v.sha(PROTO) and p['start']==v.sha(START)
    counts=defaultdict(Counter);groups=defaultdict(list);per=[];late=[];elapsed=[];paired=Counter();err=None
    try:
        assert p['complete'] and [r['ep'] for r in p['rows']]==sp['episodes'],'incomplete blind lock; cannot open labels'
        for j,pr in zip(js,p['rows'],strict=True):
            i=pr['ep'];band=v.q.BANDS.index(j['guide_band_m'])
            path,receipt=v.input_receipt(caps,qm,dict(set='q1',ep=i))
            ix=path/'packet_hashes.json';caps.add(ix);hs=v.read(v.CHECK(ix,receipt['packets']))
            def edges(n):
                f=hs[n];assert f['serial']==n and f['scorer']==f'scorer/edges_{n:03d}.npz'
                ep=path/f['scorer'];caps.add(ep)
                with np.load(v.CHECK(ep,f['scorer_sha256']),allow_pickle=False) as z:return z['edges']
            base=v.DamageBaseline(edges(0));end_cls=None
            for k,(n,fr) in enumerate(zip(sp['serials'],pr['frames'],strict=True)):
                assert fr['sha']==hs[n]['sha256'];ms=fr['elapsed_ms'];elapsed.append(ms)
                if ms>200:late.append(dict(ep=i,serial=n,ms=ms))
                if k==0:continue
                work,review=edges(n-1),edges(n);assert np.array_equal(work,review)
                row=n;dm=base.score(review);assert v.within_envelope(dm,9)
                cls=v.inv.classification(row,dm['prefix_rows'],dm['farthest_partial_row_end']);cc=counts[(row,band)]
                cc[cls]+=1;cc[cls+'_'+fr['call']]+=1;cc['raw_target_'+cls]+=int(fr['reply']['raw_action']=='TARGET_CERT')
                cc['composed_target_'+cls]+=int(fr['certificate'])
                if n==9:end_cls=cls
                per.append(dict(ep=i,row=row,band=band,cls=cls,head=fr['call'],certificate=fr['certificate'],elapsed_ms=ms))
            me=path/v.q.MECHANICS;caps.add(me)
            with np.load(v.CHECK(me,receipt['mechanics']),allow_pickle=False) as z:
                groups[(j['family'],band)].append((end_cls,float(z['fk']),str(z['history']),z['R'],z['t'],z['K']))
        for (_,b),pair in groups.items():
            a,y=pair
            assert a[2]==y[2] and np.array_equal(a[5],y[5]) and all(np.allclose(a[k],y[k],atol=1e-7,rtol=0) for k in (3,4))
            if abs(a[1]-y[1])<=.15 and {a[0],y[0]}=={'partial','clean'}:paired[b]+=1
        assert len(groups)==128 and len(per)==768 and len(elapsed)==1024
    except Exception:err=traceback.format_exc()
    clean=v.q.p1.process_check();coverage=not err and clean['ok'] and all(counts[9,b]['partial']==counts[9,b]['clean']==32 and paired[b]>=2 for b in range(4))
    terminal=all(not counts[9,b]['partial_clean'] and counts[9,b]['clean_clean']>=26 and not counts[9,b]['composed_target_partial'] for b in range(4))
    status=('Q3_HARD_STOP' if err or not clean['ok'] else 'Q3_INCONCLUSIVE_COVERAGE' if not coverage else
            'Q3_DEVELOPMENT_CRITERIA_MET_UNSIGNED' if terminal and not late else 'Q3_DEVELOPMENT_CRITERIA_NOT_MET')
    v.put(DEC,dict(status=status,protocol=v.sha(PROTO),predictions=v.sha(LOCK),error=err,cleanup=clean,coverage=bool(coverage),
        strata=[dict(row=r,band=b,counts=dict(cc)) for (r,b),cc in sorted(counts.items())],matched=dict(paired),rows=per,late=late,
        n_timed=len(elapsed),p50_p95_max_ms=np.percentile(elapsed,[50,95,100]).tolist() if elapsed else None,
        attempts=1,qualified=False,formal_seeds_used=0,holdout_access=False,online_actions=0))
    v.put(MAN,dict(status=status,oracle=sp['oracle'],files={v.KEY(f):v.sha(f) for f in [*SRC,PROTO,REG,START,LOCK,DEC]}))
    print(status,err,'latency breaches',len(late),'matched',dict(paired),v.sha(MAN),flush=True)


if __name__=='__main__':{'plan':plan,'predict':predict,'score':score}[sys.argv[1]]()
