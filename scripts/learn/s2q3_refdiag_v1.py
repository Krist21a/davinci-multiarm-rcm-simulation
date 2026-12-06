"""Two disjoint offline questions on released data, not a revision or development test."""
from collections import Counter
from pathlib import Path
import os
import sys
import traceback

import numpy as np

import render_twin_unprinted as twin
import s2q3_read_preflight_v1_1 as pf
from s2q2_pipe_v1 import channel


v=pf.v
old=pf.old
NAME='s2q3_refdiag_v1'
OUT=pf.OUT.with_name(NAME)
PROTO=pf.PROTO.with_name(NAME+'.json')
REG,START,LOCK,DEC,MAN=[OUT/n for n in ('registration.json','started.json','optical_lock.json','decision.json','delivery_manifest.json')]
W=v.HERE/'s2q3_refdiag_worker_v1.py'
SRC=[Path(__file__).resolve(),W,v.HERE/'s2q3_refdiag_tap_v1.py',Path(twin.__file__),v.HERE/'s2q2_pipe_v1.py',*pf.SRC]
PIN='d537c61e6afa0251d81ae667c1f8b2ef188c8c930199cdb0f3f8bba16e7645f7'
OFF=[10000000000,20000000000,30000000000]


def setup(mode):
    writes={'plan':[PROTO,REG],'predict':[START,LOCK],'score':[DEC,MAN]}[mode]
    need=[pf.MAN,pf.TH,old.PREV,old.QM,v.q.PROTO,PROTO,REG,*writes]
    if mode=='score':need.extend([LOCK,START,pf.PRED,old.q2.OUT/'calibration_rows.json',
        old.q2.INDEX,old.q2.OUT/'train_x.npz',old.q2.OUT/'heads.npz'])
    caps=v.restrict(v.ROOT,v.EXT,need,writes,[OUT] if mode=='plan' else [])
    m=v.read(v.CHECK(pf.MAN,PIN));t=v.read(v.CHECK(pf.TH,m['files'][v.KEY(pf.TH)]))
    q2=v.read(v.CHECK(old.PREV,old.PIN));qm=v.read(v.CHECK(old.QM,v.qb.Q1))
    js=v.read(v.CHECK(v.q.PROTO,qm['files'][v.KEY(v.q.PROTO)]))['jobs']
    cohort=[j for j in js if j['split']=='calibration' or (j['split']=='train' and j['contrast_row']==9 and j['guide_band_m']==.0005)]
    assert len(cohort)==192 and len({j['family'] for j in cohort})==48 and all(j['contrast_row']==9 for j in cohort)
    spec=dict(parent=PIN,previous_head=old.PIN,q1=v.qb.Q1,pins={v.KEY(p):v.sha(p) for p in SRC},episodes=[j['index'] for j in cohort],
        threshold=t['threshold'],stress_tail=.001,seed_offsets=OFF,
        scope='No Q3 packets, outcomes or manifests, no holdout, no new family, no second view, no motion, no weights/threshold/gate change. Calibration: all 128 row9 episodes, count references once per identical hash. Training: all 64 original row9 band1 episodes irrespective of matched-pair selection. Read only same-episode serial1 and serial9. Check packet hash, camera identity, original full-image noise recreation exactly. No label-dependent sampling. All sensor calls locked before reading calibration/fit labels.',
        reference='Frozen slit self-reference and unchanged read_geometry(..., work=False, prior=None) intact predicate. Passive return-frame operand witness, reconstruct both native crop centerline tests without altering outcome; identify missing stations, unsupported banks, off-image, wrong semantic class, depth zero or >2mm violation (overlaps allowed). Scorer-only compare native depth at those exact pixels to SAME predicted plane. No native depth input to optics. Deduplicate baseline and intervention by hash. On each of three prespecified same-state noise redraws, repeat entire reference forward with current unchanged and report regain AND new losses. RGB, original camera, valid mask and sigma fixed. These are stress controls, not new physical exposures, not an any-pass reference policy.',
        partial='Always retain the actual frozen uncut reference prerequisite. Separate third arm: fix the original reference, vary only terminal depth noise at original sigma for all three offsets. No fallback and no filling; freeze calls before independent terminal classes. Count near-tail <=0.001, all false cleans below locked cut, UNKNOWN and scored, reference-bound and branch-veto denominators, separately by split/class. Count unique episodes/families as well as redraws. No use of the development errors as samples. Exact baseline compare to prior cal reference bindings, scores/rejects and train Q2 features when bound. Missing evidence or identity discrepancy is a hard stop. Stress does not provide independent accuracy.',
        decision='No revision on diagnostics alone. If at least two distinct train families show a genuinely bound wrong-clean partial in original or terminal-only stress, suggest a training-side comparison on frozen pixels to matched clean controls; if not, report limited support and recommend a fresh train-only cohort, not another evaluation run. Reference proposal only if witness has a specific failure mode; no accepting a failed reference or counting a repeated draw as independent.')
    if mode!='plan':assert spec==v.read(v.CHECK(PROTO,v.read(REG)['protocol']))
    return caps,qm,cohort,spec,m,q2


def plan():
    _,_,_,spec,*_=setup('plan')
    assert not OUT.exists() and not PROTO.exists() and v.q.p1.process_check()['ok']
    OUT.mkdir();v.put(PROTO,spec);v.put(REG,dict(protocol=v.sha(PROTO)))


def crops(caps,qm,j):
    folder,rec=v.input_receipt(caps,qm,dict(set='q1',ep=j['index']))
    idx=folder/'sensors.json';caps.add(idx);fs=v.read(v.CHECK(idx,rec['sensors']));v.optical.d.review_pair(fs)
    assert fs[1]['K']==fs[9]['K'] and all(np.allclose(fs[1][k],fs[9][k],atol=1e-7,rtol=0) for k in ('R','t'))
    packet=[];native=None
    for n in (1,9):
        f=fs[n];assert f['serial']==n and f['file']==f'sensor_{n:03d}.npz'
        path=folder/f['file'];caps.add(path)
        with np.load(v.CHECK(path,f['sha256']),allow_pickle=False) as z:im,raw,measured,k=(z[a] for a in ('rgb','native_depth','depth','K'))
        assert np.array_equal(k,f['K'])
        sl=np.s_[224:736,384:896];draws=[]
        for off in [0,*OFF]:
            rgb,d,valid=twin.make_stream_rgbd(im,raw,k,j['sigma_m'],j['rgbd_seed_base']+n+off)
            assert np.array_equal(rgb,im) and np.array_equal(valid,measured>0)
            if off==0:assert np.array_equal(d,measured)
            draws.append((im[sl],d[sl].copy()))
        packet.append(draws)
        if n==1:native=raw
    return packet,native,fs


def predict():
    caps,qm,js,spec,*_=setup('predict');assert v.q.p1.process_check()['ok']
    v.put(START,dict(protocol=v.sha(PROTO)));rows=[];error=None
    try:
        with channel(v.optical.PY,W) as ask:
            for job in js:
                (ref,term),raw,fs=crops(caps,qm,job);calls=[]
                for u,t in [(0,0),*[(n,0) for n in range(1,4)],*[(0,n) for n in range(1,4)]]:
                    r=ask(fs[1]['K'][2],[ref[u],term[t]])
                    for pixel in r['witness']['bad']:
                        x,y=pixel['x'],pixel['y'];assert pixel['depth']==ref[u][1][y-224,x-384]
                        pixel['native_scorer_only']=float(raw[y,x])
                    calls.append(r)
                rows.append(dict(ep=job['index'],ref=fs[1]['sha256'],current=fs[9]['sha256'],calls=calls))
                if len(rows)%32==0:print('locked in memory',len(rows),flush=True)
    except Exception:error=traceback.format_exc()
    v.put(LOCK,dict(protocol=v.sha(PROTO),start=v.sha(START),rows=rows,error=error,cleanup=v.q.p1.process_check()))
    print('lock',len(rows),error,v.sha(LOCK))


def tally(rs):
    p=[s for s in rs if s is not None]
    return dict(n=len(rs),scoreable=len(p),unknown=len(rs)-len(p),minimum=min(p) if p else None,
        extreme=sum(s<=.001 for s in p))


def score():
    _,_,js,spec,pm,m=setup('score');cut=spec['threshold']
    def prior(p):return v.CHECK(p,m['files'][v.KEY(p)])
    lock=v.read(LOCK);assert lock['protocol']==v.sha(PROTO) and lock['start']==v.sha(START)
    out={};error=None
    try:
        assert not lock['error'] and lock['cleanup']['ok'] and [r['ep'] for r in lock['rows']]==spec['episodes']
        cal={r['ep']:r for r in v.read(prior(old.q2.OUT/'calibration_rows.json'))['rows']}
        pfrows={r['ep']:r for r in v.read(v.CHECK(pf.PRED,pm['files'][v.KEY(pf.PRED)]))['rows']}
        train={};index=v.read(prior(old.q2.INDEX))['train']
        with np.load(prior(old.q2.OUT/'train_x.npz'),allow_pickle=False) as a:xx=a['single']
        with np.load(prior(old.q2.OUT/'heads.npz'),allow_pickle=False) as a:head={k[7:]:a[k] for k in a.files if k.startswith('single_')}
        for r,x in zip(index,xx,strict=True):
            if r['set']=='q1' and r['row']==9 and r['band_id']==1:
                train[r['ep']]=(r['class'],float(v.heads.sigmoid(v.heads.logits(x[None],head))[0]) if np.isfinite(x).all() else None,r['current'])
        # The matched Q2 feature index may omit FK-ineligible pairs. Get their
        # labels from the complete released training inventory, never from phase.
        assert all(j['index'] in train for j in js if j['split']=='train'),'training index incomplete'
        groups={};slices={};hard=[]
        for j,row in zip(js,lock['rows'],strict=True):
            i=j['index'];split=j['split'];calls=row['calls'];base=calls[0]
            if split=='train':cls,expected,current=train[i];assert row['current']==current
            else:
                anchor=pfrows[i]['frames'];cls=cal[i]['cls'];expected=anchor[1]['reply']['partial_score']
                assert base['uncut']==anchor[0]['committed'] and (row['ref'],row['current'])==(anchor[0]['sha'],anchor[1]['sha'])
            if base['uncut'] or split=='calibration':
                assert (base['score'] is None and expected is None) or (base['score'] is not None and expected is not None and abs(base['score']-expected)<=1e-6)
            assert all(x['uncut']==base['uncut'] and x['witness']==base['witness'] for x in calls[4:])
            reftrace=[(x['uncut'],x['witness']) for x in calls[:4]]
            group=groups.setdefault((split,row['ref']),reftrace);assert reftrace==group
            vals=slices.setdefault((split,cls),[[],[]]);vals[0].append(base);vals[1].extend(calls[4:])
            if cls=='partial':
                for n,x in enumerate([base,*calls[4:]]):
                    if x['score'] is not None and x['score']<cut:
                        hard.append(dict(split=split,ep=i,family=j['family'],draw=n,score=x['score'],center=x['center']))
        out['head']={};out['reference']={}
        for (sp,cl),sets in slices.items():
            out['head'][sp+'_'+cl]=[dict(tally([x['score'] for x in vs]),bound=sum(x['uncut'] for x in vs),
                calls=dict(Counter(v.heads.classify(x['score'],cut) for x in vs))) for vs in sets]
        for split in ('train','calibration'):
            rr=[trace for (sp,_),trace in groups.items() if sp==split]
            fails=[q for q in rr if not q[0][0]];causes=Counter();pixels=Counter()
            for q in fails:
                wt=q[0][1];tags=set()
                for b in wt['bad']:
                    if b['label'] not in (0,2,3):tags.add('semantic')
                    if b['depth']==0:tags.add('zero_depth')
                    elif abs(b['depth']-b['expected'])>.002:tags.add('valid_depth_off_plane')
                    if abs(b['native_scorer_only']-b['expected'])>.002:tags.add('native_off_same_plane')
                causes[wt['stage']]+=1
                for name in tags:pixels[name]+=1
            out['reference'][split]=dict(unique=len(rr),failures=len(fails),stages=causes,overlapping_frame_causes=pixels,
                recovered_each=[sum(q[n][0] for q in fails) for n in (1,2,3)],
                recovered_any=sum(any(b for b,_ in q[1:]) for q in fails),
                new_refusals_each=[sum(not q[n][0] for q in rr if q[0][0]) for n in (1,2,3)])
        out['wrong_clean_partials']=hard
        families={r['family'] for r in hard if r['split']=='train'}
        status='TRAIN_BOUND_MIMICS_REPRODUCED' if len(families)>=2 else 'TRAIN_BOUND_MIMIC_COVERAGE_LIMITED'
    except Exception:error=traceback.format_exc();status='REFDIAG_HARD_STOP'
    clean=v.q.p1.process_check();assert clean['ok']
    v.put(DEC,dict(status=status,protocol=v.sha(PROTO),lock=v.sha(LOCK),results=out,error=error,cleanup=clean,
        revision_frozen=False,evaluation_access=False,simulator_episodes=0,independent_test=False))
    v.put(MAN,dict(status=status,parent=PIN,files={v.KEY(p):v.sha(p) for p in [*SRC,PROTO,REG,START,LOCK,DEC]}))
    print(status,error,v.sha(MAN))


if __name__=='__main__':
    assert os.environ.get('OPENBLAS_NUM_THREADS')=='1'
    {'plan':plan,'predict':predict,'score':score}[sys.argv[1]]()
