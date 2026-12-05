"""P1d: one retrospective reference ablation on the sealed P1c episodes."""
from collections import Counter
from pathlib import Path
import subprocess
import sys

import numpy as np

import s2o1_boundary_v1_3 as parent
import s2o1_probe_v1_2 as algorithm
from s2o1_temporal_io_v1_4 import restrict


ROOT,EXT=parent.old.ROOT,parent.old.base.EXT
P=parent.OUT
NAME='s2o1_temporal_reference_v1_4'
OUT=P.with_name(NAME)
PROTO=parent.PROTO.with_name(NAME+'.json')
PIN='8922109b1852a415c7b8834f4b8bae9f71a20c06d1ee94c92d2da34c0ae4d48b'
MAN=P/'delivery_manifest.json'
SCRIPT=Path(__file__).resolve()
IO=SCRIPT.with_name('s2o1_temporal_io_v1_4.py')
KEY=parent.old.base.key
CHECK=parent.old.base.checked
read,put,sha=parent.read,parent.put,parent.sha
COMMON=(PROTO,OUT/'registration.json')
OUTPUTS={
    'plan':COMMON,
    'extract':(OUT/'features.npz',OUT/'sensor_lock.json'),
    'fit':(OUT/'probe.npz',OUT/'fit_receipt.json'),
    'predict':(OUT/'predictions.json',),
    'score':(OUT/'decision.json',OUT/'delivery_manifest.json'),
}
INPUTS={
    'plan':(), 'extract':(P/'scan_receipt.json',),
    'fit':(P/'development_fit.json',OUT/'features.npz',OUT/'sensor_lock.json'),
    'predict':(OUT/'features.npz',OUT/'sensor_lock.json',OUT/'fit_receipt.json',OUT/'probe.npz'),
    'score':(P/'decision.json',P/'development_fit.json',P/'blind_predictions.json',P/'frozen_read_replay.json',
             *OUTPUTS['extract'],*OUTPUTS['fit'],*OUTPUTS['predict']),
}


def start(mode):
    # Reads of newly written outputs are for their hashes, not permission to overwrite.
    allow=restrict(ROOT,EXT,[MAN,*COMMON,*INPUTS[mode],*OUTPUTS[mode]],OUTPUTS[mode],[OUT] if mode=='plan' else [])
    m=read(CHECK(MAN,PIN))
    assert m['status']=='P1C_PILOT_PROBE_NOT_QUALIFIED' and not m['holdout_access'] and m['no_M7']
    assert sha(Path(algorithm.__file__))==m['inherited'][KEY(Path(algorithm.__file__))]
    CHECK(Path(parent.__file__),m['files'][KEY(Path(parent.__file__))])
    if mode!='plan':
        reg=read(OUT/'registration.json');spec=read(CHECK(PROTO,reg['protocol']))
        assert reg['parent']==spec['parent']==PIN and spec['sources']==sources()
    return allow,m


def sources():
    paths=[SCRIPT,IO,Path(algorithm.__file__),Path(parent.__file__)]
    return {KEY(p):sha(p) for p in paths}


def sealed(m,path):
    return read(CHECK(path,m['files'][KEY(path)]))


def plan():
    _,m=start('plan')
    assert not OUT.exists() and not PROTO.exists()
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    assert head==m['head'] and all(b'\r' not in p.read_bytes() for p in (SCRIPT,IO))
    OUT.mkdir()
    put(PROTO,dict(stage='P1d retrospective reference ablation: no new trajectories, no independent qualification',
        parent=PIN,head=head,sources=sources(),fit_groups=[0,3,4,7],development_check_groups=[1,2,5,6],
        comparison='A: sealed P1c predictions and coefficients using uncut-to-fourth REVIEW (serial 1 to 9). Do not derive A again. B: third-to-fourth closed REVIEW (7 to 9), same current packet, same 15 matched fit pairs, same deterministic feature and parameter-fit rule and >=0 partial decision. A and B are not scored on fresh data.',
        input='For each of the original 64 episodes verify manifest->receipt->sensor-only index->packet hashes. Exactly two RGB/noisy-depth arrays per frame pair, no native-depth values, WORK, FK, edges, protocol covariates, seed, current label or opposite episode input to features. Require the immediately preceding review, same K, R/t within 1e-7, strictly increasing tick. No replacement and no admission by READ success. Missing or invalid structure hard-stops the comparison; no example dropped.',
        train='Old dual-scale center-crop block means (2 and 8 px), signed RGB and clipped noisy depth deltas, same top 128 absolute standardized contrasts, common diagonal variance +0.02^2, centroid midpoint; use the unchanged numerical fit rule on sealed fit IDs only. Refit coefficients for B on fit pairs, do not optimize thresholds or inspect dev-check labels in fitting. Lock all predictions before scoring.',
        selection='Retain original 4 per-band strata, all 32 development-check episodes and 15 matched check pairs; excluded FK pairs stay in all-eligible. B is eligible to freeze for a fresh development pilot ONLY if every per-band partial recall and clean-full specificity is >=80% on BOTH all eligible and matched subsets. No pooled or relative-ranking substitution. Otherwise label B not qualified. Historical check labels are already known: no new blind evidence, no release.',
        descriptive='Report both per-band confusion counts, check-family and pooled deltas, discordant episode counts by class, pair ordering and both-correct counts. For context count previous optical BELOW_CERT and known observational false TARGET_CERT; never condition inclusion on these. No inference of operational rates from reused groups.',
        operational='If ever piloted online, temporal input would require an identifiable same-episode immediately preceding closed REVIEW with matching calibration/pose and no missing history. Adjacent images are available in P1c, but this does not establish real-time or WORK credentials. Analyzer never grants a motion/stop certificate.',
        holdout_access=False,no_M7=True,formal_online_attempts=0,new_simulation_episodes=0))
    put(OUT/'registration.json',dict(parent=PIN,protocol=sha(PROTO),head=head))


def review_pair(fs):
    assert len(fs)==10 and [f['role'] for f in fs]==['work_ref','review_ref']+['work','review']*4
    assert all(f['serial']==j and f['file']==f'sensor_{j:03d}.npz'
               and set(f)=={'serial','role','file','sha256','tick','R','t','K'} for j,f in enumerate(fs))
    assert all(a['tick']<b['tick'] for a,b in zip(fs,fs[1:]))
    before,now=fs[7],fs[9]
    for f in (before,now):
        for k,shape in (('R',(3,3)),('t',(3,)),('K',(4,))):
            assert np.shape(f[k])==shape and np.isfinite(f[k]).all()
    assert np.array_equal(before['K'],now['K'])
    assert all(np.allclose(before[k],now[k],rtol=0,atol=1e-7) for k in ('R','t'))
    return before,now


def extract():
    allow,m=start('extract');s=sealed(m,P/'scan_receipt.json')
    assert s['complete']==len(s['attempts'])==len(m['receipts'])==64 and s['unattempted']==0
    xs=[];origins=[]
    for i,r in enumerate(s['attempts']):
        assert (r['index'],r['attempt'],r['frames'],r['outcome'],r['returncode'])==(i,1,10,'complete',0)
        folder=parent.STORE/f'ep{i:03d}';receipt=folder/'receipt.json';idx=folder/'sensors.json'
        allow.add(receipt);rec=read(CHECK(receipt,m['receipts'][str(i)]))
        assert r['receipt_sha']==m['receipts'][str(i)] and all(r[k]==v for k,v in rec.items())
        allow.add(idx);a,b=review_pair(read(CHECK(idx,rec['sensors'])))
        for f in (a,b):allow.add(folder/f['file'])
        x=algorithm.features(*algorithm.pixels(folder,a),*algorithm.pixels(folder,b))
        assert x.dtype==np.float32 and x.shape==(278528,) and np.isfinite(x).all()
        xs.append(x)
        origins.append(dict(ep=i,sensors=rec['sensors'],previous=a['sha256'],current=b['sha256'],
            previous_tick=a['tick'],current_tick=b['tick']))
    with (OUT/'features.npz').open('xb') as stream:np.savez_compressed(stream,x=np.stack(xs))
    put(OUT/'sensor_lock.json',dict(protocol=sha(PROTO),features=sha(OUT/'features.npz'),inputs=origins))


def fit():
    _,m=start('fit');lock=read(OUT/'sensor_lock.json')
    assert lock['protocol']==sha(PROTO) and [r['ep'] for r in lock['inputs']]==list(range(64))
    CHECK(OUT/'features.npz',lock['features'])
    source=sealed(m,P/'development_fit.json')
    assert source['fitted'] and len(source['pairs'])==15
    pairs=source['pairs']
    ids=[p[k] for p in pairs for k in ('partial','clean')]
    assert len(set(ids))==30 and all(0<=i<64 for i in ids)
    assert all(p['split']=='fit' and p['row']==9 and p['group'] in (0,3,4,7)
               and p['group']==p['partial']//8==p['clean']//8 for p in pairs)
    # Only the numerical fit is shared with P1b; there is no new READ deployment or replay.
    pa_idx=[p['partial'] for p in pairs];fu_idx=[p['clean'] for p in pairs]
    with np.load(OUT/'features.npz',allow_pickle=False) as z:
        x=z['x']
    pa=x[pa_idx].astype(np.float64);fu=x[fu_idx].astype(np.float64)
    delta=pa.mean(0)-fu.mean(0);var=(pa.var(0)+fu.var(0))/2+.02**2
    ids=np.argsort(-np.abs(delta)/np.sqrt(var),kind='stable')[:128]
    mid=(pa.mean(0)+fu.mean(0))[ids]/2;weight=(delta/var)[ids]
    assert np.isfinite(mid).all() and np.isfinite(weight).all()
    with (OUT/'probe.npz').open('xb') as stream:np.savez(stream,ids=ids,mid=mid,weight=weight)
    put(OUT/'fit_receipt.json',dict(protocol=sha(PROTO),sensor_lock=sha(OUT/'sensor_lock.json'),
        features=lock['features'],probe=sha(OUT/'probe.npz'),pairs=pairs,fit_parent=sha(P/'development_fit.json')))


def predict():
    start('predict');meta=read(OUT/'fit_receipt.json')
    lock=read(CHECK(OUT/'sensor_lock.json',meta['sensor_lock']))
    assert lock['features']==meta['features'] and lock['protocol']==meta['protocol']==sha(PROTO)
    with np.load(CHECK(OUT/'probe.npz',meta['probe']),allow_pickle=False) as z:
        ids,mid,weight=z['ids'],z['mid'],z['weight']
    with np.load(CHECK(OUT/'features.npz',meta['features']),allow_pickle=False) as z:x=z['x']
    assert x.shape==(64,278528) and ids.shape==mid.shape==weight.shape==(128,)
    scores={str(i):float((v[ids]-mid)@weight) for i,v in enumerate(x)}
    assert np.isfinite(list(scores.values())).all()
    put(OUT/'predictions.json',dict(protocol=sha(PROTO),fit=sha(OUT/'fit_receipt.json'),scores=scores))


def table(rows,scores):
    result=algorithm.metrics(rows,scores)
    return {k:dict(v,wrong=v['n']-v['correct']) for k,v in result.items()}


def pooled_pair_stats(pairs,scores):
    values=[(scores[str(p['partial'])],scores[str(p['clean'])]) for p in pairs]
    return dict(n=len(values),ordered=sum(a>b for a,b in values),both_correct=sum(a>=0>b for a,b in values))


def compare(rows,base,scores):
    changes=Counter()
    for r in rows:
        k=str(r['ep']);partial=r['cls']=='partial'
        a=(base[k]>=0)==partial;b=(scores[k]>=0)==partial
        changes[r['cls'],'fixed' if b and not a else 'lost' if a and not b else 'same']+=1
    return {c:{k:changes[c,k] for k in ('fixed','lost','same')} for c in ('partial','clean')}


def score():
    _,m=start('score')
    pred=read(OUT/'predictions.json');scores=pred['scores']
    meta=read(CHECK(OUT/'fit_receipt.json',pred['fit']))
    lock=read(CHECK(OUT/'sensor_lock.json',meta['sensor_lock']))
    assert pred['protocol']==meta['protocol']==lock['protocol']==sha(PROTO) and lock['features']==meta['features']
    CHECK(OUT/'probe.npz',meta['probe']);CHECK(OUT/'features.npz',meta['features'])
    d=sealed(m,P/'decision.json');orig_fit=sealed(m,P/'development_fit.json')
    ref=sealed(m,P/'blind_predictions.json');raw=sealed(m,P/'frozen_read_replay.json')['replies']
    base=ref['scores']
    assert ref['fit']==meta['fit_parent']==sha(P/'development_fit.json') and meta['pairs']==orig_fit['pairs']
    assert d['pair_gate'] and not d['P1_qualified'] and set(base)==set(scores)=={str(i) for i in range(64)}
    terminal=[r for r in d['curve'] if r['row']==9]
    assert sorted(r['ep'] for r in terminal)==list(range(64))
    assert all(r['cls'] in ('partial','clean') and r['serial']==9 for r in terminal)
    rows=[r for r in terminal if r['split']=='check'];pairs=[p for p in d['pairs'] if p['split']=='check']
    assert len(rows)==32 and len(pairs)==15 and {r['group'] for r in rows}=={1,2,5,6}
    strata=[];qualifies=True
    for b,parent_stratum in enumerate(d['strata']):
        rs=[r for r in rows if r['band']==b];ps=[p for p in pairs if p['band']==b]
        matched={p[k] for p in ps for k in ('partial','clean')}
        ms=[r for r in rs if r['ep'] in matched]
        # Verify comparator identity against the already delivered numbers.
        assert algorithm.metrics(rs,base)==parent_stratum['all_check']
        assert algorithm.metrics(ms,base)==parent_stratum['paired_check']
        all_new=table(rs,scores);paired_new=table(ms,scores)
        passes=all(v['n']>0 and 5*v['correct']>=4*v['n'] for t in (all_new,paired_new) for v in t.values())
        qualifies &= passes
        strata.append(dict(band=parent_stratum['band'],passes=passes,all_A=table(rs,base),all_B=all_new,
            matched_A=table(ms,base),matched_B=paired_new,changes=compare(rs,base,scores),
            pairwise_A=pooled_pair_stats(ps,base),pairwise_B=pooled_pair_stats(ps,scores)))
    previous=Counter()
    for r in rows:
        rec=next(q for q in raw[str(r['ep'])] if q['serial']==7)
        previous[rec.get('reply',{}).get('action') or rec['abstention']]+=1
    families=[dict(family=g,A=table([r for r in rows if r['group']==g],base),
        B=table([r for r in rows if r['group']==g],scores)) for g in (1,2,5,6)]
    status='P1D_RETROSPECTIVE_CANDIDATE_ONLY' if qualifies else 'P1D_TEMPORAL_PROBE_NOT_QUALIFIED'
    report=dict(status=status,protocol=sha(PROTO),parent=PIN,task='Retrospective paired reference ablation only',
        freeze_for_fresh_pilot_only=qualifies,independent_blind_evidence=False,powered_launch=False,
        qualified_for_control=False,P1_qualified=False,coupon_unobservable_proven=False,online_attempts=0,
        new_simulation_episodes=0,holdout_access=False,no_M7=True,inputs_verified=len(lock['inputs'])*2,
        fit_pairs=len(meta['pairs']),check_episodes=len(rows),matched_check_pairs=len(pairs),
        pooled_A=table(rows,base),pooled_B=table(rows,scores),changes=compare(rows,base,scores),
        matched_A=pooled_pair_stats(pairs,base),matched_B=pooled_pair_stats(pairs,scores),strata=strata,
        families=families,previous_frozen_READ_on_check=dict(previous),
        historical_false_targets_on_all_64=len(d['frozen_observational_false_targets']),
        cleanup=parent.process_check())
    assert report['cleanup']['ok']
    put(OUT/'decision.json',report)
    files=[SCRIPT,IO,PROTO,*[p for names in OUTPUTS.values() for p in names if p not in (PROTO,OUT/'delivery_manifest.json')]]
    put(OUT/'delivery_manifest.json',dict(status=status,head=m['head'],parent=PIN,
        files={KEY(p):sha(p) for p in files},holdout_access=False,no_M7=True))
    print(status,sha(OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    {'plan':plan,'extract':extract,'fit':fit,'predict':predict,'score':score}[sys.argv[1]]()
