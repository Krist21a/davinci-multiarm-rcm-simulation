"""Isolated data phases of the P1b development screen; no simulator control."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

import s2o1_boundary_v1_2 as cfg
from seam_damage_v2 import DamageBaseline,within_envelope
from s2o1_partial_screen_v1 import pixel_pair,predictions


OUT=cfg.OUT


def scan():
    cfg.verified()
    s=cfg.read(OUT/'scan_receipt.json')
    assert s['protocol']==cfg.sha(cfg.PROTO)
    for n,r in enumerate(s['attempts']):
        assert r['index']==n
        if r['receipt_sha']:
            sealed=cfg.read(cfg.old.base.checked(cfg.STORE/f'ep{n:03d}'/'receipt.json',r['receipt_sha']))
            assert all(r[k]==v for k,v in sealed.items())
    return s


def complete(s):
    return (len(s['attempts'])==s['complete']==len(cfg.jobs()) and s['unattempted']==0
        and s['process_check']['ok'] and all(r['outcome']=='complete' and r['returncode']==0 and r['frames']==10 for r in s['attempts']))


def checked_record(r,sensor):
    folder=cfg.STORE/f"ep{r['index']:03d}"
    name='sensors' if sensor else 'episode'
    return folder,cfg.read(cfg.old.base.checked(folder/(name+'.json'),r[name]))


def pixels(folder,f):
    assert Path(f['file']).name==f['file']==f"sensor_{f['serial']:03d}.npz"
    with np.load(cfg.old.base.checked(folder/f['file'],f['sha256']),allow_pickle=False) as z:
        assert set(z.files)=={'rgb','depth','native_depth','K'} and np.array_equal(z['K'],f['K'])
        rgb,depth=z['rgb'],z['depth']
        assert rgb.shape==(960,1280,3) and rgb.dtype==np.uint8 and depth.shape==rgb.shape[:2]
        assert depth.dtype==np.float32 and np.isfinite(depth).all()
        return rgb,depth


def features(ref_rgb,ref_z,rgb,z):
    sl=np.s_[224:736,384:896]
    dz=np.where((z[sl]>0)&(ref_z[sl]>0),np.clip((z[sl]-ref_z[sl])*1000,-3,3)/3,0)
    x=np.dstack(((rgb[sl].astype(np.float32)-ref_rgb[sl].astype(np.float32))/255,dz))
    return np.concatenate([x.reshape(512//b,b,512//b,b,4).mean(axis=(1,3)).ravel() for b in (2,8)])


def replay():
    cfg.boundary('replay');s=scan();assert complete(s)
    out={};xs=[]
    for r in s['attempts']:
        folder,fs=checked_record(r,True)
        assert [f['role'] for f in fs]==['work_ref','review_ref']+['work','review']*4
        assert all(set(f)=={'serial','role','file','sha256','tick','R','t','K'} for f in fs)
        for j,f in enumerate(fs):
            assert j==f['serial']
            cfg.old.base.checked(folder/f['file'],f['sha256'])
        out[str(r['index'])]=predictions({'frames':fs},folder)
        xs.append(features(*pixels(folder,fs[1]),*pixels(folder,fs[-1])))
        if (r['index']+1)%16==0:print('blind replay',r['index']+1,flush=True)
    cfg.put(OUT/'frozen_read_replay.json',dict(scan=cfg.sha(OUT/'scan_receipt.json'),replies=out))
    with (OUT/'features.npz').open('xb') as f:np.savez_compressed(f,x=np.stack(xs))


def records(s,subset):
    rows=[]
    for r in s['attempts']:
        job=cfg.jobs()[r['index']]
        if subset is not None and job['split']!=subset:continue
        folder,fs=checked_record(r,True);_,e=checked_record(r,False)
        assert e['job']==job and e['protocol']==s['protocol'] and e['attempt']==1
        baseline=None;work=None
        for j,(f,ff) in enumerate(zip(e['frames'],fs,strict=True)):
            assert f['serial']==j and all(f[k]==v for k,v in ff.items())
            with np.load(cfg.old.base.checked(folder/f['scorer'],f['scorer_sha256']),allow_pickle=False) as a:
                edges=a['edges']
                if baseline is None:baseline=DamageBaseline(edges)
                dm=baseline.score(edges)
            assert within_envelope(dm,9)
            pre,far=dm['prefix_rows'],dm['farthest_partial_row_end']
            assert (pre,far)==(f['prefix'],f['farthest_partial'])
            if j%2==0:
                work=(edges,f);continue
            assert work is not None and np.array_equal(work[0],edges)
            if j==1:
                assert pre==far==0
                continue
            target=cfg.old.ROWS[(j-3)//2]
            assert f['closures']==j//2 and f['target']==work[1]['target']==target
            cls=('partial' if (pre,far)==(target-1,target) else 'clean' if (pre,far)==(target,target)
                 else 'next_partial' if (pre,far)==(target,target+1) else 'other')
            fk=f['executed']['fk_tip_station_mm']
            assert np.isfinite(fk) and f['executed']==work[1]['executed']
            rows.append(dict(ep=r['index'],band=cfg.old.BANDS.index(job['guide_band_m']),row=target,
                split=job['split'],phase_um=job['phase_um'],appearance=job['appearance_seed'],
                fk=fk,cls=cls,prefix=pre,farthest=far,faces=f['faces'],work=(folder,work[1]),review=(folder,f)))
    return rows


def same_camera(a,b):
    for k in ('work','review'):
        p,q=a[k][1],b[k][1]
        if not (np.array_equal(p['K'],q['K']) and all(np.allclose(p[v],q[v],rtol=0,atol=1e-7) for v in ('R','t'))):return False
    return True


def matching(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['split'],r['row'],r['band'],r['appearance']].append(r)
    pairs=[]
    for (split,target,band,_),group in sorted(groups.items()):
        pa=[r for r in group if r['cls']=='partial'];fu=[r for r in group if r['cls']=='clean']
        if not pa or not fu:continue
        cost=np.full((len(pa),len(fu)),1e6)
        for i,p in enumerate(pa):
            for j,f in enumerate(fu):
                delta=abs(p['fk']-f['fk'])
                if delta<=.15 and p['ep']!=f['ep'] and same_camera(p,f):cost[i,j]=delta
        a,b=linear_sum_assignment(cost)
        pairs.extend(dict(split=split,row=target,band=band,partial=pa[i]['ep'],clean=fu[j]['ep'],
            fk_difference_mm=float(cost[i,j])) for i,j in zip(a,b,strict=True) if cost[i,j]<1e6)
    return pairs


def fit():
    cfg.boundary('fit');s=scan();assert complete(s)
    frozen=cfg.read(OUT/'frozen_read_replay.json')
    assert frozen['scan']==cfg.sha(OUT/'scan_receipt.json') and len(frozen['replies'])==len(cfg.jobs())
    rows=records(s,'fit');pairs=[p for p in matching(rows) if p['row']==9]
    meta=dict(replay=cfg.sha(OUT/'frozen_read_replay.json'),features=cfg.sha(OUT/'features.npz'),pairs=pairs)
    if not pairs:
        cfg.put(OUT/'development_fit.json',dict(meta,fitted=False));return
    with np.load(OUT/'features.npz',allow_pickle=False) as a:
        x=a['x']
    pa=x[[p['partial'] for p in pairs]].astype(np.float64)
    fu=x[[p['clean'] for p in pairs]].astype(np.float64)
    delta=pa.mean(0)-fu.mean(0);var=(pa.var(0)+fu.var(0))/2+.02**2
    ids=np.argsort(-np.abs(delta)/np.sqrt(var),kind='stable')[:128]
    mid=(pa.mean(0)+fu.mean(0))[ids]/2;weight=(delta/var)[ids]
    assert np.isfinite(mid).all() and np.isfinite(weight).all()
    with (OUT/'probe.npz').open('xb') as f:np.savez(f,ids=ids,mid=mid,weight=weight)
    cfg.put(OUT/'development_fit.json',dict(meta,fitted=True,probe=cfg.sha(OUT/'probe.npz')))


def predict():
    cfg.boundary('predict');s=scan();assert complete(s)
    m=cfg.read(OUT/'development_fit.json');scores={}
    if m['fitted']:
        with np.load(cfg.old.base.checked(OUT/'probe.npz',m['probe']),allow_pickle=False) as z:
            ids,mid,weight=z['ids'],z['mid'],z['weight']
        with np.load(cfg.old.base.checked(OUT/'features.npz',m['features']),allow_pickle=False) as z:x=z['x']
        scores={str(i):float((xi[ids]-mid)@weight) for i,xi in enumerate(x)}
        assert np.isfinite(list(scores.values())).all()
    cfg.put(OUT/'blind_predictions.json',dict(fit=cfg.sha(OUT/'development_fit.json'),scores=scores))


def metrics(rs,scores):
    counts=Counter();ok=Counter()
    for r in rs:
        if r['cls'] not in ('partial','clean'):continue
        k=r['cls'];counts[k]+=1
        if str(r['ep']) in scores:ok[k]+=int((scores[str(r['ep'])]>=0)==(k=='partial'))
    return {k:dict(n=counts[k],correct=ok[k],rate=ok[k]/counts[k] if counts[k] and scores else None)
            for k in ('partial','clean')}


def evaluate():
    cfg.boundary('evaluate');s=scan();proc=cfg.process_check()
    report=dict(protocol=s['protocol'],complete=s['complete'],attempts=len(s['attempts']),unattempted=s['unattempted'],
        process_check=proc,holdout_access=False,no_M7=True,online_attempts=0,P1_qualified=False,
        coupon_unobservable_proven=False,blind_launch_eligible=False,closures_recorded=0,exposures_recorded=0)
    if complete(s) and proc['ok']:
        preds=cfg.read(OUT/'blind_predictions.json')
        assert preds['fit']==cfg.sha(OUT/'development_fit.json')
        scores=preds['scores'];raw=cfg.read(OUT/'frozen_read_replay.json')['replies']
        rows=records(s,None);pairs=matching(rows)
        bykey={(r['ep'],r['row']):r for r in rows}
        strata=[];good=True;coverage=True
        for band in range(4):
            p9=[p for p in pairs if p['row']==9 and p['band']==band]
            train=[p for p in p9 if p['split']=='fit'];test=[p for p in p9 if p['split']=='check']
            rs=[r for r in rows if r['row']==9 and r['band']==band and r['split']=='check']
            matched={p[c] for p in test for c in ('partial','clean')}
            a=metrics(rs,scores);b=metrics([r for r in rs if r['ep'] in matched],scores)
            coverage &= min(len(train),len(test))>=2
            good &= all(z['rate'] is not None and z['rate']>=.8 for m in (a,b) for z in m.values())
            strata.append(dict(band=cfg.old.BANDS[band],fit_pairs=len(train),check_pairs=len(test),all_check=a,paired_check=b))
        for p in pairs:
            if p['row']==9:p['pixels']=pixel_pair(bykey[p['partial'],9],bykey[p['clean'],9])
        curve=[];false=[]
        for r in rows:
            j=r['review'][1]['serial']
            resp=next(q for q in raw[str(r['ep'])] if q['serial']==j)
            act=resp.get('reply',{}).get('action',resp.get('abstention'))
            curve.append(dict({k:v for k,v in r.items() if k not in ('work','review')},frozen=act))
            if act=='TARGET_CERT' and r['prefix']<=8:false.append((r['ep'],j))
        report.update(status='P1B_INCONCLUSIVE_PAIR_COVERAGE' if not coverage else
            'P1B_PILOT_PROBE_NOT_QUALIFIED' if not good else 'P1B_PILOT_FEASIBLE_ONLY',
            blind_launch_eligible=bool(coverage and good),strata=strata,pairs=pairs,curve=curve,
            frozen_observational_false_targets=false,closures_recorded=len(rows),exposures_recorded=sum(r['frames'] for r in s['attempts']))
    else:
        reached=[];clean=True
        for r in s['attempts']:
            if not r.get('episode'):
                clean=False;continue
            folder,e=checked_record(r,False);_,fs=checked_record(r,True)
            for j,(f,g) in enumerate(zip(e['frames'],fs,strict=True)):
                assert f['serial']==j and all(f[k]==v for k,v in g.items())
                cfg.old.base.checked(folder/f['file'],f['sha256']);cfg.old.base.checked(folder/f['scorer'],f['scorer_sha256'])
            clean &= bool(e.get('sim_exited') and e.get('ports_free') and not e.get('cleanup_errors'))
            reached.append(dict(index=r['index'],closures=e.get('closures'),frames=len(fs),error=e.get('error')))
        report.update(status='HARD_STOP_INTEGRITY_OR_ACQUISITION',reached=reached,cleanup=bool(clean and proc['ok']),
            closures_recorded=sum(x['closures'] or 0 for x in reached),exposures_recorded=sum(x['frames'] for x in reached))
    cfg.put(OUT/'decision.json',report)
    paths=[*cfg.OWN,cfg.PROTO,*sorted(OUT.iterdir())]
    cfg.put(OUT/'delivery_manifest.json',dict(status=report['status'],parent=cfg.PARENT,landing=cfg.LAND,
        files={cfg.old.base.key(p):cfg.sha(p) for p in paths},
        receipts={str(r['index']):r['receipt_sha'] for r in s['attempts']},
        external_binding='Receipt -> sensors and episode -> all actual sensor/scorer packet hashes.',
        holdout_access=False,no_M7=True))
    print(report['status'],cfg.sha(OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    {'replay':replay,'fit':fit,'predict':predict,'evaluate':evaluate}[sys.argv[1]]()
