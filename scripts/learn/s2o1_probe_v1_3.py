"""P1c group-wise, label-isolated observability screen on actual controlled pairs."""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import sys

import numpy as np

import s2o1_boundary_v1_3 as cfg
import s2o1_probe_v1_2 as old
from seam_damage_v2 import DamageBaseline, within_envelope


OUT=cfg.OUT
bind=cfg.bind
scan=bind(old.scan,cfg=cfg,OUT=OUT)
complete=bind(old.complete,cfg=cfg)
checked_record=bind(old.checked_record,cfg=cfg)
replay=bind(old.replay,cfg=cfg,OUT=OUT,scan=scan,complete=complete,checked_record=checked_record)
predict=bind(old.predict,cfg=cfg,OUT=OUT,scan=scan,complete=complete)


def node_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()


def edge_hash(a):
    keys=np.sort(a[:,:2],axis=1)
    data=np.column_stack((keys,a[:,2]))
    return hashlib.sha256(data[np.lexsort((keys[:,1],keys[:,0]))].astype('<i8').tobytes()).hexdigest()


def records(s,subset):
    out=[]
    for r,job in zip(s['attempts'],cfg.jobs(),strict=True):
        if subset is not None and job['split']!=subset:continue
        folder,ss=checked_record(r,True);_,e=checked_record(r,False)
        assert e['job']==job and e['protocol']==s['protocol'] and e['attempt']==1 and e['closures']==4
        assert e['strict'] and e['unauthorized']==0 and e['closed'] and not e['mechanical_veto'] and e['guard_calls']>0
        assert len(e['frames'])==len(ss)==10 and e['sim_exited'] and e['ports_free'] and not e['cleanup_errors']
        assert e['final_tissue']['torn']==0 and not e['final_tissue']['torn_events']
        assert [(v['arm'],v['step'],v['accepted']) for v in e['preload_events']]==[
            (a,job['preload_um']/1e6,True) for a in ('psm1','psm3')]
        hist=[];check_nodes=[];executed=[];curve=[];baseline=None
        for j,(f,public) in enumerate(zip(e['frames'],ss,strict=True)):
            assert f['serial']==j and all(f[k]==v for k,v in public.items())
            assert f['rgbd_seed']==job['rgbd_seed_base']+j and not any(f['palette'].values())
            with np.load(cfg.old.base.checked(folder/f['scorer'],f['scorer_sha256']),allow_pickle=False) as z:
                edges,nodes=z['edges'],z['nodes']
            assert nodes.shape==(14,24,3) and np.isfinite(nodes).all()
            if baseline is None:baseline=DamageBaseline(edges)
            d=baseline.score(edges);pre,far=d['prefix_rows'],d['farthest_partial_row_end']
            assert within_envelope(d,9) and (pre,far)==(f['prefix'],f['farthest_partial'])
            if j<8:hist.append((node_hash(nodes),edge_hash(edges),f['tick']))
            if j in (1,7):check_nodes.append(nodes)
            if j%2==0:
                work=(folder,f);work_edges=edges;continue
            assert np.array_equal(work_edges,edges) and work[1]['executed']==f['executed']
            if j==1:
                assert pre==far==0
                continue
            n=j//2;target=cfg.old.ROWS[n-1]
            assert f['target']==work[1]['target']==target and f['closures']==n
            planned=target-1+job['phases_um'][n-1]/1000.
            assert f['executed']['planned_tip_station_mm']==planned
            fk=f['executed']['fk_tip_station_mm'];assert np.isfinite(fk)
            cls=('partial' if (pre,far)==(target-1,target) else 'clean' if (pre,far)==(target,target)
                 else 'next_partial' if (pre,far)==(target,target+1) else 'other')
            curve.append(dict(row=target,planned_station=planned,fk=fk,prefix=pre,farthest=far,cls=cls,serial=j))
            if n<4:executed.append(f['executed'])
        out.append(dict(ep=job['index'],band=cfg.old.BANDS.index(job['guide_band_m']),
            group=job['family'],split=job['split'],appearance=job['appearance_seed'],noise=job['rgbd_seed_base'],
            phase_um=job['phase_um'],preload_um=job['preload_um'],**curve[-1],curve=curve,history=hist,
            checkpoint=e['third_bite_checkpoint'],executed=executed,check_nodes=np.stack(check_nodes),
            work=work,review=(folder,e['frames'][9]),max_rcm_mm=1000*max(v['max_drift_m'] for v in e['final_rcm'])))
    return out


def groups(rows):
    by=defaultdict(list)
    for r in rows:by[r['band'],r['group']].append(r)
    reports=[];pairs=[]
    for (band,group),rs in sorted(by.items()):
        a,b=sorted(rs,key=lambda r:r['phase_um'])
        assert [a['phase_um'],b['phase_um']]==[50,75] and a['ep']!=b['ep']
        assert all(a[k]==b[k] for k in ('band','group','split','appearance','noise','preload_um'))
        verified_history=(a['history']==b['history'] and a['checkpoint']==b['checkpoint']
                          and a['executed']==b['executed'])
        view=old.same_camera(a,b);delta=float(abs(a['fk']-b['fk']))
        opp={a['cls'],b['cls']}=={'partial','clean'}
        ok=verified_history and view and delta<=.15 and opp
        reports.append(dict(band=band,group=group,split=a['split'],low=a['ep'],high=b['ep'],
            classes=[a['cls'],b['cls']],classes_opposite=opp,exact_prefix_history=verified_history,
            prefix_command_digest=[v['checkpoint']['commands_sha256'] for v in (a,b)],
            views_match=view,fk_difference_mm=delta,qualified=ok))
        if ok:
            p,f=(a,b) if a['cls']=='partial' else (b,a)
            pairs.append(dict(band=band,group=group,split=a['split'],row=9,partial=p['ep'],clean=f['ep'],
                fk_difference_mm=delta))
    return pairs,reports


def matching(rows):
    return groups(rows)[0]


fit=bind(old.fit,cfg=cfg,OUT=OUT,scan=scan,complete=complete,records=records,matching=matching)


def diversity(rows):
    reps={r['group']:r for r in rows if r['phase_um']==50}
    assert len(reps)==8
    return [dict(groups=[i,j],max_displacement_mm=float(1000*np.max(np.linalg.norm(
        reps[i]['check_nodes']-reps[j]['check_nodes'],axis=-1)))) for i,j in combinations(sorted(reps),2)]


def summary(s):
    pred=cfg.read(OUT/'blind_predictions.json')
    fit_meta=cfg.read(cfg.old.base.checked(OUT/'development_fit.json',pred['fit']))
    replies=cfg.read(cfg.old.base.checked(OUT/'frozen_read_replay.json',fit_meta['replay']))
    assert replies['scan']==cfg.sha(OUT/'scan_receipt.json')
    cfg.old.base.checked(OUT/'features.npz',fit_meta['features'])
    if fit_meta['fitted']:cfg.old.base.checked(OUT/'probe.npz',fit_meta['probe'])
    rows=records(s,None);scores=pred['scores']
    assert (set(scores)=={str(r['ep']) for r in rows} if fit_meta['fitted'] else not scores)
    pairs,audits=groups(rows);idx={r['ep']:r for r in rows}
    assert fit_meta['pairs']==[p for p in pairs if p['split']=='fit']
    for p in pairs:
        part,full=idx[p['partial']],idx[p['clean']]
        p['pixels']=old.pixel_pair(part,full)
        p['ordered_correctly']=bool(scores[str(part['ep'])]>scores[str(full['ep'])]) if scores else None
    strata=[];covered=True;accurate=True
    for band in range(4):
        all_band=[r for r in rows if r['band']==band]
        div=diversity(all_band);distinct=all(x['max_displacement_mm']>=.001 for x in div)
        fitted=[p for p in pairs if p['band']==band and p['split']=='fit']
        tested=[p for p in pairs if p['band']==band and p['split']=='check']
        eligible=[r for r in all_band if r['split']=='check']
        selected={p[k] for p in tested for k in ('partial','clean')}
        a=old.metrics(eligible,scores);b=old.metrics([r for r in eligible if r['ep'] in selected],scores)
        covered &= distinct and min(len(fitted),len(tested))>=2
        accurate &= all(v['rate'] is not None and v['rate']>=.80 for m in (a,b) for v in m.values())
        strata.append(dict(band=cfg.old.BANDS[band],fit_pairs=len(fitted),check_pairs=len(tested),diversity=div,
            distinct_families=distinct,all_check=a,paired_check=b))
    false=[];curve=[]
    for r in rows:
        actions={v['serial']:v for v in replies['replies'][str(r['ep'])]}
        for c in r['curve']:
            q=actions[c['serial']];act=q.get('reply',{}).get('action',q.get('abstention'))
            if c['prefix']<=8 and act=='TARGET_CERT':false.append([r['ep'],c['serial']])
            curve.append(dict(c,ep=r['ep'],band=r['band'],group=r['group'],split=r['split'],frozen=act))
    return dict(status='P1C_INCONCLUSIVE_PAIR_COVERAGE' if not covered else 'P1C_PILOT_PROBE_NOT_QUALIFIED'
                if not accurate else 'P1C_PILOT_FEASIBLE_ONLY',pair_gate=bool(covered),probe_rates_gate=bool(accurate),
        blind_launch_eligible=bool(covered and accurate),pair_audits=audits,pairs=pairs,strata=strata,curve=curve,
        max_rcm_mm=max(r['max_rcm_mm'] for r in rows),frozen_observational_false_targets=false,
        terminal_counts=dict(Counter(r['cls'] for r in rows)),closures_recorded=len(curve),
        exposures_recorded=sum(r['frames'] for r in s['attempts']))


def evaluate():
    cfg.boundary('evaluate');s=scan();proc=cfg.process_check()
    if complete(s) and proc['ok']:extra=summary(s)
    else:
        reached=[];clean=proc['ok']
        for r in s['attempts']:
            if not r.get('episode'):
                clean=False;continue
            folder,e=checked_record(r,False);_,fs=checked_record(r,True)
            for f,g in zip(e['frames'],fs,strict=True):
                assert all(f[k]==v for k,v in g.items())
                cfg.old.base.checked(folder/f['file'],f['sha256']);cfg.old.base.checked(folder/f['scorer'],f['scorer_sha256'])
            clean &= bool(e.get('sim_exited') and e.get('ports_free') and not e.get('cleanup_errors'))
            reached.append(dict(index=r['index'],closures=e.get('closures'),frames=len(fs),error=e.get('error')))
        extra=dict(status='HARD_STOP_INTEGRITY_OR_ACQUISITION',reached=reached,cleanup=clean,blind_launch_eligible=False,
            closures_recorded=sum(x['closures'] or 0 for x in reached),exposures_recorded=sum(x['frames'] for x in reached))
    cfg.put(OUT/'decision.json',dict(protocol=s['protocol'],complete=s['complete'],attempts=len(s['attempts']),
        unattempted=s['unattempted'],process_check=proc,holdout_access=False,no_M7=True,online_attempts=0,
        P1_qualified=False,coupon_unobservable_proven=False,**extra))
    paths=[*cfg.OWN,cfg.PROTO,*sorted(OUT.iterdir())]
    cfg.put(OUT/'delivery_manifest.json',dict(status=extra['status'],parent=cfg.PARENT,head=cfg.old.base.HEAD,
        files={cfg.old.base.key(p):cfg.sha(p) for p in paths},inherited=cfg.inherited(),
        receipts={str(r['index']):r['receipt_sha'] for r in s['attempts']},holdout_access=False,no_M7=True))
    print(extra['status'],cfg.sha(OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':
    {'replay':replay,'fit':fit,'predict':predict,'evaluate':evaluate}[sys.argv[1]]()
