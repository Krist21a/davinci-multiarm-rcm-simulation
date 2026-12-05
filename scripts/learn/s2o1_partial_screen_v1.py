"""Frozen observer replay, separate edge-table audit and coverage-only P1a seal."""
from collections import Counter,defaultdict

import numpy as np

import s2o1_partial_protocol_v1 as cfg
from diag_stage2_world_b_bounds_v1 import pid_list
from s2c_preflight_v3_6 import pipe,timed
from seam_damage_v2 import DamageBaseline,within_envelope
from throughput_probe import port_open


def load_sensor(folder,f):
    name=f"sensor_{f['serial']:03d}.npz"
    with np.load(cfg.base.checked(folder/name,f['sha256']),allow_pickle=False) as a:
        assert set(a.files)=={'rgb','depth','native_depth','K'}
        return {k:a[k] for k in a.files}


def predictions(episode,folder):
    rows=[]
    fs=episode['frames']
    if not any(f['role']=='review_ref' for f in fs):return rows
    with pipe() as p:
        committed=False
        for f in fs:
            if f['role'] not in ('review_ref','review'):continue
            a=load_sensor(folder,f);reference=f['role']=='review_ref'
            row=dict(serial=f['serial'],sensor=f['sha256'])
            if reference or committed:
                q=dict(state='READ',reference=reference,epoch=0,tick=f['tick'],K=a['K'].tolist(),R=f['R'],t=f['t'])
                r=timed(p.request,p,q,a['rgb'],a['depth']);row['reply']=r
                if reference:
                    committed=r['action']=='UNCUT'
                    assert p.request(dict(commit=committed,tick=q['tick'],state='READ'))==dict(committed=committed)
                    row['committed']=committed
            else:row['abstention']='no_committed_uncut_reference'
            rows.append(row)
    return rows


def pixel_pair(partial,full):
    out={}
    for role in ('review','work'):
        (pf,p),(ff,f)=partial[role],full[role]
        a,b=load_sensor(pf,p),load_sensor(ff,f)
        assert np.array_equal(a['K'],b['K']) and np.allclose(p['R'],f['R'],rtol=0,atol=1e-7) and np.allclose(p['t'],f['t'],rtol=0,atol=1e-7)
        rgb=np.any(a['rgb']!=b['rgb'],axis=-1)
        out[role]=dict(rgb_different_pixels=int(rgb.sum()),pixels=int(rgb.size))
        for key in ('native_depth','depth'):
            z0,z1=a[key],b[key];valid=(z0>0)&(z1>0)
            delta=np.abs(z1-z0)*1000
            out[role][key]=dict(different_pixels=int(np.count_nonzero(z0!=z1)),common_valid=int(valid.sum()),
                common_valid_abs_max_mm=float(delta[valid].max()) if valid.any() else None,
                byte_identical_rgbd=bool(not rgb.any() and np.array_equal(z0,z1)))
    return out


def run():
    cfg.boundary('score');cfg.verify()
    scan=cfg.read(cfg.OUT/'scan_receipt.json');assert scan['protocol']==cfg.sha(cfg.PROTO)
    pred={};eps=[]
    for i,row in enumerate(scan['attempts']):
        assert row['index']==i
        folder=cfg.STORE/f'ep{i:03d}';e=cfg.read(cfg.base.checked(folder/'episode.json',row['sha256']))
        assert e['job']==cfg.jobs()[i] and e['protocol']==cfg.sha(cfg.PROTO) and e['attempt']==1
        eps.append((folder,e))
        # No scoring file is opened until every observer response is locked.
        if e['outcome']=='complete':pred[str(i)]=predictions(e,folder)
    cfg.put(cfg.OUT/'frozen_read_replay.json',pred)
    stats=defaultdict(Counter);points=defaultdict(list);clean=True;err=[];issued=[];fronts=[]
    for i,(folder,e) in enumerate(eps):
        clean &= bool(e.get('simulator_exited',e.get('sim_exited',False)) and e.get('ports_free') and e.get('unauthorized')==0)
        if not e['frames']:continue
        lookup={r['serial']:r for r in pred.get(str(i),[])};baseline=None;work_frames={}
        for j,f in enumerate(e['frames']):
            assert j==f['serial'];cfg.base.checked(folder/f'sensor_{j:03d}.npz',f['sha256'])
            with np.load(cfg.base.checked(folder/f['scorer'],f['scorer_sha256']),allow_pickle=False) as a:
                if baseline is None:baseline=DamageBaseline(a['edges'])
                dm=baseline.score(a['edges'])
            assert (dm['prefix_rows'],dm['farthest_partial_row_end'])==(f['prefix'],f['farthest_partial']) and within_envelope(dm,9)
            if f['role']=='work':work_frames[f['target']]=f
            if f['role']!='review':continue
            r=f['target'];b=cfg.BANDS.index(e['job']['guide_band_m'])
            cls='full' if dm['prefix_rows']==r else 'partial' if dm['prefix_rows']==r-1 and dm['farthest_partial_row_end']==r else 'off_target'
            assert cls==f['label'] and work_frames[r]['label']==cls
            stats[b,r][cls]+=1
            rep=lookup.get(j,{}).get('reply',{});sh=rep.get('s_hat_mm')
            fronts.append(dict(episode=i,row=r,band=b,label=cls,prefix=f['prefix'],farthest=f['farthest_partial'],faces=f['faces'],
                fk_station=f['executed']['fk_tip_station_mm'],optical_front_mm=sh,status=rep.get('action')))
            if rep.get('action')=='TARGET_CERT':issued.append(dict(episode=i,serial=j,prefix=f['prefix'],false=f['prefix']<=8))
            if sh is None or rep.get('action')=='timeout':continue
            assert np.isfinite(sh);err.append(dict(cls=cls,error_mm=sh-f['prefix']))
            points[b,r].append(dict(ep=i,cls=cls,sh=sh,review=(folder,f),work=(folder,work_frames[r])))
    pairs=[]
    for (b,r),entries in points.items():
        choices=sorted((abs(p['sh']-f['sh']),p['ep'],f['ep']) for p in entries for f in entries
                       if p['cls']=='partial' and f['cls']=='full' and abs(p['sh']-f['sh'])<=.15)
        byid={e['ep']:e for e in entries};used=set()
        for dist,pi,fi in choices:
            if pi in used or fi in used:continue
            pairs.append(dict(band=b,row=r,partial_episode=pi,full_episode=fi,difference_mm=dist,
                pixels=pixel_pair(byid[pi],byid[fi])))
            used.update((pi,fi))
    process_ok=not pid_list() and not cfg.base.observer_pids() and not any(port_open(i) for i in (25310,25330))
    complete=scan['completed']==40 and len(eps)==40
    covered=complete and all(any(x['band']==b and x['row']==9 for x in pairs) for b in range(4))
    status=('HARD_STOP_INTEGRITY_OR_ACQUISITION' if not (complete and process_ok and clean) else
        'P1A_CAPTURE_FEASIBLE_ONLY' if covered else 'P1A_INCONCLUSIVE_PAIR_COVERAGE')
    cfg.put(cfg.OUT/'decision.json',dict(status=status,completed=scan['completed'],attempts=len(eps),unattempted=scan['unattempted'],
        endpoint_counts=[dict(band=cfg.BANDS[b],row=r,**stats[b,r]) for b in range(4) for r in cfg.ROWS],
        matched_pairs=pairs,fronts=fronts,measured_errors=err,raw_frozen_targets=issued,
        cleanup=bool(process_ok and clean),P1_qualified=False,coupon_unobservable_proven=False,qualification_min_partial_per_band=cfg.MIN_PARTIAL,
        holdout_access=False,online_attempts=0,no_M7=True,stop=True))
    files=[*cfg.OWN,cfg.PROTO,*sorted(cfg.OUT.glob('*.json'))]
    cfg.put(cfg.OUT/'delivery_manifest.json',dict(status=status,parent=cfg.PIN,head=cfg.base.HEAD,
        sha256={cfg.base.key(p):cfg.sha(p) for p in files},
        external={str(folder.relative_to(cfg.STORE)/'episode.json'):cfg.sha(folder/'episode.json') for folder,_ in eps},
        external_binding='Each episode pins every registered sensor and scorer packet by SHA-256. Temporary scene files are not data.',
        no_M7=True,holdout_access=False))
    print(status,cfg.sha(cfg.OUT/'delivery_manifest.json'),flush=True)


if __name__=='__main__':run()
