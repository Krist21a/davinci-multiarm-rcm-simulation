"""P1b fixed 23-phase development acquisition, sensor-only replay and scorer boundaries."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np

import s2o1_partial_v1_1 as old
from diag_stage2_world_b_bounds_v1 import pid_list
from throughput_probe import port_open


NAME='s2o1_partial_observability_v1_2'
OUT=old.OUT.with_name(NAME)
STORE=old.STORE.with_name(NAME)
PROTO=old.PROTO.with_name(NAME+'.json')
PARENT='f60ffc74645aebc275946e58506ef4069adaa0d14185fa93c13d7874bc7bed26'
LAND='5960f701eb082bc511f4801a7f76c8a8ea08a30efddb834276677d3d19368a78'
PORTS=(24950,24951,24952,24953)
HERE=Path(__file__).resolve().parent
OWN=[HERE/n for n in ('s2o1_boundary_v1_2.py','s2o1_lane_v1_2.py','s2o1_collect_v1_2.py','s2o1_probe_v1_2.py')]
read,sha,put=old.read,old.sha,old.put


def jobs():
    return [dict(index=4*j+b,seed=4101000+4*j+b,phase_um=phase,guide_band_m=band,
        appearance_seed=4101000,sigma_m=.0005,rgbd_seed_base=512*(4101000+4*j+b),
        split='fit' if j%2==0 else 'check',targets=[3,5,7,9])
        for j,phase in enumerate(range(-400,151,25)) for b,band in enumerate(old.BANDS)]


def boundary(mode,index=None):
    assert __debug__ and sys.flags.dont_write_bytecode
    def guard(event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.remove','os.rename','os.rmdir','os.truncate','os.link','os.symlink'):
            return
        for raw in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(raw,(os.PathLike,str,bytes)):continue
            p=Path(os.path.abspath(os.fsdecode(raw)))
            if any(k in str(p).lower() for k in ('h1_holdout','holdout_h1','h2_confirm','confirm_h2')):
                raise PermissionError('locked split')
            if not (p.is_relative_to(old.ROOT) or p.is_relative_to(old.base.EXT)):continue
            here=p.is_relative_to(STORE)
            if here and mode in ('replay','fit','predict','evaluate') and p.name=='episode.json' or (
                    here and mode in ('replay','fit','predict','evaluate') and 'scorer' in p.parts):
                ep=p.relative_to(STORE).parts[0]
                if mode in ('replay','predict') or mode=='fit' and jobs()[int(ep[2:])]['split']!='fit':
                    raise PermissionError('unreleased scorer data')
            if event in ('os.listdir','os.scandir'):continue
            if event=='open' and not args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):continue
            exclusive=event=='open' and args[2]&os.O_EXCL
            if mode=='plan' and (event=='os.mkdir' and p in (OUT,STORE) or exclusive and p in (PROTO,OUT/'registration.json')):continue
            if mode=='worker' and p.is_relative_to(STORE/f'ep{index:03d}') and (
                    event=='os.mkdir' or exclusive or event=='open' and 'scratch' in p.relative_to(STORE).parts):continue
            names={'capture':('scan_started.json','scan_receipt.json'),'replay':('frozen_read_replay.json','features.npz'),
                'fit':('development_fit.json','probe.npz'),'predict':('blind_predictions.json',),
                'evaluate':('decision.json','delivery_manifest.json')}
            if exclusive and p.parent==OUT and p.name in names.get(mode,()):continue
            raise PermissionError('unauthorized write: '+str(p))
    sys.addaudithook(guard)


def sources():
    return {old.base.key(p):sha(p) for p in OWN}


def plan():
    boundary('plan')
    assert not any(p.exists() for p in (OUT,STORE,PROTO))
    assert all(b'\r' not in p.read_bytes() for p in OWN)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=old.ROOT,text=True).strip()==old.base.HEAD
    prior=read(old.base.checked(old.OUT/'delivery_manifest.json',PARENT))
    assert prior['status']=='P1A_INCONCLUSIVE_PAIR_COVERAGE'
    for n,h in prior['sha256'].items():old.base.checked(old.ROOT/n,h)
    old.verify()
    land=old.OUT.with_name('s2o1_landing_v1')
    for name,h in read(old.base.checked(land/'delivery_manifest.json',LAND)).items():old.base.checked(land/name,h)
    assert shutil.disk_usage(old.base.EXT).free>30*1024**3
    OUT.mkdir();STORE.mkdir()
    put(PROTO,dict(parent=PARENT,landing=LAND,head=old.base.HEAD,sources=sources(),jobs=jobs(),
        scope='Old unprinted non-anatomical sheet. Fixed development feasibility only, no online actions, acceptance seeds, training of production readers, or topology changes.',
        historical_sources=sha(old.PROTO),ports=PORTS,ws_ports=[p+20 for p in PORTS],attempts_per_job=1,
        scan='23 phases from -0.400 to +0.150 mm by 0.025 mm x four bands. True piecewise interpolation on freshly deformed material centerline. Independent simulator start per episode, 3/5/7/9 successive guarded bites, closed WORK and REVIEW including uncut references. No adaptive changes, backfills or shutter retries.',
        dispatch='Four lanes in fixed waves. Stop subsequent dispatch on any infrastructure, purity, cleanup or mechanical failure. Retain all in-flight results and unattempted slots. Guard/sweep/RCM inherited. Check global PID and RPC/WS also at seal.',
        split='Whole physical episode; all bands of the same phase family on one side (alternate ordered phases fit/check). Common appearance across both classes/phases, distinct noisy draws. This deterministic-grid pilot is not powered evidence over independent operational variations.',
        blind='Lock sensor indices and packet digests separately from labeled episode records. No scorer access during sensor-only feature extraction / frozen v3.6 sequential READ replay. Lock all replies. Fit stage may open only fit labels; lock model, predict all check episodes without any labels, then open check scorer records. Height, width, noise, pose and appearance held fixed within pairs; no FK, guide, seed, tick, target command or edges as probe predictors.',
        classes='Primary row 9 partial exactly (8,9), clean full (9,9); (9,10) and other structural states counted separately. Same definition relative to r for descriptive rows 3/5/7. Same exposure-independent baseline and WORK/REVIEW edge equality. Report phase curves and excluded counts.',
        pairs='Within band,row,split,appearance; opposite measured class, different episodes, exact K, same R/t within 1e-7 for both views, absolute measured preclose FK station difference <=0.15 mm. Maximum cardinality then minimum total FK difference, no reuse per row. Never filter by reader availability. Report RGB/native/noisy pair distances for row 9.',
        probe='Single deterministic two-scale diagonal nearest-centroid optical probe, terminal REVIEW vs same-episode uncut REVIEW. Fixed deployed center crop x384:896 y224:736; block means 2 and 8 px of signed RGB change /255 and clipped noisy-depth change +/-3 mm /3 (invalid=0). Fit using BOTH sides of row-9 matched fit pairs; top 128 absolute standardized class contrasts (common pooled variance + 0.02^2; stable descending sort). Score = sum whitened contrasts around midpoint; positive means partial, tie means partial. Lock coefficient/index file. No test-informed ROI/threshold/model selection. Tabulate both all eligible cases and matched pairs per band, by physical episode.',
        development_gate='All 92 complete, guard/integrity/cleanup pass. At least TWO disjoint row-9 pairs per band in EACH half; on check, partial recall and clean-full recognition each >=80% per band both on matched cases and on all eligible cases. Any miss/full errors still reported. Inadequate pairs -> INCONCLUSIVE_PAIR_COVERAGE; sufficient pairs but gate fails -> PROBE_NOT_QUALIFIED (not impossibility). Passing is feasibility ONLY.',
        powered='Only if development gate passes: freeze model, separately register fresh four-lane study BEFORE any acquisition. Require per-band one-sided 95% exact partial miss upper <=1%, >=80% clean-full accuracy. Need >=299 independent partial test episodes per band at zero errors; same-state rerenders/noise and repeated fixed trajectories are not independent mechanical realizations. No automatic replacement, D3 or online release from pilot.',
        holdout_access=False,no_M7=True,formal_online_attempts=0))
    put(OUT/'registration.json',dict(protocol=sha(PROTO),parent=PARENT,head=old.base.HEAD))


def verified():
    p=read(old.base.checked(PROTO,read(OUT/'registration.json')['protocol']))
    assert p['parent']==PARENT and p['sources']==sources() and p['jobs']==jobs()
    return p


def process_check():
    ports={str(p):not port_open(p) for x in (*PORTS,25310) for p in (x,x+20)}
    sims=pid_list();obs=old.base.observer_pids()
    return dict(simulator_pids=sims,observer_pids=obs,free=ports,ok=not sims and not obs and all(ports.values()))


def worker(i):
    boundary('worker',i);verified()
    from s2o1_collect_v1_2 import collect
    from s2o1_lane_v1_2 import world
    from stage2_world_b_driver_v3 import require
    assert collect.__globals__['require'] is require and collect.__globals__ is not globals()
    job=jobs()[i];port=PORTS[i%4]
    assert read(OUT/'scan_started.json')['protocol']==sha(PROTO)
    folder=STORE/f'ep{i:03d}';folder.mkdir();scratch=folder/'scratch';scratch.mkdir()
    rec=dict(job=job,protocol=sha(PROTO),port=port,outcome='not_complete',attempt=1,frames=[])
    try:
        with world(job['guide_band_m'],scratch,rec,port) as (w,p,ready):
            collect(w,p,ready,job,folder,rec)
        assert rec['strict'] and rec['unauthorized']==0 and rec['sim_exited'] and rec['ports_free'] and not rec['cleanup_errors']
        assert rec['closed'] and rec['closures']==4 and len(rec['frames'])==10 and not rec['mechanical_veto']
        assert rec['final_tissue']['torn']==0 and not rec['final_tissue']['torn_events']
        assert len(rec['final_rcm'])==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in rec['final_rcm'])
        for j,f in enumerate(rec['frames']):
            assert (f['serial'],f['rgbd_seed'])==(j,job['rgbd_seed_base']+j) and not any(f['palette'].values())
            assert set(f['hidden'])=={'psm1','psm2','psm3'} and all(v[1]==0 for v in f['hidden'].values())
        rec['outcome']='complete'
    except Exception:
        rec.update(outcome='hard_stop',error=traceback.format_exc())
    keys=('serial','role','file','sha256','tick','R','t','K')
    put(folder/'sensors.json',[{k:f[k] for k in keys} for f in rec['frames']])
    put(folder/'episode.json',rec)
    put(folder/'receipt.json',dict(index=i,outcome=rec['outcome'],frames=len(rec['frames']),
        attempt=1,episode=sha(folder/'episode.json'),sensors=sha(folder/'sensors.json'),error=rec.get('error')))
    return rec['outcome']=='complete'


def capture():
    boundary('capture');verified()
    ready=process_check()
    assert ready['ok'] and not any(STORE.iterdir())
    put(OUT/'scan_started.json',dict(protocol=sha(PROTO),process_check=ready))
    records=[]
    def launch(i):
        return subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'worker',str(i)],check=False).returncode
    with ThreadPoolExecutor(4) as pool:
        for j in range(0,len(jobs()),4):
            indices=range(j,j+4)
            codes=list(pool.map(launch,indices))
            for i,code in zip(indices,codes,strict=True):
                p=STORE/f'ep{i:03d}'/'receipt.json'
                record=read(p) if p.is_file() else dict(index=i,frames=0,outcome='missing_receipt')
                records.append(dict(record,returncode=code,receipt_sha=sha(p) if p.is_file() else None))
            print('wave',j//4+1,[(r['index'],r['outcome']) for r in records[-4:]],flush=True)
            if any(r['returncode'] or r['outcome']!='complete' for r in records[-4:]):break
    proc=process_check()
    put(OUT/'scan_receipt.json',dict(protocol=sha(PROTO),attempts=records,unattempted=len(jobs())-len(records),
        complete=sum(r['outcome']=='complete' for r in records),process_check=proc))
    return len(records)==len(jobs()) and all(r['returncode']==0 and r['outcome']=='complete' for r in records) and proc['ok']


if __name__=='__main__':
    act=sys.argv[1]
    if act=='plan':plan()
    elif act=='worker':raise SystemExit(0 if worker(int(sys.argv[2])) else 1)
    elif act=='capture':raise SystemExit(0 if capture() else 1)
    else:raise ValueError(act)
