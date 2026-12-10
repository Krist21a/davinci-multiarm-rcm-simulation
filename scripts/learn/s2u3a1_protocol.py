"""Development-only U3a.1. Freeze selection rules before reading even the train nodes."""
import os
import sys
from types import SimpleNamespace

import numpy as np

import s2u3a_io_v1 as old
from s2u3a_io_v1 import ROOT,HERE,EXT,DATA,D,VIEWS,STREAMS,NS,WORK,sha,checked,read,put,key

OUT=old.OUT.with_name('s2u3a_1_v1')
MODEL=old.MODELS.with_name('u3a_1')
PROTO=old.PROTO.with_name('markerless_stage2_u3a_1_v1.json')
PROBE=EXT/'markerless_stage2_tcp_occ_probe_v1'
PORTS=(25110,25111,25112,25113)
S1=old.S1
CAD,DLL=old.CAD,old.DLL
BANDS=(.0001,.0005,.0015,None)
ROWS=((4,6,8,10),(4,5,6,7),(3,5,6,7))
PAIRS=((1,22),(1,14),(9,22))
PARENT=old.OUT/'delivery_manifest.json'
PARENT_SHA='366b1b5876af18d5640dd5efd3c42a29c4dc2812ba885c6f6fa7548e5d23a7c2'
D2_SHA=old.PINS[D/'delivery_manifest.json']
SAFE=old.SAFE
REG=SAFE/'regressions_markerless_stage2_u3a_1.json'
COV=SAFE/'fsm_unit_coverage_markerless_stage2_u3a_1.json'
LEARN=SAFE/'learning_tests_markerless_stage2_u3a_1.json'
LOCK=OUT/'pre_physics_registration.json'
PHYS=OUT/'waist_row_physics_d2train.json'
PINS={PARENT:PARENT_SHA,D/'delivery_manifest.json':D2_SHA}
for _v,_h in zip(VIEWS,('888158b7fc1f4b93e807733036e7921eb27d547af86d45936a8edfb1fe622f3a','0d7a6020be44343361e07e21968c6496786500c18ff783da431c57a75ded2265')):
    PINS[old.MODELS/f'detector_v4_2_world_b_{_v}.pt']=_h


class Boundary:
    def __init__(self,mode):
        self.mode=mode;self.allowed={*PINS,CAD,DLL}
        self.split={'physics':'D2_train','train':'D2_train','cal':'D2_cal','val':'D2_val'}.get(mode)

    def resolve(self,s):
        if s not in NS or s!=self.split: raise PermissionError('forbidden phase or split')
        return s

    def __call__(self,event,args):
        if event not in ('open','os.mkdir','os.rename','os.remove','os.listdir','os.scandir','os.link','os.symlink','os.truncate','os.rmdir'):return
        for item in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(item,(bytes,str,os.PathLike)):continue
            p=old.Path(os.path.abspath(os.fsdecode(item)))
            parts={s.casefold() for s in p.parts}
            if parts&{'h1_holdout','holdout_h1','h2_confirm'}:raise PermissionError('holdout locked')
            if not (p.is_relative_to(ROOT) or p.is_relative_to(EXT)):continue
            write=event not in ('open','os.scandir','os.listdir') or event=='open' and args[2]&(os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_APPEND|os.O_RDWR)
            if write:
                ex=event=='open' and bool(args[2]&os.O_EXCL)
                if p==PROTO and ex and self.mode=='physics':continue
                if p.is_relative_to(OUT) and (ex or event=='os.mkdir'):continue
                if p.is_relative_to(MODEL) and self.mode in ('register','train') and (ex or event=='os.mkdir'):continue
                if p.is_relative_to(PROBE) and self.mode=='probe' and event in ('open','os.mkdir','os.rename'):continue
                if self.mode=='regression' and (p==SAFE and event=='os.mkdir' or p in (REG,COV,LEARN) and event=='open' and not p.exists()):continue
                raise PermissionError('frozen write: '+str(p))
            for s in (*NS,'D_train','D_cal','D_val'):
                if s.casefold() in parts and (p not in self.allowed or s in NS and s!=self.split):raise PermissionError('unbound split read')
            if p.is_relative_to(EXT) and p not in self.allowed and not (
                p.is_relative_to(MODEL) and self.mode in ('train','val','seal') or
                p.is_relative_to(PROBE) and self.mode in ('probe','probe_score','seal')):
                raise PermissionError('unbound raw read')
            if self.mode in ('physics','train','cal') and (p.is_relative_to(ROOT/'validation/task/m6_hinge_support_v3') or
                    p.parent==old.OUT and p.name.startswith(('eval_','latency','decision'))):
                raise PermissionError('no validation/legacy results for design')


def start(mode):
    assert __debug__ and sys.flags.dont_write_bytecode
    g=Boundary(mode);sys.addaudithook(g)
    for p,h in PINS.items(): checked(p,h)
    if mode!='register':
        l=read(LOCK);assert l['source_sha256']==sha(old.Path(__file__)) and l['parent_sha256']=={key(p):h for p,h in PINS.items()}
    if mode not in ('register','physics'):
        pr=read(PROTO);assert pr['selection_plan_sha256']==sha(LOCK) and pr['physics_sha256']==sha(PHYS)
    return g


def register():
    start('register');assert not any(p.exists() for p in (OUT,MODEL,PROBE,PROTO,REG,COV,LEARN))
    parent=read(PARENT);assert not parent['all_gates_passed']
    view_rng=np.random.default_rng(244000);views=np.column_stack([(view_rng.permutation(12)+.5)/12 for _ in range(3)])
    work=(np.array([-2.,-1.5,.078])+views*[6.5,6.,.010]).tolist()
    jobs=[dict(index=i,seed=244000+i,guide_band_m=BANDS[i%4],ecm_work_ep=work[i],sigma_m=[0,.00025,.0005,.001][(i+i//4)%4],
               scenario='tcp_probe',terminal_target_mm=7,appearance_seed=244000+i,
               poses=['closed','open','open'] if i%2==0 else ['closed','closed','open'],offsets_m=[0.,.0004,-.0004]) for i in range(12)]
    OUT.mkdir();MODEL.mkdir()
    put(LOCK,dict(scope='S2-U3a.1 simulation only, no online movement control, no U3b. D2_val is a reused development split, not independent confirmation.',
        source_sha256=sha(old.Path(__file__)),parent_sha256={key(p):h for p,h in PINS.items()},
        physical=dict(rows=ROWS,pairs=PAIRS,reference='loaded_ref minus current 3D chord, mm; unscaled MAD across 4 rows, no dropping rows.',
            eligible='Every one of 32 episodes x four holds x three pairs has MAD <= .15; every initial median > .12. Tabulate strict monotonicity of each full curve, not substituted by median curve.',
            select='Eligible waist candidate with smallest maximum MAD, tie-break pooled median MAD, then (4,5,6,7). No other candidates or restarts. If neither qualifies block waist training/validation; independent detector/probe continue.'),
        training=read(old.PROTO)['outboard_fit'],detector='Freeze both prior final weights and original D2_cal sigma; no new gradients or gate calibration.',
        equivalence='All 1405 D2_cal frames, same learned observations per stream, four domains. Require 100% identical accept AND reason, median and p95 TCP discrepancy <0.02mm, independently compare common accepted TCP error p50/p95, signed z and >2mm tail: no change beyond 1e-6 mm numerical tolerance, exact outlier counts. No D2_val design input. Reuse native TRF and all gates; fall back to full field if any candidate silhouette may leave the tile.',
        outboard_gates=dict(min_ref=57,min_first=11,min_final=11,min_monotone_requested=11,min_monotone_original=12,
            disclosure='Report both monoticity counts; retain original 12/12 for no-regression status. All other frozen U3a thresholds unchanged.',deadband_mm=.12,max_mad_mm=.15,cycle_px=1.5,min_nominal_valid=.9,max_false_pull=0,max_gap_mae_mm=.10,all_controls_reject=True),
        detector_gates=read(old.PROTO)['detector_gates'],probe_jobs=jobs,ports=PORTS,
        probe='One fresh isolated World B instance/seed. 3 native paired exposures: 0,+0.4,-0.4 mm horizontal shifts. Each seed exercises both closed entrance and open working pose. For each exposure re-aim sphere centre 35mm on true camera-to-psm2_tcp ray with scenario_injection, then apply offset. True blocked = tip_hits[0] and independent native point_status depth_blocked. >=30 frames and all 12 seeds, zero false accepts per domain. Separate any jaw pixels only, individual blade tips, and ambiguous/other statuses; never infer wrist identity from jaw raster overlap.',
        latency='20 valid warmups then >=200 distinct valid D2_val frames per camera, serial RGB-D GPU+CPU wall including gate, without noise synthesis. p50/p95/p99; both p95<=120ms and margin>=80ms; original budget 200ms retained.',
        sealing='Never alter old archive, replace vetoed exposures, or tune after seeing reused D2_val.'))


def pct(x):
    a=np.asarray(x,float)
    return dict(n=len(a),**{k:float(np.percentile(a,q)) if len(a) else None for k,q in [('min',0),('p50',50),('p95',95),('max',100)]})


def phys():
    g=start('physics');records=[]
    for m,h in old.episodes(g,'D2_train'):
        e=m['episode']
        if e['scenario']!='relax_large':continue
        frames=[f for f in m['frames'] if f['role'] in ('loaded_ref','relax_hold')]
        assert [f['role'] for f in frames]==['loaded_ref']+['relax_hold']*4 and e['relax_stages_mm'][0]==-1.5
        points=[]
        for f in frames:
            with old.packet(g,m,f) as a: xyz=a['label_nodes']
            assert xyz.shape==(14,24,3) and np.isfinite(xyz).all();points.append(xyz)
        for rows in ROWS:
            for l,r in PAIRS:
                lengths=[1000*np.linalg.norm(p[list(rows),l]-p[list(rows),r],axis=1) for p in points]
                d=lengths[0]-np.asarray(lengths[1:]);med=np.median(d,axis=1);mad=np.median(abs(d-med[:,None]),axis=1)
                records.append(dict(seed=e['seed'],band=e['guide_band_m'],rows=rows,pair=[l,r],offset=e['relax_stages_mm'],
                    hashes=[f['sha256'] for f in frames],row_delta_mm=d.tolist(),median_mm=med.tolist(),mad_mm=mad.tolist(),
                    strict_monotone=bool(np.all(np.diff(med)<0)),passes=bool(max(mad)<=.15 and med[0]>.12)))
    assert len(records)==32*9 and len({r['seed'] for r in records})==32
    summary={};eligible=[]
    for rows in ROWS:
        rs=[r for r in records if r['rows']==rows];mads=[v for r in rs for v in r['mad_mm']]
        bad={r['seed'] for r in rs if not r['passes']};key0=','.join(map(str,rows))
        summary[key0]=dict(eligible=not bad,passing_trajectories=32-len(bad),failed_seeds=sorted(bad),mad_mm=pct(mads),
            initial_gap_mm=pct([r['median_mm'][0] for r in rs]),monotone_curves=sum(r['strict_monotone'] for r in rs),total_curves=len(rs),
            strata={f'{band}/{pair[0]},{pair[1]}':dict(mad_by_hold=[pct([r['mad_mm'][j] for r in rs if r['band']==band and tuple(r['pair'])==pair]) for j in range(4)],
                monotone=sum(r['strict_monotone'] for r in rs if r['band']==band and tuple(r['pair'])==pair)) for band in BANDS for pair in PAIRS})
        if rows!=ROWS[0] and not bad:eligible.append((max(mads),float(np.median(mads)),ROWS.index(rows),rows))
    sel=min(eligible)[-1] if eligible else None
    put(PHYS,dict(selection_plan_sha256=sha(LOCK),selected=sel,episodes=32,summary=summary,records=records))
    put(PROTO,dict(**read(LOCK),selection_plan_sha256=sha(LOCK),physics_sha256=sha(PHYS),locked_rows=sel,
                   outboard_status='ROW_LOCKED' if sel else 'BLOCKED_NO_ELIGIBLE_WAIST'))
    print('locked',sel,sha(PROTO),[(k,v['passing_trajectories'],v['mad_mm'],v['monotone_curves']) for k,v in summary.items()])


if __name__=='__main__': {'register':register,'physics':phys}[sys.argv[1]]()
