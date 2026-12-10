"""Offline guarded World B exposure probe. Never use predictions to choose a motion."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import FunctionType

import numpy as np

import s2u3a1_protocol as cfg
import diag_stage2_world_b_bounds_v1 as diag
import stage2_world_b_driver_v3 as drv

SOURCE=Path(__file__).resolve()
STAGE='ab79740061a8a7551dee3de89cc9edc01bd7165e85c7f558f8326834320f18c8'


class Captured(Exception): pass


def exposures(w,r,unused):
    job=cfg.read(cfg.PROTO)['probe_jobs'][r['index']]
    assert job['seed']==r['seed']
    folder=cfg.PROBE/r['id'];folder.mkdir();r.update(frames=[],placement=[])
    e=dict(job,planned_prefixes=[3],advance_jitter_mm=[0.],relax_stages_mm=[],bias_views=[],parallax_q=None)
    def shutter(p,ignored,rec,role,recovering=False):
        if role not in ('loaded_ref','work_open'):return
        want='closed' if role=='loaded_ref' else 'open'
        for j,(pose,offset) in enumerate(zip(job['poses'],job['offsets_m'],strict=True)):
            if pose!=want:continue
            assert j==len(r['frames']);p.guard()
            assert (p.stationary() and p.closed()) if pose=='closed' else not p.closed()
            with w.truth.purpose('scenario_injection'):
                s=w.sim;target=np.asarray(s.getObjectPosition(w.by['psm2_tcp'],-1));R,t=w.camera()
                ray=target-t;assert np.linalg.norm(ray)>.037
                centre=t+.035*ray/np.linalg.norm(ray)+offset*R[:,0]
                if p.obstacle is None:
                    h=p.obstacle=s.createPrimitiveShape(s.primitiveshape_spheroid,[.004]*3,0)
                    s.setObjectInt32Param(h,s.shapeintparam_static,1);s.setObjectInt32Param(h,s.shapeintparam_respondable,0)
                    s.setObjectSpecialProperty(h,s.getObjectSpecialProperty(h)&~s.objectspecialproperty_collidable)
                h=p.obstacle;assert not s.getObjectInt32Param(h,s.shapeintparam_respondable) and not s.getObjectSpecialProperty(h)&s.objectspecialproperty_collidable
                s.setObjectPosition(h,-1,centre.tolist());actual=s.getObjectPosition(h,-1)
                assert np.allclose(actual,centre,atol=1e-7,rtol=0)
                p.positions.append(dict(offset_m=offset,position=actual))
                r['placement'].append(dict(camera=t.tolist(),tcp_world_m=target.tolist(),axis=R[:,0].tolist(),centre=actual))
            drv.shutter(p,folder,r,role);p.guard()
        if role=='work_open':raise Captured
    run=FunctionType(drv.collect.__code__,dict(drv.collect.__globals__,shutter=shutter))
    try:run(w,e,folder,r)
    except Captured:pass
    assert len(r['frames'])==3 and not r['closures'] and not r['mechanical_veto']
    assert all(f['three_green_hidden'] and all(not any(v.values()) for v in f['palette'].values()) for f in r['frames'])


def worker(job,port):
    fn=FunctionType(diag.worker.__code__,dict(diag.worker.__globals__,lock_io=lambda:cfg.start('probe'),
        SOURCE=SOURCE,OUT=cfg.PROBE,PORTS=cfg.PORTS,probe_b=exposures,PURPOSES=diag.PURPOSES|{'scenario_injection'}))
    res=fn(job,port,cfg.sha(SOURCE))
    m=cfg.read(cfg.checked(cfg.PROBE/(job['id']+'.json'),res['sha256']))
    assert m['truth_strict'] and m['unauthorized_truth_reads']==0
    safe=(len(m['rcm'])==4 and all(x['collision_blocks']==x['failures']==0 and x['max_drift_m']<=.0005 for x in m['rcm'])
          and m.get('final_model',{}).get('torn',1)==0)
    folder=cfg.PROBE/job['id']
    if not folder.exists():folder.mkdir()
    cfg.put(folder/'manifest.json',m)
    assert cfg.sha(folder/'manifest.json')==res['sha256']
    return dict(index=job['index'],guard_ok=safe,frames=len(m.get('frames',[])),**res)


def main():
    cfg.start('probe');pr=cfg.read(cfg.PROTO)
    assert not diag.pid_list() and not any(drv.u1.port_open(n) for p in cfg.PORTS for n in (p,p+20))
    jobs=[dict(j,probe='tcp',id=f"ep{j['index']:05d}") for j in pr['probe_jobs']]
    runs=[]
    if cfg.PROBE.exists():
        plan=cfg.read(cfg.PROBE/'plan.json')
        assert plan['jobs']==jobs and plan['protocol']==cfg.sha(cfg.PROTO) and plan['stage_sha256']==STAGE
        assert plan['source']==cfg.read(cfg.OUT/'probe_initial_runner.json')['sha256'] and not (cfg.OUT/'probe_capture.json').exists()
        for j in jobs[:4]:
            p=cfg.PROBE/j['id'];m=cfg.read(p/'manifest.json');h=cfg.sha(p/'manifest.json')
            assert cfg.sha(p.with_suffix('.json'))==h and all(m[k]==v for k,v in j.items())
            assert m['outcome']=='complete' and m['ports_free'] and m['exited'] and m['truth_strict'] and not m['unauthorized_truth_reads']
            assert m['final_model']['torn']==0 and all(x['collision_blocks']==x['failures']==0 and x['max_drift_m']<=.0005 for x in m['rcm'])
            assert len(m['frames'])==3 and all(cfg.checked(p/f['name'],f['sha256']) for f in m['frames'])
            runs.append(dict(index=j['index'],id=j['id'],sha256=h,outcome='complete',guard_ok=True,clean=True,frames=3,error=None))
        assert all(not (cfg.PROBE/j['id']).exists() and not (cfg.PROBE/(j['id']+'.json')).exists() for j in jobs[4:])
        cfg.put(cfg.OUT/'probe_resume_receipt.json',dict(previous_source=plan['source'],corrected_source=cfg.sha(SOURCE),retained=runs.copy(),
            remaining_seeds=[j['seed'] for j in jobs[4:]],physics_or_sensor_changes=False))
    else:
        cfg.PROBE.mkdir()
        cfg.put(cfg.PROBE/'plan.json',dict(stage_sha256=STAGE,jobs=jobs,ep6=None,protocol=cfg.sha(cfg.PROTO),source=cfg.sha(SOURCE)))
    with ProcessPoolExecutor(4) as pool:
        for i in range(len(runs),12,4):
            wave=list(pool.map(worker,jobs[i:i+4],cfg.PORTS));runs+=wave
            print([(w['index'],w['outcome'],w['frames']) for w in wave],flush=True)
            if not all(x['clean'] and x['guard_ok'] and x['outcome']=='complete' for x in wave):break
    free=not any(drv.u1.port_open(n) for p in cfg.PORTS for n in (p,p+20));pids=diag.pid_list()
    cfg.put(cfg.OUT/'probe_capture.json',dict(passed=len(runs)==12 and all(x['clean'] and x['frames']==3 and x['guard_ok'] for x in runs) and free and not pids,
             runs=runs,ports_free=free,residual_pids=pids,plan_sha256=cfg.sha(cfg.PROBE/'plan.json')))


if __name__=='__main__':main()
