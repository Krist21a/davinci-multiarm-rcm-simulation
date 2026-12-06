"""Q1 bounded independent per-arm preloads; truth acquisition only."""
from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
import hashlib
import json
import math
import traceback
import numpy as np
import s2o1_boundary_v1_2 as previous
import s2o1_lane_v1_2 as lane
from s2o1_partial_capture_v1 import cfg, geometry, host, live, qsolve, require, row_labels, tip_coordinate, within_envelope


def initialize(w,preload_um,rec):
    c,drv,WORK,_ensure=lane.base.c,lane.base.drv,lane.base.WORK,lane.base._ensure
    geo=c.read(drv.cfg.PROTO)['fixture'];_ensure(w.truth.strict and not w.markers and w.check_roles()[0] and w.call('homeRCM') is True,'role/home')
    w.steps(20)
    for q in w.task['planning']['command_sequence_checked'][:2]:_ensure(w.call('setRCMTarget',w.index[w.cutter],*q) is True,'ready approach')
    w.steps(30);_ensure(w.jaws_closed() and w.command(w.view,*WORK,25),'initial camera')
    ready=w._tool_q(w.cutter)[0].copy();_ensure(np.array_equal(ready,geo['ready_q']),'ready drift')
    base=w.fixture(geo)
    for a in (w.primary,w.assist):
        ok,msg=w.grasp(a,w.grasp_points[a]);_ensure(ok,msg)
    assert type(preload_um) is list and len(preload_um)==2 and all(type(v) is int and 165<=v<=200 for v in preload_um)
    steps={a:v/1e6 for a,v in zip((w.primary,w.assist),preload_um,strict=True)}
    for a,step in steps.items():_ensure(w.retract(a,step),'preload veto')
    rec['preload_events']=[dict(x) for x in w.event_log if x.get('event')=='retract']
    assert [(x['arm'],x['step'],x['accepted']) for x in rec['preload_events']]==[(a,step,True) for a,step in steps.items()]
    w.steps(30);p=drv.OfflinePort(w,base,{'terminal_target_mm':9});p.native_guard=drv.FrozenPort._guard;p.guard()
    p.travel={a:[step,step] for a,step in steps.items()}
    return p,ready

def world(band,scratch,rec,port,preload_um):
    init=partial(initialize,preload_um=preload_um,rec=rec)
    body=previous.old.bind(lane.world.__wrapped__,base=SimpleNamespace(initialize=init,ALLOWED=lane.base.ALLOWED))
    return contextmanager(body)(band,scratch,rec,port)

def collect(w,p,ready,job,folder,rec):
    work,review=live.base.u.WORK,live.base.u.REVIEW
    centres,d,op=geometry(w)
    entrance=qsolve(w,centres[0]-.005*d,d,op);p.tool(entrance,True)
    p.report['entrance_q']=entrance.tolist()
    labels=folder/'scorer';labels.mkdir()
    def paired(target,executed):
        observed=[]
        for role,pose in (('work',work),('review',review)):
            p.protected_ecm(pose)
            serial=len(rec['frames']);name=role if p.closures else role+'_ref'
            f,side=host.snap(w,p,job,serial,folder,name)
            edges=np.asarray(side['edges']);dm=p.baseline.score(edges)
            require(within_envelope(dm,9),'independent envelope refused')
            path=labels/f'edges_{serial:03d}.npz'
            table=row_labels(edges,p.baseline)
            with path.open('xb') as s:np.savez_compressed(s,edges=edges,nodes=side['nodes'],**table)
            k=dm['prefix_rows'];far=dm['farthest_partial_row_end']
            f.update(scorer=path.relative_to(folder).as_posix(),scorer_sha256=cfg.sha(path),target=target,
                closures=p.closures,prefix=k,farthest_partial=far,faces=None if not target else list(map(bool,dm['faces'][target-1])),
                label='uncut' if target==0 and k==far==0 else 'full' if k==target else 'partial' if k==target-1 and far==target else 'off_target',
                executed=executed)
            rec['frames'].append(f);observed.append(edges)
        require(np.array_equal(*observed),'structural change between closed views')
        p.protected_ecm(work)
    paired(0,None)
    for r in cfg.ROWS:
        centres,d,op=geometry(w)
        station0=r-1+job['phases_um'][cfg.ROWS.index(r)]/1000.
        j=int(np.floor(station0));f=station0-j
        end=(1-f)*centres[j]+f*centres[j+1]
        step=.003 if p.closures==0 else .002
        start=end-step*d;approach=qsolve(w,start,d,op);p.tool(approach,True)
        model=w.args.model;blades=model.blade_local();T=model.pose(w._tool_q(w.cutter)[0])
        tip,jaw,hinge=T[:,3],T[:,2],T[:,0]
        def aligned(tip,jaw,hinge,point,lat):
            require(abs(hinge@op)>=math.cos(math.radians(5)) and abs(jaw@op)<=math.sin(math.radians(5))
                and jaw@d>=math.cos(math.radians(15)) and np.linalg.norm(np.cross(point-tip,d))<=lat,'alignment veto')
        aligned(tip,jaw,hinge,start,.00028)
        limit=centres[10]
        room=live.optical_fsm.sweep_room(blades,tip,jaw,hinge,d,limit)
        require(room-step>=.00015 and step>=.0002,'guarded stroke reserve')
        q=qsolve(w,tip+step*d,jaw,hinge);p.jaw(True);p.tool(q,False)
        T=model.pose(w._tool_q(w.cutter)[0]);cs,d,op=geometry(w)
        tip,jaw,hinge=T[:,3],T[:,2],T[:,0]
        actual=(1-f)*cs[j]+f*cs[j+1];aligned(tip,jaw,hinge,actual,.0015)
        remain=live.optical_fsm.sweep_room(blades,tip,jaw,hinge,d,cs[10])
        require(remain>=0,'fresh open sweep veto')
        station,lateral=tip_coordinate(cs,tip)
        executed=dict(planned_tip_station_mm=station0,fk_tip_station_mm=station,lateral_mm=lateral,
            preclose_sweep_room_mm=1000*remain,commanded_advance_mm=step*1000)
        p.jaw(False);p.tool(approach,True);p.tool(entrance,True)
        paired(r,executed)
        if r==job['contrast_row']-2:
            raw=json.dumps(w.commands,separators=(',',':'),sort_keys=True,allow_nan=False).encode('ascii')
            rec['precontrast_checkpoint']=dict(commands_sha256=hashlib.sha256(raw).hexdigest(),commands=len(w.commands),tick=w.ticks)
    p.guard();require(p.stationary() and p.closures==4,'incomplete acquisition')

def worker(i, spec):
    spec.boundary('worker',i);spec.verified()
    assert collect.__globals__['require'] is require and __name__!='__main__'
    job=spec.jobs()[i];port=spec.PORTS[i%4]
    assert spec.read(spec.OUT/'scan_started.json')['protocol']==spec.sha(spec.PROTO)
    folder=spec.STORE/f'ep{i:03d}';folder.mkdir();scratch=folder/'scratch';scratch.mkdir()
    rec=dict(job=job,protocol=spec.sha(spec.PROTO),port=port,outcome='not_complete',attempt=1,frames=[])
    try:
        with world(job['guide_band_m'],scratch,rec,port,job['preload_um']) as (w,p,ready):
            collect(w,p,ready,job,folder,rec)
        assert rec['strict'] and rec['unauthorized']==0 and rec['sim_exited'] and rec['ports_free'] and not rec['cleanup_errors']
        assert rec['closed'] and rec['closures']==4 and len(rec['frames'])==10 and not rec['mechanical_veto']
        assert rec['final_tissue']['torn']==0 and not rec['final_tissue']['torn_events']
        assert len(rec['final_rcm'])==4 and all(x['failures']==x['collision_blocks']==0 and x['max_drift_m']<=.0005 for x in rec['final_rcm'])
        for j,f in enumerate(rec['frames']):
            assert (f['serial'],f['rgbd_seed'])==(j,job['rgbd_seed_base']+j) and not any(f['palette'].values())
            assert set(f['hidden'])=={'psm1','psm2','psm3'} and all(v[1]==0 for v in f['hidden'].values())
        spec.audit_episode(folder,job,rec)
        rec['outcome']='complete'
    except Exception:
        rec.update(outcome='hard_stop',error=traceback.format_exc())
    keys=('serial','role','file','sha256','tick','R','t','K')
    spec.put(folder/'sensors.json',[{k:f[k] for k in keys} for f in rec['frames']])
    spec.put(folder/'episode.json',rec)
    spec.put(folder/'packet_hashes.json',[{k:f[k] for k in ('serial','file','sha256','scorer','scorer_sha256')} for f in rec['frames']])
    spec.put(folder/'receipt.json',dict(index=i,outcome=rec['outcome'],frames=len(rec['frames']),
        packets=spec.sha(folder/'packet_hashes.json'),mechanics=spec.sha(folder/'mechanics.npz') if rec['outcome']=='complete' else None,
        attempt=1,episode=spec.sha(folder/'episode.json'),sensors=spec.sha(folder/'sensors.json'),error=rec.get('error')))
    return rec['outcome']=='complete'
