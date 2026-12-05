"""Guarded, truth-scripted geometry acquisition; sensor pixels never choose a movement."""
import math
import sys
import traceback

import numpy as np

import s2o1_partial_protocol_v1 as cfg
import s2o1_sim_session_v1 as host
import run_stage2_s2c_closed_loop_v3_6 as live
from diag_stage2_world_b_bounds_v1 import pid_list
from seam_damage_v2 import within_envelope
from stage2_world_b_driver_v3 import MotionVeto, require, row_labels
from throughput_probe import port_open


def unit(x):
    norm=float(np.linalg.norm(x));require(np.isfinite(norm) and norm>1e-8,'degenerate fixture geometry')
    return x/norm


def geometry(w):
    with w.truth.purpose('dataset_label'):
        nodes=w.truth.nodes()
    centres=nodes[:,11:13].mean(1)
    d=unit(centres[10]-centres[0]);chord=(nodes[0:11,14]-nodes[0:11,9]).mean(0)
    op=unit(chord-d*float(chord@d))
    require(np.isfinite(nodes).all() and np.all(np.diff(centres[:11]@d)>0),'folded/nonfinite centreline')
    return centres,d,op


def tip_coordinate(centres,tip):
    seg=np.diff(centres,axis=0);u=np.clip(np.sum((tip-centres[:-1])*seg,axis=1)/np.sum(seg*seg,axis=1),0,1)
    q=centres[:-1]+seg*u[:,None];dist=np.linalg.norm(q-tip,axis=1);i=int(np.argmin(dist))
    return float(i+u[i]),float(1000*dist[i])


def qsolve(w,target,d,op):
    current,wrist=w._tool_q(w.cutter)
    try:return live.solve_inplane(w.args.model.pose,current,w._tool_limits(w.cutter,wrist),target,d,op)['q']
    except live.Stop as exc:raise MotionVeto(str(exc)) from exc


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
        centres,d,op=geometry(w);phase=job['phase_tenths']/10
        end=centres[r-1]*(1-phase)+centres[r]*phase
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
        actual=(1-phase)*cs[r-1]+phase*cs[r];aligned(tip,jaw,hinge,actual,.0015)
        remain=live.optical_fsm.sweep_room(blades,tip,jaw,hinge,d,cs[10])
        require(remain>=0,'fresh open sweep veto')
        station,lateral=tip_coordinate(cs,tip)
        executed=dict(planned_tip_station_mm=r-1+phase,fk_tip_station_mm=station,lateral_mm=lateral,
            preclose_sweep_room_mm=1000*remain,commanded_advance_mm=step*1000)
        p.jaw(False);p.tool(approach,True);p.tool(entrance,True)
        paired(r,executed)
    p.guard();require(p.stationary() and p.closures==4,'incomplete acquisition')


def run():
    cfg.boundary('capture');spec=cfg.verify();assert not pid_list() and not any(port_open(i) for i in (25310,25330))
    assert not any(cfg.STORE.iterdir())
    cfg.put(cfg.OUT/'scan_started.json',dict(registration=cfg.sha(cfg.OUT/'registration.json'),jobs=len(spec['jobs'])))
    attempts=[]
    for job in spec['jobs']:
        folder=cfg.STORE/f"ep{job['index']:03d}";folder.mkdir();scratch=folder/'scratch';scratch.mkdir()
        rec=dict(job=job,protocol=cfg.sha(cfg.PROTO),outcome='not_complete',attempt=1,frames=[])
        try:
            with host.world(job['guide_band_m'],scratch,rec) as (w,p,ready):collect(w,p,ready,job,folder,rec)
            rec['outcome']='complete'
        except Exception as exc:
            rec.update(outcome='hard_stop',error=str(exc),traceback=traceback.format_exc())
        cfg.put(folder/'episode.json',rec)
        attempts.append(dict(index=job['index'],outcome=rec['outcome'],frames=len(rec['frames']),sha256=cfg.sha(folder/'episode.json')))
        print(job['index'],rec['outcome'],len(rec['frames']),rec.get('error',''),flush=True)
        if rec['outcome']!='complete':break
    cfg.put(cfg.OUT/'scan_receipt.json',dict(protocol=cfg.sha(cfg.PROTO),attempts=attempts,
        completed=sum(x['outcome']=='complete' for x in attempts),unattempted=len(spec['jobs'])-len(attempts)))


if __name__=='__main__':run()
