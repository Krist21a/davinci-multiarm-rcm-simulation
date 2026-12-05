"""Guarded truth acquisition with continuous material-station interpolation."""
import math

import numpy as np

from s2o1_partial_capture_v1 import cfg, geometry, host, live, qsolve, require, row_labels, tip_coordinate, within_envelope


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
        station0=r-1+job['phase_um']/1000.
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
    p.guard();require(p.stationary() and p.closures==4,'incomplete acquisition')
