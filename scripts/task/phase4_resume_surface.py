"""Apply same-frame material and metal checks only to the final two closed placements."""
from contextlib import contextmanager
from unittest.mock import patch

import phase4_chain_budget as budget
import phase4_dual_front as dual
import phase4_resume_span as previous
import phase4_surface_channel as sensor
from phase4_resume_span import (clock,check,s,script,seal,MODE,WORKER,conditions,SCENARIOS,World,
                                install,validate,near,METHOD,span)

BASE = budget.prepare
a = dual.a


def measurement(frame,o,station):
    data = frame['result'].get('surface')
    check(data and frame['result']['digest']==o['digest'] and data['bias_mm']==sensor.MATERIAL_MM
          and data['edges']>=14 and data['rays']>=1200 and data['blade_samples']>=220
          and 0.<=data['scatter_mm']<.85,'missing measured surface or metal')
    R,t = a.geo.orthogonal(station['cam_R']),a.geo.array(station['cam_t'],(3,))
    for key,point in (('tip_m',o['tip']),('raw_m',o['front']),
                      ('front_m',o['front']+.001*data['delta_mm']*o['v'])):
        check(a.distance(R@a.geo.array(data[key],(3,))+t,point)<1.e-6,'unbound surface reading')
    return dict(data,digest=o['digest'])


def prepare(d,n,station,model,limits):
    if n!=3:
        return BASE(d,n,station,model,limits)
    cycle = d['cycles']['3']
    keys = a.tags(n)[:4]
    frames,rows = [cycle['images'][k] for k in keys],[d[k] for k in keys]
    pair = a.path.pair
    obs = [o for i in (0,2) for o in pair(frames[i:i+2],rows[i:i+2],station,model,'near')]
    ref = a.adjustment.reference.reference(d['observations']['settled'],station)
    axes,_ = a.live.estimate(cycle['approach'],obs,ref)
    candidate = cycle['near']['candidates'][-1]
    start,end = [model.pose(a.geo.array(candidate[k],(6,))) for k in ('start_q','hypothetical_q')]
    measured = [measurement(f,o,station) for f,o in zip(frames[2:],obs[2:],strict=True)]
    dual.check_pair(obs,measured,sensor.METAL_MM,model,start,end,ref,axes)
    # Reapply every original time, joint, orientation and reachability check on the direct
    # wall and calibrated metal. Leave both early frames and the single-use reservation intact.
    def corrected(fs,rs,*args):
        readings = pair(fs,rs,*args)
        if rs[0] is rows[0]:
            return readings
        check(rs[0] is rows[2] and rs[1] is rows[3],'unbound staged correction')
        return [dict(o,tip=dual.optical.correct(o,m,sensor.METAL_MM,start[:,3])['tip'])
                for o,m in zip(readings,measured,strict=True)]
    with patch.object(a.path,'pair',corrected):
        proof = BASE(d,n,station,model,limits)
    proof['surface'] = [dict(digest=o['digest'],correction_mm=m['delta_mm'],
           metal_bias_mm=sensor.METAL_MM,material_bias_mm=sensor.MATERIAL_MM,
           wall_gap_mm=float(1000.*((o['front']-o['tip'])@o['v'])+sensor.METAL_MM),
           face_gap_mm=float(1000.*((o['front']-o['tip'])@o['v'])+sensor.METAL_MM+m['delta_mm']))
           for o,m in zip(obs[2:],measured,strict=True)]
    return proof


@contextmanager
def development():
    with patch.object(budget.rim,'channel',sensor.channel),patch.object(budget,'prepare',prepare):
        yield


def worker(out,lua,port,jobs):
    with development():
        return previous.worker(out,lua,port,jobs)
