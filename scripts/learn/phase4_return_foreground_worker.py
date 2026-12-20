"""Detached image-only attribution of the unchanged foreground veto. Never returns an action."""
from unittest.mock import patch

import numpy as np

import phase4_bank_projection_worker as prior
from phase4_bank_projection_worker import projection,source
from phase4_distal_wall_worker import SETTINGS

PRIMARY = (.85,'p00')
VETO = 'flush_or_foreground_veto'


def trace_aperture(call,reader,decoded,record,result):
    xy,vis,_,_,off,mask,_,_ = decoded
    if 'apex' not in record:
        return dict(reason=result['reason'],sampled=False)
    (apex,reason),local = call(reader._aperture,(xy,vis),np.where(mask==5,6,mask),
                               record['depth'],record['K'])
    assert reason==record['reason'] and (apex is None)==(reason is not None)
    out = dict(reason=reason,sampled='ds' in local and 'local' in local,
               origin=off.tolist(),apex=(xy[2]+off).tolist())
    if out['sampled']:
        uv,z,levels = local['local']+off,local['ds'],local['levels']
        assert len(uv)==len(z) and len(levels)==2
        bad = (z>0.) & (z<=max(levels)+.002)
        assert bool(bad.any())==(reason==VETO)
        out.update(levels=levels,pixels=uv.tolist(),returns=z.tolist(),blocked=uv[bad].tolist())
    else:
        assert reason!=VETO
    return out


def compare(call,net,mode,frame,s,token,args):
    if token is None:
        return source.study.ORIGINAL(call,net,mode,frame,s,token,args)
    _,reader,_,scale,bundle = args
    rows = []
    def measure(method,decoded,depth,k):
        raw,loc = call(method,decoded,depth,k)
        evidence = {}
        def describe(record):
            obs = scale.observation(record,None)
            return dict(mm=obs['mm'],**scale.issue(obs,bundle['head'],bundle['q_single']))
        try:
            front = projection.aperture.locate(*frame)
            evidence['front'] = front
            projection.verify(raw,reader,method,decoded,depth,k,front,describe,evidence)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            accepted = False
        else:
            accepted = True
        rows.append(dict(aperture=trace_aperture(call,reader,decoded,loc,raw),accepted=accepted,
                         proof=dict(evidence,accepted=accepted) if (gain,phase)==PRIMARY else None))
        return raw,loc
    with patch.object(source.study.track.optics,'response',source.study.grid.NATIVE):
        for i,(gain,phase) in enumerate(SETTINGS):
            _,event = source.study.ORIGINAL(measure,net,phase,frame,(gain,.20),token,args)
            assert len(rows)==i+1 and event['event']['setting']==[gain,.20]
            rows[i].update(field=[gain,phase],raw=event['event']['reason'])
    return None,rows


if __name__=='__main__':
    with patch.object(source.study,'observed',compare):
        source.main()
