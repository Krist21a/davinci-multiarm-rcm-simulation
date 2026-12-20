"""Report an optical failure stage for every frozen aperture and reprojection, without retrying."""
from unittest.mock import patch

import numpy as np

import phase4_return_foreground_worker as previous
from phase4_return_foreground_worker import projection,source,SETTINGS,VETO,trace_aperture


def stage(raw,evidence,accepted):
    if raw['mm'] is None or raw['optical'] is None:
        return 'raw:'+str(raw['reason'])
    if not raw['optical'].row10:
        return 'row10'
    if not evidence.get('measured'):
        return 'banks'
    if not evidence.get('original'):
        return 'fixed_geometry'
    if evidence['original']['status']!='TARGET_CERT':
        return 'fixed:'+evidence['original']['status']
    if 'delta_px' not in evidence:
        return 'registration'
    if not evidence.get('revised'):
        return 'projection'
    if evidence['revised']['status']!='TARGET_CERT':
        return 'revised:'+evidence['revised']['status']
    return 'accepted' if accepted else 'intersection'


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
        front = projection.aperture.locate(*frame)
        try:
            projection.verify(raw,reader,method,decoded,depth,k,front,describe,evidence)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            accepted = False
        else:
            accepted = True
        a = trace_aperture(call,reader,decoded,loc,raw)
        summary = dict(reason=a['reason'],accepted=accepted,blocked=a.get('blocked',[]))
        rows.append(dict(aperture=summary,stage=stage(raw,evidence,accepted),
                         network=raw['mm'],original=evidence.get('original'),delta=evidence.get('delta_px'),
                         revised=evidence.get('revised')))
        return raw,loc
    with patch.object(source.study.track.optics,'response',source.study.grid.NATIVE):
        for i,(gain,phase) in enumerate(SETTINGS):
            _,entry = source.study.ORIGINAL(measure,net,phase,frame,(gain,.20),token,args)
            assert len(rows)==i+1 and entry['event']['setting']==[gain,.20]
            rows[i].update(field=[gain,phase])
    return None,rows


if __name__=='__main__':
    with patch.object(source.study,'observed',compare):
        source.main()
