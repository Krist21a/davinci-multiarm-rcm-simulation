"""Require the visible wall and fitted face to support the same closed placement."""
import phase4_closed_pair as optical
import phase4_blade_span as a


def confirm(o,measurement,bias,model,start,end,ref,axes):
    revised = optical.correct(o,measurement,bias,start[:,3])
    raw = start.copy()
    raw[:,3] = o['tip']
    seen = start.copy()
    seen[:,3] = revised['tip']
    a.check(a.path.clearance(model,raw,o['front'],o['v'])>=.40,'original clearance')
    for front in (o['front'],revised['front']):
        for pose in (seen,start):
            a.check(a.path.clearance(model,pose,front,o['v'])>=.40 and all(
                a.adjustment.orientation(dict(axes=frame),front,model,pose,end)['ok']
                for frame in (ref['axes'],axes)),'inconsistent current wall or surface geometry')
    return revised


def check_pair(obs,measurements,bias,model,start,end,ref,axes):
    a.check(len(obs)==4 and len(measurements)==2 and len({x['digest'] for x in obs})==4
            and all(o['prefix']==7 and all(a.distance(o['target'],v['target'])<=.40
                    for v in obs) for o in obs),'unexpected target drift')
    for o,m in zip(obs[2:],measurements,strict=True):
        a.check((end[:,3]-start[:,3])@o['v']>0 and a.distance(o['target'],end[:,3])<=.40,
                'unsupported terminal point')
        confirm(o,m,bias,model,start,end,ref,axes)
