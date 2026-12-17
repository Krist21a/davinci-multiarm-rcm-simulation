"""Check an existing 2 mm tool displacement proposal against an earlier independent optical axis."""
import numpy as np

import phase4_second_start as restage
import phase4_second_interlock as heading
from phase4_second_interlock import check,distance,geo,orientation,direction_error,reference,reading


def proposal(uncut,plan,frames,rows,station,model,limits,protocol,settings):
    ref = reference.reference(uncut,station)
    record = restage.project(plan,frames,rows,station,model,limits,protocol,settings)
    check([r['steps'] for r in rows]==[264,265] and [r['shutter']['serial'] for r in rows]==[13,14],
          'out-of-sequence near views')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    checks = []
    for frame,row,candidate in zip(frames,rows,record['projections'],strict=True):
        item = reading(frame,row,R,t,model)
        q,u,v = item['q'],item['u'],item['v']
        check(row['consumed'] is True and row['stamp']>ref['stamp'] and row['digest']!=ref['digest']
              and row['shutter']['sensor']==ref['sensor'] and candidate['digest']==row['digest']
              and max(direction_error(a,b) for a,b in zip((u,v),ref['axes'][:2],strict=True))<=2.,
              'changed optical axes')
        start,end = [model.pose(geo.array(candidate[k],(6,))) for k in ('start_q','hypothetical_q')]
        # Neither the old projection nor the new veto moves an observed landmark.
        origin = item['front']
        original = orientation(ref,origin,model,start,end)
        current = orientation(dict(axes=[u,v]),origin,model,start,end)
        checks.append(dict(current=current,reference=original))
        check(distance(start[:,3],model.pose(q)[:,3])==candidate['closed_mm']
              and distance(start[:,3],end[:,3])==candidate['travel_mm'],'changed displacements')
    return dict(record,checks=checks,reference=ref['digest'],
                accepted=all(v[k]['ok'] for v in checks for k in ('current','reference')))


def command(record):
    # Only the closed start is returned. An opening would require another live observation and decision.
    joined = [dict(p,**test) for p,test in zip(record['projections'],record['checks'],strict=True)]
    return heading.closed_adjustment(dict(record,projections=joined,target_repeat_mm=record['repeat_mm']))
