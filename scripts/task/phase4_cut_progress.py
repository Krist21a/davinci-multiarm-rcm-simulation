"""Carry a single optical history from the intact reference through further measured bites."""
import numpy as np

import phase4_stationary_review as paired
import phase4_next_stroke as path
from phase4_second_bite_control import geo,distance,check

review = paired.review


def reserve(veto,plan,frames,rows,station,model):
    """Spend the live below-target reading before opening the next stroke."""
    try:
        check(veto.phase=='advance' and veto.last is not None and veto.last.status=='BELOW_CERT'
              and veto.last.closures in (1,2,3) and veto.last.prefix==1+2*veto.last.closures,
              'no unspent review')
        prefix = veto.last.prefix
        views = path.pair(frames,rows,station,model,'near')
        q,end = [geo.array(plan[k],(6,)) for k in ('q','end_q')]
        initial,terminal = model.pose(q),model.pose(end)
        axis = geo.orthogonal(plan['axes'])[1]
        travel = distance(initial[:,3],terminal[:,3])
        forward = float((terminal[:,3]-initial[:,3])@axis)
        check(rows[-1]['stamp']==plan['stamp'] and rows[-1]['shutter']['sensor']==plan['sensor']
              and [o['digest'] for o in views]==[f['digest'] for f in plan['facts']]
              and .2<=travel<=2. and abs(plan['travel_mm']-travel)<1.e-8 and forward>0.,
              'changed advance or optical timing')
        rooms = []
        for o in views:
            check(o['prefix']==prefix and np.allclose(o['q'],q,rtol=0.,atol=1.e-6)
                  and distance(terminal[:,3],o['target'])<=.40 and path.direction_error(axis,o['v'])<=2.,
                  'optical target no longer supported')
            limit = o['front']+.001*(10-prefix)*o['pitch']*o['v']
            for tip in (initial[:,3],o['tip']):
                room = paired.fsm.sweep_room(model.blade_local(),tip,initial[:,2],initial[:,0],o['v'],limit)
                check(np.isfinite(room),'missing sweep clearance')
                rooms.append(room)
        amount = veto.advance_amount(veto.last.primary,initial[:,3],axis,terminal[:,3],min(rooms))
        check(forward<=amount and travel<=9.5-veto.last.upper and veto.phase=='review',
              'stroke beyond reviewed progress or sweep')
        return dict(prefix=prefix,closures=veto.last.closures,token=list(veto.last.token),
                    forward_mm=1000.*forward,cap_mm=1000.*amount,room_mm=1000.*min(rooms),
                    start_q=q.tolist(),end_q=end.tolist(),stamp=plan['stamp'],
                    digests=[o['digest'] for o in views])
    except Exception:
        veto.phase = 'stopped'
        raise


def witness(anchor,original,prior,arrival,open_view,rows,calls,closures):
    """Use the intact-to-current span in each parked view, independent of the chart landmark."""
    check(type(closures) is int and 2<=closures<=4 and prior['closures']==closures-1
          and prior['tag']=='closed_secondary' and prior['tick']==4+8*(closures-1)
          and prior['stamp']<arrival['stamp'] and len(rows)==len(calls)==2,
          'wrong prior review')
    g = review.reference(original,anchor)
    serial = 4+8*closures
    step = 249+104*(closures-1)
    result = open_view['result']
    check(arrival['consumed'] and arrival['steps']==step-54 and result['jaw']=='open'
          and result['bound'] and result['digest']==arrival['digest']==arrival['decision']['digest']
          and arrival['shutter']['serial']==serial-2 and arrival['stamp']==arrival['shutter']['stamp']
          and prior['sensor']==arrival['shutter']['sensor']==original['shutter']['sensor']
          and np.allclose(arrival['jaws'],.5,rtol=0.,atol=1.e-6),'missing open observation')
    cue = dict(result=dict(result,span_mm=None),ms=open_view['ms'],late=not open_view['timely_200_ms'])
    check(g.observe(arrival['stamp'],arrival['digest'],cue) is None,'uncleared reference')
    readings = []
    for i,(row,call) in enumerate(zip(rows,calls,strict=True)):
        frame = row['shutter']
        check(row['steps']==step-1+i and row['stamp']==frame['stamp'] and row['consumed'] is True
              and abs(row['stamp']-arrival['stamp']-.05*(53+i))<1.e-7
              and frame['serial']==serial-1+i and frame['sensor']==prior['sensor']
              and row['q']==rows[0]['q'] and np.allclose(row['q'],original['q'],rtol=0.,atol=1.e-6)
              and row['jaws']==[0.,0.] and call['result']['jaw']=='closed'
              and row['digest']==row['decision']['digest'] and row['digest'] not in
              (prior['digest'],prior['post_digest']),'unbound parked image')
        value = g.observe(row['stamp'],row['digest'],call)
        check(value is not None and value.mm>max(prior['mm'],prior['post_mm']),'no visual progress')
        readings.append(value.mm)
    post,park = rows
    return dict(tag='closed_secondary',closures=closures,tick=serial,stamp=park['stamp'],digest=park['digest'],
                mm=readings[1],post_digest=post['digest'],post_mm=readings[0],sensor=prior['sensor'],
                q=park['q'],jaws=park['jaws'])
