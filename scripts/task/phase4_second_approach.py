"""Camera-local second approach after a verified first stroke. Closed travel only."""
import numpy as np

import phase4_first_stage as stage
from phase4_first_stage import geo,check
from phase4_near_sequence import clearance,distance,direction_error
from phase4_entry_bind import digest
import phase4_work_chart_v3 as chart_reader


def reading(frame,row,R,t,model):
    """No optical progress from a closure count or a commanded target."""
    item = frame['result']
    check(item['bound'] is True and item['jaw']=='closed' and digest(item['digest'])
          and item['digest']==row['digest'] and row['stamp']==row['shutter']['stamp']
          and np.allclose(geo.array(row['jaws'],(2,)),0.,atol=1.e-6,rtol=0.),'unbound closed image')
    chart,mark = item['chart'],item['landmark']
    check(chart and chart['observed'] and mark and mark['prefix']==3
          and mark==chart_reader.landmark(chart) and not mark['cross_checked']
          and .70<mark['pitch_mm']<1.10,'second landmark unavailable')
    q = geo.array(row['q'],(6,))
    pose = model.pose(q)
    tip = R@geo.array(chart['tip_m'],(3,))+t
    check(distance(tip,pose[:,3])<=.40,'visual and encoder tips disagree')
    target = R@geo.array(mark['point_m'],(3,))+t
    u,v = (R@geo.array(chart[key],(3,)) for key in ('u','v'))
    geo.orthogonal([u,v,np.cross(u,v)])
    # Reconstruct the current lip from the independently localized forward point.
    front = target-.001*(1.5*mark['pitch_mm']-.10)*v
    check(distance(front,R@geo.array(item['front_m'],(3,))+t)<=.15,'lip disagreement')
    return dict(q=q,tip=tip,front=front,target=target,u=u,v=v,pitch=mark['pitch_mm'],
                digest=item['digest'],encoder_mm=distance(tip,pose[:,3]))


def pair(frames,rows,station,model):
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    check(len(frames)==len(rows)==2 and abs(rows[1]['stamp']-rows[0]['stamp']-.05)<1.e-7
          and rows[0]['shutter']['sensor']==rows[1]['shutter']['sensor']
          and rows[0]['steps']+1==rows[1]['steps']
          and rows[0]['shutter']['serial']+1==rows[1]['shutter']['serial'],'stale pair')
    previous,current = [reading(f,r,R,t,model) for f,r in zip(frames,rows,strict=True)]
    difference = distance(previous['target'],current['target'])
    def centre(item):
        return item['target']+.0001*item['v']
    check(previous['digest']!=current['digest'] and np.array_equal(previous['q'],current['q'])
          and max(direction_error(previous[k],current[k]) for k in ('u','v'))<=2.
          and distance(centre(previous),centre(current))<=.05 and difference<=.05,
          'inconsistent second target')
    return current,difference


def plan(frames,rows,station,model,limits):
    """No commanded opening or forward stroke. End 1 mm before the observed slit lip."""
    current,repeat = pair(frames,rows,station,model)
    front,u,v,q = (current[k] for k in ('front','u','v','q'))
    origin = model.pose(q)
    check(geo.in_limits(q,limits,3.) and .004<(front-current['tip'])@v<.013,
          'not in the parked WORK field')
    end,info = stage.previous.approach(model,limits,q,front,u,v)
    # Check the whole candidate interpolation. Native collision and RCM checks still run live.
    margins = []
    for position in np.linspace(q,end,16):
        check(geo.in_limits(position,limits,3.),'shaft outside travel envelope')
        margins.append(clearance(model,model.pose(position),front,v))
    travel = distance(origin[:,3],model.pose(end)[:,3])
    check(min(margins)>=.40 and 0.<travel<13.,'closed approach would consume clearance')
    return dict(start_q=q.tolist(),goal_q=end.tolist(),target=current['target'].tolist(),
                front=front.tolist(),u=u.tolist(),v=v.tolist(),pitch_mm=current['pitch'],
                repeat_mm=repeat,encoder_mm=current['encoder_mm'],travel_mm=travel,
                min_clearance_mm=min(margins),geometry=info,digests=[r['digest'] for r in rows])


def confirm(proposal,frames,rows,station,model):
    current,repeat = pair(frames,rows,station,model)
    front,u,v,q = (current[k] for k in ('front','u','v','q'))
    check(set(proposal['digests']).isdisjoint(r['digest'] for r in rows)
          and np.allclose(q,proposal['goal_q'],rtol=0.,atol=1.e-6)
          and max(direction_error(current[k],np.asarray(proposal[k])) for k in ('u','v'))<=2.
          and distance(current['target'],proposal['target'])<=.40,'near view contradicts parked view')
    pose = model.pose(q)
    image = pose.copy()
    image[:,3] = current['tip']
    for p in (pose,image):
        check(stage.geometry(model,p,front,u,v)['ok'] and stage.alignment(model,p,front,u,v)['admissible'],
              'second closed clearance not confirmed')
    return dict(repeat_mm=repeat,encoder_mm=current['encoder_mm'],target=current['target'].tolist(),
                displacement_mm=distance(current['target'],proposal['target']),
                digests=[r['digest'] for r in rows])
