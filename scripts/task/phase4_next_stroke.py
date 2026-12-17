"""Closed approach and 2 mm stroke geometry from a visible slit, independent of task step number.

Only the measured prefix selects the chart station. A paired REVIEW and the
live motion interlocks are separate requirements. Nothing here sends commands.
"""
import numpy as np

from phase4_functional_path import common_start,geo,check,stage,clearance,distance,direction_error
from phase4_second_approach import chart_reader,digest
from phase4_second_adjustment import orientation


def observe(frame,row,station,model,state):
    result = frame['result']
    chart,mark = result['chart'],result['landmark']
    check(result['bound'] is True and result['jaw']=='closed' and digest(row['digest'])
          and result['digest']==row['digest'] and row['consumed'] is True
          and row['stamp']==row['shutter']['stamp'] and np.allclose(geo.array(row['jaws'],(2,)),0.,
          atol=1.e-6,rtol=0.),'unbound closed exposure')
    check(chart and chart['observed'] and mark and state in ('remote','near') and chart['state']==state
          and chart_reader.coordinates(chart)[0]==state
          and mark==chart_reader.landmark(chart) and not mark['cross_checked']
          and type(mark['prefix']) is int and mark['prefix'] in (3,5,7)
          and .70<mark['pitch_mm']<1.10,'no interior slit landmark')
    R,t = geo.orthogonal(station['cam_R']),geo.array(station['cam_t'],(3,))
    q = geo.array(row['q'],(6,))
    tip = R@geo.array(chart['tip_m'],(3,))+t
    check(distance(tip,model.pose(q)[:,3])<=.40,'tip and encoders disagree')
    u,v = (R@geo.array(chart[k],(3,)) for k in ('u','v'))
    geo.orthogonal([u,v,np.cross(u,v)])
    target = R@geo.array(mark['point_m'],(3,))+t
    front = target-.001*(1.5*mark['pitch_mm']-.10)*v
    check(distance(front,R@geo.array(result['front_m'],(3,))+t)<=.15,'inconsistent slit')
    return dict(q=q,u=u,v=v,tip=tip,target=target,front=front,prefix=mark['prefix'],
                pitch=mark['pitch_mm'],digest=row['digest'])


def pair(frames,rows,station,model,state):
    check(len(frames)==len(rows)==2 and rows[0]['digest']!=rows[1]['digest']
          and np.array_equal(rows[0]['q'],rows[1]['q']) and rows[1]['steps']==rows[0]['steps']+1
          and abs(rows[1]['stamp']-rows[0]['stamp']-.05)<1.e-7
          and rows[0]['shutter']['sensor']==rows[1]['shutter']['sensor']
          and rows[0]['shutter']['serial']+1==rows[1]['shutter']['serial'],'stale or changed pair')
    a,b = [observe(f,r,station,model,state) for f,r in zip(frames,rows,strict=True)]
    check(a['prefix']==b['prefix'] and max(direction_error(a[k],b[k]) for k in ('u','v'))<=2.,
          'slit or axis changed')
    return a,b


def approach(frames,rows,station,model,limits):
    views = pair(frames,rows,station,model,'remote')
    current = views[-1]
    check(all(.004<(o['front']-o['tip'])@o['v']<.013 for o in views),'not parked')
    goal,_ = stage.previous.approach(model,limits,current['q'],current['front'],current['u'],current['v'])
    margin = common_start(views,model,limits,goal,13.)
    check(0.<margin['travel_mm']<13.,'invalid closed travel')
    return dict(margin,prefix=current['prefix'],goal_q=goal.tolist(),start_q=current['q'].tolist(),
                sensor=rows[-1]['shutter']['sensor'],stamp=rows[-1]['stamp'],
                serial=rows[-1]['shutter']['serial'],steps=rows[-1]['steps'],
                repeat_mm=distance(views[0]['target'],views[1]['target']),
                digests=[o['digest'] for o in views],
                views=[{k:o[k].tolist() for k in ('target','u','v')} for o in views])


def projection(o,model,limits,protocol,settings):
    p,u,v,q = (o[k] for k in ('prefix','u','v','q'))
    check(p in (3,5,7) and protocol['max_advance_mm']==[3,2,2,2]
          and protocol['aim_before_diagonal_mm']==.10 and settings[str(p)]==[4.75,.30 if p==5 else .25],
          'unexpected progression or stroke settings')
    tip = model.pose(q)[:,3]
    front = tip+(o['front']-o['tip'])
    aim = tip+(o['target']-o['tip'])
    angle,fraction = settings[str(p)]
    c,s = np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    x,z = -c*u-s*v,c*v-s*u
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(.009<line@v and (aim-tip)@v>.0002,'backward stroke')
    # Keep the terminal lever arm and full-span centring of the optical transfer study.
    arm = .001*fraction*(p+2) if p==7 else .0005*((p+1.5)*o['pitch']-.10)
    shift = arm*float(line@u)/float(line@v)
    start,end,loss = stage.segment(front,v,aim+shift*u,.002)
    check(loss==0.,'shortened stroke')
    a = stage.kinematics.solve(model,limits,q,start,x,z)
    b = stage.kinematics.solve(model,limits,a,end,x,z)
    first,last = model.pose(a),model.pose(b)
    travel = distance(first[:,3],last[:,3])
    arc = np.linspace(q,a,16)
    gap = min(clearance(model,model.pose(j),front,v) for j in arc)
    closed = distance(first[:,3],tip)
    check(closed<=.40 and gap>=.40 and .20<=travel<=2. and (last[:,3]-first[:,3])@v>0.
          and all(geo.in_limits(j,limits,3.) for j in (*arc,*np.linspace(a,b,16)))
          and orientation(dict(axes=[u,v]),front,model,first,last)['ok'],'invalid planned motion')
    return dict(start_q=a.tolist(),hypothetical_q=b.tolist(),travel_mm=travel,closed_mm=closed,
                clearance_mm=gap,target_m=(aim+shift*u).tolist(),loss_mm=loss,
                shift_mm=1000.*shift,digest=o['digest'])


def near(approach_record,frames,rows,station,model,limits,protocol,settings,reference):
    views = pair(frames,rows,station,model,'near')
    plan = approach_record
    check(plan['prefix']==views[-1]['prefix'] and len(plan['views'])==len(plan['digests'])==2
          and len(set(plan['digests']+[o['digest'] for o in views]+[reference['digest']]))==5
          and reference['sensor']==plan['sensor']==rows[0]['shutter']['sensor']
          and reference['stamp']<plan['stamp'] and rows[0]['steps']==plan['steps']+15
          and rows[0]['shutter']['serial']==plan['serial']+1 and abs(rows[0]['stamp']-plan['stamp']-.75)<1.e-7
          and np.allclose(views[-1]['q'],plan['goal_q'],rtol=0.,atol=1.e-6),'changed approach')
    for o in views:
        check(max(direction_error(o[k],a) for k,a in zip(('u','v'),reference['axes'][:2],strict=True))<=2.
              and all(distance(o['target'],np.asarray(r['target']))<=.40
                      and max(direction_error(o[k],np.asarray(r[k])) for k in ('u','v'))<=2.
                      for r in plan['views']),'changed target or direction')
        pose = model.pose(o['q'])
        seen = pose.copy()
        seen[:,3] = o['tip']
        check(all(stage.geometry(model,p,o['front'],o['u'],o['v'])['ok'] and
              stage.alignment(model,p,o['front'],o['u'],o['v'])['admissible'] for p in (pose,seen)),
              'unconfirmed closed position')
    candidates = [projection(o,model,limits,protocol,settings) for o in views]
    start,end = [np.asarray(candidates[-1][k]) for k in ('start_q','hypothetical_q')]
    margins = common_start(views,model,limits,start,.40)
    for o in views:
        for ref in (reference,dict(axes=[o['u'],o['v']])):
            check(orientation(ref,o['front'],model,model.pose(start),model.pose(end))['ok'],
                  'no common blade direction')
    return dict(margins,prefix=plan['prefix'],goal_q=start.tolist(),candidates=candidates,
                digests=[o['digest'] for o in views])
