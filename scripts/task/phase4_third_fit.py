"""Fit the third closed placement to the intact transverse axis and current slit.
Pure planning from optical measurements and encoder kinematics. Does not issue actions.
"""
import numpy as np

from phase4_chain_direction import path,adjustment,check,geo,distance,clearance

MODES = ('datum','direction','split','joint')


def rotate(u,v,alpha):
    c,s = np.cos(alpha),np.sin(alpha)
    return -c*u-s*v,c*v-s*u


def direction(model,ref,views):
    """Minimize the transverse slope of the blade inside all observed angular cones."""
    u,v = geo.orthogonal(ref['axes'])[:2]
    # Centre the out-of-plane slope between the extreme measured longitudinal axes.
    w = np.cross(u,v)
    pitch = [0.]+[np.arctan2(o['v']@w,o['v']@v) for o in views]
    middle = .5*(min(pitch)+max(pitch))
    along = np.cos(middle)*v+np.sin(middle)*w
    pivot = model.blade_local()[0][0]
    half = .5*np.arctan2(pivot[0],-pivot[2])
    # Leave the solver an angular allowance. Every solved pose is checked again.
    cap = np.deg2rad(5.)-2.*geo.ANGLE_RAD
    check(0.<half<cap,'unexpected tool')
    axes = [(u,v)]+[(o['u'],o['v']) for o in views]
    for theta in np.linspace(cap,half,17):
        x,z = rotate(u,along,theta)
        line = -np.column_stack((x,np.cross(z,x),z))@pivot
        good = min(min(-x@a,z@b,line@b/np.linalg.norm(line)) for a,b in axes)
        if good>=np.cos(cap):
            return x,z
    raise ValueError('no common angle with solver allowance')


def distribute(ideal,goal,share):
    """Closest pair to the two measured stations under the original travel limit."""
    ray = goal-ideal
    length = float(np.linalg.norm(ray))
    check(np.isfinite(length) and length>.0002 and share in (0.,.5),'unknown segment')
    excess = max(0.,length-(.002-2.*geo.POSITION_M))
    trim = min(.00015,share*excess)
    check(excess-trim<=.00035,'unreachable segment')
    return ideal+(excess-trim)*ray/length,goal-trim*ray/length,1000.*trim


def margins(obs,ref,model,limits,a,b):
    start,end = model.pose(a),model.pose(b)
    common = path.common_start(obs,model,limits,a,.40)
    travel = distance(start[:,3],end[:,3])
    check(.20<=travel<=2. and all(geo.in_limits(j,limits,3.) for j in np.linspace(a,b,16)),
          'invalid stroke')
    orientation = []
    for o in obs:
        check((end[:,3]-start[:,3])@o['v']>0. and distance(end[:,3],o['target'])<=.40,
              'unconfirmed endpoint')
        for basis in (ref['axes'],*([z['u'],z['v']] for z in obs)):
            test = adjustment.orientation(dict(axes=basis),o['front'],model,start,end)
            check(test['ok'],'unconfirmed alignment')
            orientation.append(test)
    return dict(travel_mm=travel,closed_mm=common['travel_mm'],clearance_mm=common['min_clearance_mm'],
                worst_start_mm=max(t['start']['error_mm'] for t in orientation),
                worst_end_mm=max(distance(end[:,3],o['target']) for o in obs),
                maximum_hinge_deg=max(e['hinge_deg'] for t in orientation for e in t['angles']))


def fit(candidate,obs,ref,model,limits,settings,mode):
    check(mode in MODES and len(obs)==2 and all(o['prefix']==5 for o in obs)
          and settings['5']==[4.75,.30] and candidate['sources']==[ref['digest'],*[o['digest'] for o in obs]]
          and len(set(candidate['sources']))==3,'invalid optical pair')
    u,v = geo.orthogonal(ref['axes'])[:2]
    q = obs[-1]['q']
    origin = model.pose(q)[:,3]
    base = model.pose(np.asarray(candidate['hypothetical_q']))
    if mode in ('datum','split'):
        x,z = base[:,0],base[:,2]
    else:
        x,z = direction(model,ref,obs)
    line = -np.column_stack((x,np.cross(z,x),z))@model.blade_local()[0][0]
    check(line@v>.009 and 0.<line@u<.001,'tool axis reversed')
    # The original 0.30 x 7 mm lever is now applied to the solved direction before
    # moving. The intact line and the current optical pair have equal total weight.
    observed = np.mean([o['target'] for o in obs],axis=0)
    width = float((observed-ref['centre'])@u)
    check(abs(width)<=.0004 and .002<(observed-ref['centre'])@v<.005,'inconsistent optical datum')
    centre = observed-.5*width*u
    lever = .001*settings['5'][1]*7.*float((line@u)/(line@v))
    aim = base[:,3]+u*(lever-(base[:,3]-centre)@u)
    check(0.<lever<.0003 and distance(aim,base[:,3])<=.30,'excessive centring')
    # Plan the closest closed approach with the measured, tip-relative original front.
    front = origin+np.mean([o['front']-o['tip'] for o in obs],axis=0)
    ideal = front-.001*v
    check((aim-ideal)@v>.0002,'reversed stroke')
    start,end,loss = distribute(ideal,aim,.5 if mode in ('split','joint') else 0.)
    a = path.stage.kinematics.solve(model,limits,q,start,x,z)
    b = path.stage.kinematics.solve(model,limits,a,end,x,z)
    first,last = model.pose(a),model.pose(b)
    check(distance(start,first[:,3])<.01 and distance(end,last[:,3])<.01
          and distance(base[:,3],last[:,3])<=.30 and (last[:,3]-base[:,3])@v<=2.e-6
          and min(clearance(model,model.pose(j),front,v) for j in np.linspace(q,a,16))>=.40,
          'unverified solved pose')
    limits_used = margins(obs,ref,model,limits,a,b)
    return dict(candidate,**limits_used,start_q=a.tolist(),hypothetical_q=b.tolist(),loss_mm=loss,
                target_m=end.tolist(),shift_mm=1000.*lever,fitted=mode,
                width_mm=1000.*width,blade_slope=float((line@u)/(line@v)))
