"""Bounded inner contour fallback for a missing parked support measurement only."""
from contextlib import contextmanager
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import phase4_inner_channel as optical
import phase4_transverse_recovery as original
from phase4_transverse_recovery import check,live,read_hd

prior = original.select
reader = optical.reader


def validate(receipt):
    t = receipt['inner']
    snapshot = receipt['result']
    check(len(t['landmarks'])==len(t['xyz'])==2 and all(len(pts)==4 for pts in t['landmarks']),
          'wrong contour pair')
    frames = []
    for name,xyz,points in zip(('reference','current'),t['xyz'],t['landmarks'],strict=True):
        frame = np.array(snapshot[name],float)
        x = np.asarray(xyz,float)
        check(x.shape==(4,3) and np.isfinite(x).all() and (x[:,2]>=0.).all()
              and frame.shape==(4,4,3),'invalid optical stations')
        for q,p in zip(x,points,strict=True):
            if q[2]==0.:
                check(not q.any(),'unmeasured depth')
                continue
            check(p is not None and np.shape(p)==(2,) and
                  np.allclose(reader.local.rays(q[None],optical.HD)[0],p,rtol=0.,atol=1.e-6),
                  'reading not on contour ray')
        frame[:,2] = x
        frames.append(frame)
    obs = t['test']
    m,n = (reader.span(*frames,receipt[key]) for key in ('u','chord'))
    jaw,corner = snapshot['jaw_mm'],snapshot['corner_mm']
    valid = bool(snapshot['jaw'] and snapshot['jaw']['valid'] and jaw is not None and corner is not None)
    def accepts(a,b):
        return bool(valid and reader.agrees(m,n,a,b) and m['action']=='would_pull')
    swaps = [accepts(-jaw,corner),accepts(jaw,-corner),accepts(-jaw,-corner)] if valid else []
    check(obs==dict(width=m,chord=n,counts=[int((f[:,2,2]>0.).sum()) for f in frames],
                    pull=accepts(jaw,corner),conflicts=swaps),'unreproducible inner measurement')
    return frames[1]


def select(source,receipt):
    baseline = prior(source,receipt)
    fresh = receipt['inner']
    current = validate(receipt)
    obs = receipt['result']
    test = fresh['test']
    if (source['measurement']['action']!='missing' or baseline['mode']!='baseline'
            or any(obs[k]['action']!='missing' for k in ('corner','chord','guarded'))
            or not test['pull']):
        return baseline
    m = test['width']
    check(source['points']==fresh['landmarks'][1] and not source['measurement']['usable']
          and not source['measurement']['rows'] and len(m['rows'])>=3 and m['pair']==[1,14]
          and test['conflicts']==[False,False,False] and m['action']=='would_pull'
          and all(reader.span(obs['reference'],obs['current'],receipt[axis])==obs[key]
                  for axis,key in (('u','corner'),('chord','chord'))),'non-missing original evidence')
    original_inner = np.asarray(obs['current'])[:,2]
    check(np.array_equal(original_inner,np.asarray(source['facts']['xyz'])[:,2]),
          'different original correspondences')
    if not any(original_inner[i-4,2]==0. for i in m['rows']):
        return baseline
    return dict(baseline=source,transverse=receipt,mode='native_inner',measurement=m,
                facts=dict(xyz=current.tolist(),pairs={'1-14':len(m['rows'])},source='native_inner'))


def combined(read,arrival,axes):
    check(axes['digest']==optical.bridge.optics.fingerprint(arrival)
          and axes['bound'] and axes['observed'],'unbound loaded axes')
    u,chord = axes['u'],axes['chord'][0]

    def measure(ask,reference,arrays):
        start = perf_counter_ns()
        check(reference is not None,'missing loaded reference')
        initial,event = read_hd(ask,reference,arrays)
        reply = event['reply']
        current = reply['current']
        inner = np.asarray(current['facts']['xyz'])[:,2].tolist()
        points = [reply['points'],current['points']]
        receipt = read(arrival,arrays,reply['facts']['xyz'],inner,u,chord,points)
        check(receipt['inner']['landmarks']==points and receipt['ids'][0]==axes['digest'] and receipt['ids'][1]==optical.bridge.optics.fingerprint(arrays)
              and event['ids'][0]==live.source.sensor.optics.fingerprint(
                  live.source.select(arrival[:2],live.source.axes(live.CHOICE))),'wrong exposure pair')
        selected = select(current,dict(receipt,u=u,chord=chord))
        timing = live.clock.assess(selected['measurement']['usable'],(perf_counter_ns()-start)*1.e-6)
        return initial,dict(event,reply=dict(reply,current=selected),timing=timing,hd_clock=event['timing'])
    return measure


@contextmanager
def development():
    with patch.multiple(original,optical=optical,combined=combined,select=select):
        yield
