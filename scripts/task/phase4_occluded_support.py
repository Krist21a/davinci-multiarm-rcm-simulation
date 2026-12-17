"""A fresh surface and depth measurement when motion tracking loses the inner column."""
from time import perf_counter_ns

import numpy as np

import phase4_hold_adjacent as primary
from phase4_hold_adjacent import check,clock,source,CHOICE

ORIGINAL = primary.read


def missing(event):
    """Never overrule evidence of movement, stretch, excessive dispersion or an existing decision."""
    if event['timing']['functional'] or 'adjacent' not in event:
        return False
    adjacent = event['adjacent']
    return all(r['measurement']['action']=='missing' for r in (
        event['initial_reply']['current'],adjacent['reply']['current'],adjacent['anchored']))


def paired(left,direct):
    """The outer station has passed both motion tests. Use measured current depth on the inner face."""
    first,second = left['facts'],direct['facts']
    a,b = (np.asarray(t['xyz'],float) for t in (first,second))
    check(a.shape==b.shape==(4,4,3) and np.isfinite([a,b]).all() and left['points']==direct['points'],
          'changed optical surface')
    xyz = np.zeros_like(a)
    xyz[:,0],xyz[:,2] = a[:,0],b[:,2]
    visible = xyz[:,:,2]>0.
    lengths = 1000.*np.linalg.norm(xyz[:,0]-xyz[:,2],axis=1)
    pairs = visible[:,0]&visible[:,2]&(lengths>=8.)&(lengths<=18.)
    count = int(visible.sum())
    return dict(points=direct['points'],facts=dict(visible=count,lifted=count,on_sheet=count,
        sheet_pixels=second['sheet_pixels'],surface_pixels=second['surface_pixels'],xyz=xyz.tolist(),
        by_column=visible.sum(0).tolist(),pairs={'1-22':0,'1-14':int(pairs.sum()),'9-22':0}))


def verify(event,direct):
    check(missing(event) and direct['current'] is None and direct['alignment']==CHOICE,
          'unscheduled contour measurement')
    anchor = event['initial_reply']
    previous = event['adjacent']['reply']
    check(anchor['current']['points']==previous['current']['points']==direct['points'],
          'different image coordinates')
    spans = {}
    consistent = True
    for name,ref in (('initial',anchor),('previous',previous)):
        now = paired(ref['current'],direct)
        width = primary.span(ref,now)
        now.update(measurement=width)
        spans[name] = now
        accepted = source.sensor.visibility.inspect(now)['good']
        # The same detector localizes the four row centres independently on every frame.
        # Reject a missing, shifted or non-finite contour on any contributing row.
        for row in width['rows']:
            a,b = [view['points'][row-4] for view in (ref,direct)]
            if a is None or b is None or not np.linalg.norm(np.asarray(a)-b)<=1.:
                consistent = False
        consistent = bool(consistent and accepted)
    cross = primary.span(anchor,spans['previous'])
    independent = primary.span(anchor,direct)
    ok = bool(consistent and cross['action']==independent['action']=='in_band')
    return dict(direct=direct,spans=spans,cross=cross,independent=independent,accepted=ok)


def read(ask,reference,previous,arrays,eligible):
    start = perf_counter_ns()
    anchor,current,event = ORIGINAL(ask,reference,previous,arrays,eligible)
    if not missing(event):
        return anchor,current,event
    shot = ask(CHOICE,(current,current))
    result = verify(event,shot)
    timing = clock.assess(result['accepted'],(perf_counter_ns()-start)*1.e-6)
    item = dict(event,supplement=result,prior_timing=event['timing'],timing=timing)
    if result['accepted']:
        item['reply'] = dict(event['reply'],current=result['spans']['initial'])
    return anchor,current,item
