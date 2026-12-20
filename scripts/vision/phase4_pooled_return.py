"""Only optical witnesses of the closed return. Never interpolate a missing depth or skip a row."""
import numpy as np

import phase4_bank_extension as bank
import phase4_surface_consensus as agreement
import phase4_stationary_peaks as peak
import phase4_post_normal_rays as eye
import phase4_occluded_support as support
from phase4_post_normal_rays import require,points,ray,length


def channels(result,stationary):
    """Bound both local spans. Calibrated arm displacement cannot measure the full tissue width."""
    if not result['available'] or not result['supported'] or not stationary:
        return False
    for scale in bank.SCALES:
        view = result['fits'][scale]['extended']
        require(list(view)==list(bank.CHANNELS))
        for records in view.values():
            require(list(records)==list(bank.NAMES))
            names = bank.NAMES if scale=='raw' else bank.NAMES[:2]
            if any(records[name]['action']!='in_band' for name in names):
                return False
    return True


def combine(anchors,direct,stations):
    """Recreate the unmodified reader's facts using native hits on the outer side only."""
    values = np.zeros((4,4,3))
    for s in stations:
        require(s['match']['accepted'])
        values[s['row']-4,0] = s['match']['forward']['xyz']
    output = support.paired(dict(points=direct['points'],facts=dict(xyz=values)),direct)
    measures = [support.primary.span(ref,output) for _,ref in anchors]
    output.update(measurement=measures[0])
    return output,measures


def observe(anchors,now,direct,u,v):
    baseline = eye.estimate(anchors,now,direct,u,v)
    rows = baseline['rows']
    loaded = baseline['references']['loaded']
    result = dict(images=baseline['images'],rows=rows,stations=[],summary=None,accepted=False,
                  direct=None,current=None,authority=False)
    if not loaded['motion']:
        return result
    old,ref = anchors[0]
    start = [points(a) for _,a in anchors]
    curr = points(direct)
    by_row = loaded['tests']['inner']
    result['direct'] = by_row['summary']
    stations = by_row['stations']
    if any('along_mm' not in s for s in stations):
        return result
    values = np.array([s['along_mm'] for s in stations])
    shift = float(np.median(values))
    mad = float(np.median(abs(values-shift)))
    result.update(shift=shift,mad=mad)
    if mad>.15:
        return result
    n = np.cross(u,v)
    delta = .001*(loaded['motion']['mm']*u+shift*v)
    for s in stations:
        r = s['row']
        i = r-4
        match = eye.align(old,now,start[0][i,0],delta,n)
        item = dict(row=r,match=match,mm=None,agreement_px=None)
        if match['accepted']:
            value = np.asarray(match['forward']['xyz'])
            size = length(value,curr[i,1])
            bases = [length(*a[i]) for a in start]
            if None not in (size,*bases):
                item['mm'] = [w-size for w in bases]
            if s['match']['accepted']:
                expected = np.array(s['match']['forward']['xyz'])
                item['agreement_px'] = float(np.linalg.norm(ray(value)-ray(expected)))
        result['stations'].append(item)
    summary = result['summary'] = eye.reduce_rows(result['stations'])
    if not summary['distinct']:
        return result
    current,widths = combine(anchors,direct,result['stations'])
    observed = points(current)
    identity = agreement.agreed(observed,observed,rows)
    visible = support.source.sensor.visibility.inspect(current)['good']
    # The original detector must still see the same inner row centres on the three exposures.
    contours = all(a is not None and b is not None and np.linalg.norm(np.array(a)-b)<=1.
                   for _,anchor in anchors for r in rows
                   for a,b in [(anchor['points'][r-4],direct['points'][r-4])])
    checked = [s['agreement_px'] for s in result['stations'] if s['agreement_px'] is not None]
    agree = len(checked)>=len(rows)-1 and max(checked)<=1.
    original = result['direct']
    valid = all(w['action']=='in_band' and w['rows']==rows for w in widths)
    ok = bool(visible and contours and identity and agree and summary['normal'] and valid and
              (not original['distinct'] or original['normal']))
    return dict(result,identity=identity,visible=visible,contours=contours,agree=agree,
                current=current,widths=widths,accepted=ok)
