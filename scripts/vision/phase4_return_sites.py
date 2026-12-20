"""Independent depth fits at both ends of each visible chord. Optical packets only."""
import numpy as np

import phase4_stationary_rays as rays
import phase4_chord_contrast as guard
import phase4_site_change as site
from phase4_stationary_rays import optics,tracking,require,points

LOADED,END,POST,PARK,NEAR,CONFIRM = guard.BASES
RETURNS = (POST,PARK)


def measure(old,now,ref,refs):
    """Keep every row. Test each end in both measured depth maps, never copy its range."""
    for f in (old,now):
        tracking.validate(f)
    images = [tracking.fingerprint(f) for f in (old,now)]
    m = ref['measurement']
    rows = m['rows']
    require(images[0]!=images[1] and list(refs)[0]==LOADED and len(refs)>=2 and
            m['pair']==[1,14] and m['action']=='in_band' and len(rows)>=3 and
            sorted(set(rows))==rows and set(rows)<=set(range(4,8)))
    before = points(ref)
    xyz = np.zeros((4,4,3))
    stations = []
    for r in rows:
        hits = [rays.hit(old,now,p) for p in before[r-4]]
        stations.append(dict(row=r,ends=hits))
        for j,h in zip((0,2),hits,strict=True):
            if h and h['accepted']:
                xyz[r-4,j] = h['current']
    out = dict(images=images,stations=stations,rows=rows,available=False,accepted=False,authority=False)
    if not all(h and h['accepted'] for s in stations for h in s['ends']):
        return out
    native = [tuple(np.rint(h['pixel'])) for s in stations for h in s['ends']]
    item = dict(facts=dict(xyz=xyz.tolist()))
    widths = {k:optics.support.primary.span(v,item) for k,v in refs.items()}
    same = {k:optics.agreement.agreed(points(v),xyz[:,[0,2]],rows)
            for k,v in refs.items() if k not in (LOADED,END)}
    separate = len(set(native))==2*len(rows)
    aligned = all(v['action']=='in_band' and v['rows']==rows for v in widths.values())
    assessment = None
    if aligned:
        series = guard.history.history(widths,rows)
        assessment = guard.evaluate(series) if tuple(refs)==guard.BASES else guard.history.screen(series)
    ok = bool(separate and all(same.values()) and assessment and assessment['accepted'])
    return dict(out,available=True,xyz=xyz.tolist(),widths=widths,same=same,separate=separate,
                assessment=assessment,accepted=ok)


def observed_pair(old,now,refs):
    """No choice by score. Always use both retained returns, including independent inner fits."""
    require(list(old)==list(RETURNS) and tuple(refs)==guard.BASES)
    pair = {k:measure(old[k],now,refs[k],refs) for k in RETURNS}
    a,b = pair.values()
    require(a['images'][1]==b['images'][1] and a['images'][0]!=b['images'][0])
    stable = agreement = None
    if a['available'] and b['available'] and a['rows']==b['rows']:
        x,y = [np.array(t['xyz'])[:,[0,2]] for t in (a,b)]
        ids = np.asarray(a['rows'])-4
        stable = site.motion(x[ids],y[ids])
        agreement = optics.agreement.agreed(x,y,a['rows'])
    ok = bool(a['accepted'] and b['accepted'] and stable and stable['every'] and agreement)
    return dict(pair=pair,stable=stable,agreement=agreement,accepted=ok,authority=False)


def current(pair,direct,refs):
    """Use the second of two mandatory reads, keeping the current feature locations as a check."""
    if not pair['accepted']:
        return None
    item = pair['pair'][PARK]
    rows = item['rows']
    x = np.asarray(item['xyz'])
    inner = points(direct)
    if not all(inner[r-4,1,2]>0. for r in rows):
        return None
    identity = x[:,[0,2]].copy()
    identity[:,1] = inner[:,1]
    if not optics.agreement.agreed(x[:,[0,2]],identity,rows):
        return None
    if not all(a is not None and b is not None and np.linalg.norm(np.array(a)-b)<=1.
               for v in refs.values() for r in rows for a,b in [(v['points'][r-4],direct['points'][r-4])]):
        return None
    source = dict(direct,facts=dict(direct['facts'],xyz=item['xyz']))
    value = optics.support.paired(source,source)
    value['measurement'] = item['widths'][LOADED]
    require(all(optics.support.primary.span(v,value)==item['widths'][k] for k,v in refs.items()))
    return value if optics.support.source.sensor.visibility.inspect(value)['good'] else None
