"""Localize the exposed outer station using the unmarked front, wall and current metric depth."""
from itertools import combinations

import numpy as np

import phase4_open_witness as eye
import phase4_surface_consensus as surface
from phase4_symmetric_contour import tracking,local,K,project,ray,values,require,compatible
from phase4_surface_transport import ndimage,SEARCH,PAD

RADII = tracking.RADII


def gradients(image,centre,radius):
    """Same oriented stock gradients and metal mask as surface_transport, at each native scale."""
    require(radius in RADII)
    rgb,z = image[:2]
    x,y = np.rint(centre).astype(int)
    r = radius+SEARCH+PAD
    if min(x,y,z.shape[1]-1-x,z.shape[0]-1-y)<r:
        return None
    area = np.s_[y-r:y+r+1,x-r:x+r+1]
    pixels = rgb[area]
    valid = np.isfinite(z[area])&(z[area]>0.)&~local.metal(pixels)
    supported = ~ndimage.maximum_filter(~valid,size=2*PAD+1)
    layers = []
    for mask in (local.face(pixels),local.wall(pixels)):
        smooth = ndimage.gaussian_filter(mask.astype(float),sigma=2.)
        layers.extend(d[PAD:-PAD,PAD:-PAD] for d in np.gradient(smooth)*supported[None])
    return np.array(layers)


def transfer(previous,now,xyz,radius):
    """Estimate both image components. Verify the match in reverse from its destination."""
    if xyz[2]<=0.:
        return None
    p = project(xyz)
    first = local.shift(gradients(previous,p,radius),gradients(now,p,radius))
    if first is None:
        return None
    current = p+first['uv']
    second = local.shift(gradients(now,current,radius),gradients(previous,current,radius))
    if second is None:
        return None
    err = float(np.linalg.norm(np.add(first['uv'],second['uv']))/tracking.SCALE)
    target = p+.5*np.subtract(first['uv'],second['uv'])
    depth = local.lift(now[:2],target,K)
    if err>1. or depth is None:
        return None
    return dict(first=first,second=second,cycle_px=err,xyz=depth.tolist())


def diameter(points):
    return max(float(np.linalg.norm(ray(a)-ray(b))) for a,b in combinations(points,2))


def estimate(now,anchors,direct,paths,rows):
    """Use all four two-dimensional measurements. Direct observations retain half the weight."""
    require(len(anchors)==2 and len(paths)==4 and rows==sorted(set(rows)) and len(rows)>=3
            and set(rows)<=set(range(4,8)))
    current = values(direct)
    candidates = [np.asarray(p['xyz'],float) for p in paths]
    require(all(a.shape==(4,2,3) and np.isfinite(a).all() for a in candidates))
    stations = []
    report = dict(usable=False,reason='incomplete',stations=stations,authority=False)
    for r in rows:
        i = r-4
        incoming = current[i,0]
        visible = bool(incoming[2]>0.)
        tests = [transfer(img,now,values(q)[i,0],rad) for img,q in anchors for rad in RADII]
        group = dict(row=r,direct=visible,tests=tests)
        stations.append(group)
        if not all(tests) or current[i,2,2]<=0. or any(v[i,0,2]<=0. for v in candidates):
            continue
        moved = [np.array(a['xyz']) for a in tests]
        rays = [*moved,*(v[i,0] for v in candidates)]
        if visible:
            rays.append(incoming)
        group['spread_px'] = diameter(rays)
        if group['spread_px']>1.:
            continue
        # First fuse only image locations. Every final depth still comes from this shutter.
        centre = np.mean([project(v) for v in moved],axis=0)
        if visible:
            centre = .5*(centre+project(incoming))
        native = local.lift(now[:2],centre,K)
        if native is not None:
            group['point'] = native.tolist()
    if not all('point' in x for x in stations):
        return report
    return dict(report,usable=True,reason='matched')


def assemble(frame,initial,direct,paths,report):
    """Preserve the separate near-view estimates on missing rows, plus their common image centre."""
    require(report['usable'] and not report['authority'] and len(paths)==4)
    src = [np.array(v['xyz']) for v in paths]
    observed = values(direct)
    rows = [s['row'] for s in report['stations']]
    choices = []
    for j in range(5):
        x = np.zeros_like(observed)
        for station in report['stations']:
            i = station['row']-4
            require(station['direct']==bool(observed[i,0,2]>0.) and station['spread_px']<=1.)
            if station['direct']:
                x[i,0] = station['point']
            else:
                uv = [project(v[i,0]) for v in src]
                point = local.lift(frame[:2],uv[j] if j<4 else np.mean(uv,axis=0),K)
                if point is None:
                    return []
                x[i,0] = point
        item = eye.paired.paired(dict(facts=dict(xyz=x),points=direct['points']),direct)
        item['measurement'] = eye.span(initial,item)
        choices.append(item)
    if not all(surface.agreed(surface.points(t),v,rows) for t in choices for v in src):
        return []
    return choices


def examine(loaded,refs,now,observed,axis,near):
    """No reference ranking. Open approach is a held-out view for the positional cross-check."""
    require(len(refs)==5 and len(near['paths'])==4 and near['usable'] and not near['authority'])
    views = list(refs.values())
    ids = [tracking.fingerprint(a) for a in (loaded[0],*(v[0] for v in views),now)]
    rows = near['rows']
    require(len(set(ids))==7 and ids[:3]+ids[-1:]==near['images'] and
            all(compatible(q['measurement'],rows) for _,q in views))
    result = estimate(now,views[2:4],observed,near['paths'],rows)
    choices = assemble(now,loaded[1],observed,near['paths'],result) if result['usable'] else []
    output = dict(images=ids,estimate=result,observations=choices,registration=[],authority=False,usable=False)
    if not choices or not all(compatible(x['measurement'],rows) and
            eye.source.sensor.visibility.inspect(x)['good'] for x in choices):
        return output
    for item in choices:
        reg = eye.contour.compare(loaded,refs,(now,item),axis)
        output['registration'].append(reg)
    output['usable'] = all(v['checks']['registered'] for v in output['registration'])
    return output
