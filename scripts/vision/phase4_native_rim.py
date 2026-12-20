"""Cross-check both sides of each held-out interface on the native label grid."""
import numpy as np

import phase4_rigid_rim as model
from phase4_rigid_rim import (surface,local,rim,wall,face,require,validate,fingerprint,binary_dilation,
                             SIDES,LEVELS,BINS,grid,Curve,segments,estimate,score,transform)

MODES = ('continuous','native')
NEIGHBORS = np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]])


def occupancy(edge,source,target,clear,zone,centre,pose,reverse):
    """Visit every measured transition, including those outside the fitted contour segments."""
    active = edge[zone[tuple(np.floor(edge).astype(int).T)]]
    pixels = np.unique(np.concatenate((np.floor(active),np.ceil(active))).astype(int),axis=0)
    projected = transform(pixels,centre,pose,reverse)
    require(np.isfinite(projected).all())
    y,x = np.moveaxis(np.rint(projected).astype(int)[:,None,:]+NEIGHBORS,-1,0)
    inside = (y>=0)&(x>=0)&(y<target.shape[0])&(x<target.shape[1])
    y,x = np.clip(y,0,target.shape[0]-1),np.clip(x,0,target.shape[1]-1)
    matches = inside&clear[y,x]&(target[y,x]==source[tuple(pixels.T)][:,None])
    return dict(samples=len(pixels),changed=int((~matches[:,0]).sum()),unmatched=int((~matches.any(axis=1)).sum()))


def evaluate(method,scale,pitch):
    native = 'pixels' in method[LEVELS[0]][0]['checks'][SIDES[0]]
    if not native:
        return model.evaluate(method,scale,pitch)
    common = {name:set(BINS) for name in SIDES}
    tests = []
    require(list(method)==list(LEVELS) and scale>10. and .70<pitch<1.10)
    for values in method.values():
        require(len(values)==2)
        for item in values:
            fit = item['registration']
            require(list(item['checks'])==list(SIDES))
            if fit is None:
                tests.append(False)
            else:
                pose = fit['pose']
                require(len(pose)==3 and np.isfinite(pose).all() and np.isfinite(fit['condition']))
                travel = np.linalg.norm(pose[:2])+8.*scale*abs(pose[2])
                tests.append(bool(fit['condition']<=100. and travel*pitch/scale<=.12))
            for name,report in item['checks'].items():
                sizes = report['counts']
                require(np.shape(sizes)==(2,len(BINS)) and min(map(min,sizes))>=0)
                ids = [k for j,k in enumerate(BINS) if min(v[j] for v in sizes)>=.5*scale]
                require(ids==report['shared'])
                common[name].intersection_update(ids)
                d,pixels = report['distances'],report['pixels']
                require((d is not None)==(fit is not None and len(ids)>=3)==(pixels is not None))
                if d:
                    require(0.<=d['mean']<=d['peak'] and len(pixels)==2)
                    for stats in pixels:
                        require(0<=stats['unmatched']<=stats['changed']<=stats['samples'])
                        tests.append(stats['samples']>=12 and stats['unmatched']==0
                                     and 2*stats['changed']<=stats['samples'])
                tests.append(bool(d and d['mean']<=.5))
    for a,b in zip(*method.values(),strict=True):
        if a['registration'] and b['registration']:
            x,y = [np.asarray(t['registration']['pose']) for t in (a,b)]
            tests.append(bool(np.linalg.norm((x-y)[:2])+8.*scale*abs(x[2]-y[2])<=1.))
    return dict(stable=all(tests) and all(len(s)>=3 for s in common.values()),
                shared={k:sorted(s) for k,s in common.items()})


def observe(references,now,axes):
    require(len(references)==2)
    images = [*references,now]
    for f in images:
        validate(f)
    ids = [fingerprint(f) for f in images]
    require(len(set(ids))==3)
    box,along,cross,scale = grid(axes,now[1].shape)
    rgb = [f[0][box] for f in images]
    unmasked = ~binary_dilation(np.logical_or.reduce([local.metal(x) for x in rgb]),np.ones((7,7),bool))
    labels = [face(x).astype(int)+2*wall(x) for x in rgb]
    pitch = surface.basis(axes)[2]
    centre = np.array(unmasked.shape,dtype=float)//2
    parts = {name:[(abs(sign*along-i)<.5)&(abs(cross)<2.5) for i in BINS]
             for name,sign in zip(SIDES,(-1.,1.),strict=True)}
    zone = np.logical_or.reduce([x for group in parts.values() for x in group])
    curves = {key:[Curve(segments(x,unmasked,pair)) for x in labels]
              for key,pair in zip(LEVELS,((0,2),(1,2)),strict=True)}
    edges = {key:[rim.transitions(x,unmasked,pair) for x in labels]
             for key,pair in zip(LEVELS,((0,2),(1,2)),strict=True)}
    data = {mode:{k:[] for k in LEVELS} for mode in MODES}
    for key,other in zip(LEVELS,LEVELS[::-1],strict=True):
        a,b = curves[key],curves[other]
        for i in range(2):
            fit = estimate(a[i],a[2],zone,centre,8.*scale,'rigid')
            checks = {name:score(b[i],b[2],tiles,scale,centre,fit) for name,tiles in parts.items()}
            data['continuous'][key].append(dict(registration=fit,checks=checks))
            native = {}
            for name,report in checks.items():
                pixels = None
                if report['distances']:
                    area = np.logical_or.reduce(parts[name])
                    pixels = [occupancy(edges[other][j],labels[j],labels[k],unmasked,area,centre,
                                        fit['pose'],j==2) for j,k in ((i,2),(2,i))]
                native[name] = dict(report,pixels=pixels)
            data['native'][key].append(dict(registration=fit,checks=native))
    out = {mode:dict(levels=d,votes=evaluate(d,scale,pitch)) for mode,d in data.items()}
    return dict(images=ids,scale=scale,pitch=pitch,methods=out,authority=False)
