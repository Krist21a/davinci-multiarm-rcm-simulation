"""Describe the failed row chord and test for measured same-row surface connectivity."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from replay_cell_v2 import ROOT, digest, load, write
import m5_guided_bank_corridor_v3 as native

ID = 'm5_guided_slip_row9_geometry_v1'
SPEC = ROOT/f'config/task/{ID}.json'
TOL = .001


def patches(mask):
    return mask[:-1,:-1]&mask[1:,:-1]&mask[:-1,1:]&mask[1:,1:]


def patch_graph(face,z,measured,codes):
    """Connect measured face pixels only, with native depth tolerance per edge."""
    masks = [measured&(face==c) for c in codes]
    blocks = [patches(m) for m in masks]
    union = masks[0]|masks[1]
    idx = np.full(z.shape,-1,dtype=int)
    idx[union] = np.arange(union.sum())
    a,b = [],[]
    for l,r in ((np.s_[:,:-1],np.s_[:,1:]),(np.s_[:-1,:],np.s_[1:,:])):
        edge = union[l]&union[r]&(np.abs(z[l]-z[r])<=TOL)
        a.extend(idx[l][edge].tolist())
        b.extend(idx[r][edge].tolist())
    graph = coo_matrix((np.ones(len(a),dtype=np.uint8),(a,b)),shape=(int(union.sum()),)*2)
    _,cc = connected_components(graph,directed=False)
    support = []
    for m in blocks:
        y,x = np.where(m)
        # Count only patches whose four pixels are in the same depth-continuous component.
        components = cc[idx[y,x]]
        keep = ((cc[idx[y+1,x]]==components)&(cc[idx[y,x+1]]==components)
                &(cc[idx[y+1,x+1]]==components))
        support.append(set(components[keep].tolist()))
    joined = support[0]&support[1]
    return dict(face_pixels=[int(m.sum()) for m in masks],face_blocks=[int(m.sum()) for m in blocks],
                combined_components=len(joined),largest_shared_pixels=max((int((cc==i).sum()) for i in joined),
                                                                            default=0))


def samples(line,j,bank,cap,face,z,good,offset,lo,hi):
    points = []
    for v,u in line:
        q = int(face[v,u])
        b,c = int(bank[v,u]),int(cap[v,u])
        d = float(z[v,u])
        valid = bool(good[v,u])
        zone = ('invalid' if not valid else 'nearer_than_flanks' if d<lo-TOL else
                'through_depth' if d>hi+.002 else 'flank_compatible' if d<=hi+TOL else 'mid_depth')
        kind = ('same_row_face' if q in (2*j,2*j+1) else f'face_row_{q//2}' if q>=0 else
                f'bank_row_{b%13}' if b>=0 else f'cap_row_{c//2}' if c>=0 else 'no_code')
        cls = ('center' if kind=='same_row_face' and zone=='flank_compatible' else
               'deep' if kind=='no_code' and zone=='through_depth' else 'unresolved')
        points.append(dict(uv=[int(u+offset[1]),int(v+offset[0])],kind=kind,depth_zone=zone,
                           reader_class=cls,depth_m=d if np.isfinite(d) else None))
    return dict(samples=len(points),classes=dict(Counter(p['reader_class'] for p in points)),
                unresolved_breakdown=dict(Counter(p['kind']+' / '+p['depth_zone'] for p in points
                                                  if p['reader_class']=='unresolved')),
                points=points)


def analyze(f,j):
    with np.load(f,allow_pickle=False) as s:
        rgb,z,far = s['rgb'],s['measured'],s['far'].item()
        if not np.array_equal(z,s['depth']) or abs(s['hfov_rad'].item()-np.deg2rad(20))>1e-6:
            raise ValueError('unexpected native optics')
    verdict = native.measure(rgb,z,far=far,sigma=0.)
    ink = native.inks(rgb)
    y,x = np.where(ink>=0)
    offset = np.array([y.min(),x.min()])
    sl = np.s_[y.min():y.max()+1,x.min():x.max()+1]
    bank,z = ink[sl],z[sl]
    cap,face = native.decode(rgb[sl])
    good = np.isfinite(z)&(z>0)&(z<far*.999)
    adjacent = [native.read_row(k,bank,cap,face,z,good,offset,0.) for k in (j-1,j,j+1)]
    row,proof = adjacent[1]
    if any(p is None for _,p in adjacent):
        raise ValueError('missing expected same-scene row evidence')
    _,_,line,_ = proof
    lo,hi = sorted(row['flank_depth_m'])
    main = samples(line,j,bank,cap,face,z,good,offset,lo,hi)
    if any(main['classes'].get(c,0)!=row[c] for c in ('center','deep','unresolved')):
        raise ValueError('native sample accounting changed')
    # A single predetermined alternate line: actual bank pixels nearest the bank medians.
    anchors = []
    for code in (j,13+j):
        bank_pts = native.bank_patch((bank==code)&good)
        mid = np.median(bank_pts,axis=0)
        anchors.append(bank_pts[np.argmin(np.sum((bank_pts-mid)**2,axis=1))])
    a,b = anchors
    alt = np.rint(np.linspace(a,b,int(np.max(abs(a-b)))+1)).astype(int)
    alternate = samples(alt[3:-3],j,bank,cap,face,z,good,offset,lo,hi)
    # Exact neighboring hull from the existing two-face support check.
    pts = np.asarray([p for _,(a,b,_,_) in adjacent for p in (a,b)])
    eq = ConvexHull(pts).equations
    coords = np.moveaxis(np.indices(z.shape),0,-1)
    in_hull = (coords@eq[:,:2].T+eq[:,2]<=1e-8).all(-1)
    measured = good&(z>=lo-TOL)&(z<=hi+TOL)
    codes = (2*j,2*j+1)
    hull = patch_graph(face,z,measured&in_hull,codes)
    has_both = native.both_present(j,{k:r for k,(r,_) in enumerate(adjacent,j-1)},
                                   [None]*(j-1)+[p for _,p in adjacent],face,z,good,0.)
    if has_both!=all(hull['face_blocks']):
        raise ValueError('two-patch diagnostic disagrees with native predicate')
    geometry = dict(native_chord=main,median_bank_chord=alternate,
                    registered_hull=hull,
                    entire_bank_crop=patch_graph(face,z,measured,codes),
                    native_both_patches=has_both)
    return verdict,geometry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',type=Path,required=True)
    a = p.parse_args()
    plan = load(SPEC)
    if any(digest(ROOT/k)!=v for k,v in plan['pins'].items()):
        raise ValueError('unregistered row-9 source artifact')
    for path,sha,_,_ in plan['frames'].values():
        if digest(a.frames/path)!=sha:
            raise ValueError('unregistered optical frame')
    files = (SPEC,Path(__file__),Path(native.__file__),
             *(ROOT/'scripts/vision'/f for f in ('m5_guided_bank_corridor_v1.py',
                 'm5_guided_bank_corridor_v2.py','cell_certificate_v1.py','ruler_readout.py')))
    a.out.mkdir(exist_ok=False)
    lock = a.out/'registration.json'
    write(lock,dict(plan=plan,sources={f.relative_to(ROOT).as_posix():digest(f) for f in files}))
    archived = load(ROOT/'validation/task/m5_guided_slip_optical_capture_v1/row_diagnostic.json')
    old = {f['phase']:f for f in archived['frames']}
    j = plan['row']
    rows = {}
    for case,(path,sha,verdict,n) in plan['frames'].items():
        r,g = analyze(a.frames/path,j)
        if (r['verdict'],r['prefix_mm'])!=(verdict,n):
            raise ValueError('native verdict changed')
        if case.startswith('slip_') and r['rows']!=old[case[5:]]['rows']:
            raise ValueError('original row results did not reproduce')
        rows[case] = dict(frame_sha256=sha,verdict=verdict,prefix_mm=n,state=r['rows'][j]['status'],**g)
        print(case,r['rows'][j]['status'],g['native_chord']['unresolved_breakdown'],
              g['registered_hull'],g['entire_bank_crop'],g['median_bank_chord']['classes'])
    write(a.out/'diagnosis.json',dict(registration_sha256=digest(lock),row=j,cases=rows,
                                     changes_prior_verdict=False,authorizes_motion=False))


if __name__=='__main__':
    main()
