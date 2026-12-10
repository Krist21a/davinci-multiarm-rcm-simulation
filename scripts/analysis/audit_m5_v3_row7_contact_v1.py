"""Trace where the squeezed strip loses its bank contact, without changing its verdict."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/vision'))
import m5_v3_corridor_v5 as reader
from m5_v3_corridor_v2 import side_stations


ID = 'm5_v3_row7_contact_audit_v1'
PLAN = ROOT/f'config/task/{ID}.json'
DATA = ROOT/'validation/task'
CROSS = ndi.generate_binary_structure(2,1)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def checked(p,pin):
    if digest(p)!=pin:
        raise ValueError(f'SHA-256 mismatch: {p}')
    return p


def load(p):
    return json.loads(p.read_bytes())


def count(m):
    return int(np.count_nonzero(m))


def ink_name(bank,cap,face,y,x):
    for key,array in (('bank',bank),('cap',cap),('face',face)):
        if array[y,x]>=0:
            return f'{key}:{array[y,x]}'
    return 'blank'


def nearest(component,shore,bank,cap,face,owners,z,good,offset):
    if not component.any() or not shore.any():
        raise ValueError('missing endpoint for distance')
    dc = ndi.distance_transform_cdt(~component,metric='taxicab')
    ds = ndi.distance_transform_cdt(~shore,metric='taxicab')
    dist = int(dc[shore].min())
    # All points on any shortest Manhattan path, not a hand-picked path or ROI.
    between = (dc+ds==dist)&(dc>0)&(ds>0)
    hist = Counter()
    for y,x in np.argwhere(between):
        hist[(ink_name(bank,cap,face,y,x),int(owners[y,x]),bool(good[y,x]))] += 1
    groups = []
    for (ink,owner,valid),n in sorted(hist.items()):
        groups.append(dict(ink=ink,owner=owner,valid=valid,pixels=n))
    samples = []
    for y,x in np.argwhere(between)[:12]:
        samples.append(dict(yx=([y,x]+offset).tolist(),owner=int(owners[y,x]),
                            ink=ink_name(bank,cap,face,y,x),
                            z_mm=float(z[y,x])*1000 if good[y,x] else None))
    return dict(distance_px=dist,between_pixels=count(between),between_groups=groups,
                example_intervening_pixels=samples)


def trace(j,owners,bank,cap,face,z,good,sigma,edges,seen,banks,attached,*,offset):
    anchors = [b[j] for b in banks]
    lo,hi = (op(z[anchors[0]|anchors[1]]) for op in (np.min,np.max))
    near = good&(z>=lo-.001-3*sigma)&(z<=hi+.001+3*sigma)
    blank = (bank<0)&(cap<0)&(face<0)
    deep = blank&good&(z>hi+.002+3*sigma)
    window = (owners>=j-1)&(owners<=j+1)
    seed = deep&(owners==j)
    if not seed.any():
        raise ValueError('no witnessed deep samples in the registered strip')
    comp = ndi.binary_propagation(seed,structure=CROSS,mask=deep&window)
    if ndi.label(comp,structure=CROSS)[1]!=1:
        raise ValueError('row deep samples do not specify one four-connected region')
    global_comp = ndi.binary_propagation(seed,structure=CROSS,mask=deep)
    sides,full = [],[]
    for side in (0,1):
        bank_code = bank==j+13*side
        cap_code = np.isin(cap,(2*j+side,2*(j+1)+side))
        raw = bank_code|cap_code
        eligible = raw&near
        shore = reader.grow_bank(anchors[side],eligible,edges)
        full.append(shore)
        color_reachable = ndi.binary_propagation(anchors[side],structure=np.ones((3,3),bool),mask=eligible)
        unlimited = shore.copy()
        while True:
            new = reader.grow_bank(unlimited,eligible,edges)
            if np.array_equal(new,unlimited):
                break
            unlimited = new
        def contacts(mask):
            border = ndi.binary_dilation(mask,structure=CROSS)
            return dict(window=count(comp&border),full_roi=count(global_comp&border))
        stages = dict(raw_bank=bank_code,raw_caps=cap_code,raw=raw,valid=raw&good,
                      in_depth_range=eligible,connected_ignoring_edge_depth=color_reachable,
                      depth_connected_unlimited=unlimited,certified=shore)
        sides.append(dict(pixels={k:count(m) for k,m in stages.items()},
                          contacts={k:contacts(m) for k,m in stages.items()},
                          nearest=nearest(comp,shore,bank,cap,face,owners,z,good,offset),
                          raw_nearest_px=int(ndi.distance_transform_cdt(~comp,metric='taxicab')[raw].min())))
    shallow_sides = [(window&attached[s])|full[s] for s in (0,1)]
    return dict(dom_px=count(owners==j),deep_px=count(seed),window_component_px=count(comp),
                full_roi_component_px=count(global_comp),face_seen=bool(seen),
                bridge8=bool(reader._bridge8(*shallow_sides,edges)),
                near_mm=[float(lo-.001-3*sigma)*1000,float(hi+.001+3*sigma)*1000],
                deep_above_mm=float(hi+.002+3*sigma)*1000,left=sides[0],right=sides[1])


def examine(batch,case,plan):
    base = DATA/batch
    folder = base/case
    seal = load(checked(base/'decision.json',plan['batches'][batch]))['cases'][case]
    run = load(checked(folder/'run.json',seal['run_sha256']))
    registration = load(checked(folder/'registration.json',run['registration_sha256']))
    if registration['case']!=case or registration['run_id']!=run['run_id']:
        raise ValueError('registration disagrees')
    m = run['captures'][plan['frame']]
    file = checked(folder/m['file'],m['sha256'])
    if (m['closures'],m['tick'],m['fov_deg'],m['closed'])!=(4,18,20,True) or seal['receipts'][-1]['sha256']!=m['sha256']:
        raise ValueError('not the sealed fourth closed look')
    with np.load(file,allow_pickle=False) as f:
        rgb,z,far = f['rgb'],f['depth'],f['far'].item()
        if z.shape!=(1920,2560) or not np.allclose(f['q'],run['entrance_q'],rtol=0,atol=1e-6):
            raise ValueError('wrong optics or joints')
    ink = reader.inks(rgb)
    offset = np.array([v.min() for v in np.where(ink>=0)])
    details = {}
    original = reader.read_strip
    def tap(*args):
        row,pixels = original(*args)
        if args[0]==plan['row']:
            details.update(trace(*args,offset=offset))
            if count(pixels)!=row['through_pixels']:
                raise ValueError('witness count disagrees')
        return row,pixels
    with patch.object(reader,'read_strip',tap):
        optical = reader.measure(rgb,z,far=far,sigma=0.)
    if optical!=m['optical'] or not details:
        raise ValueError('independent optical replay differed')
    return dict(frame_sha256=m['sha256'],run_sha256=seal['run_sha256'],roi_offset_yx=offset.tolist(),
                verdict=optical['verdict'],prefix_mm=optical['prefix_mm'],row=optical['rows'][plan['row']],**details)


def run():
    plan = load(PLAN)
    checked(Path(reader.__file__),plan['reader_sha256'])
    inputs = [(batch,case) for batch in plan['batches'] for case in
              (('nominal','exact_10mm') if batch.endswith('_v5') else ('nominal',))]
    cases = {f'{b}/{c}':examine(b,c,plan) for b,c in inputs}
    # Fingerprint the actual reader helper modules, not only the top-level import.
    src = [Path(__file__),PLAN,Path(reader.__file__)]
    src += [Path(sys.modules[fn.__module__].__file__) for fn in (
        reader.bank_patch,reader.inks,reader.decode,reader.grow,reader.strips,reader.grow_bank,side_stations)]
    report = dict(id=ID,authorizes_motion=False,sources={p.resolve().relative_to(ROOT).as_posix():digest(p)
                  for p in src},distinct_exposures=len({r['frame_sha256'] for r in cases.values()}),cases=cases)
    with (DATA/(ID+'.json')).open('x',encoding='utf-8',newline='\n') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    run()
