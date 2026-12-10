"""Sealed same-exposure retained-station lateral estimate for the v2.6 development runner."""
import numpy as np

from indexed_reference import _contacts, _station
from bilateral_surface import _bank_plane, _ray
from m5_retained_print_v7 import decode

ROW = 9
COLUMNS = {9:0,14:6}
MAX_DEPTH_DISAGREEMENT_M = .00075


def stations(labels, z, f, far, R, t):
    ink = np.argwhere(labels>=0)
    if not ink.size:
        return {}
    y0,x0 = ink.min(0)
    y1,x1 = ink.max(0)+1
    offset = np.array((z.shape[1]/2-x0,z.shape[0]/2-y0))
    cropped = np.s_[y0:y1,x0:x1]
    lab,depth = labels[cropped],z[cropped]
    contacts = _contacts(lab,depth,far)
    found = {}
    for j in range(1,13):
        for lane,col in ((0,9),(6,14)):
            q = _station(lab,depth,contacts,j,lane,offset,f,far)
            if q is not None:
                found.setdefault(j,{})[col] = (R@q[1]+t).tolist()
    return found


def by_row_range(lab,z,far,f,uv,pp,codes):
    good = np.isfinite(z)&(z>0)&(z<far*.999)&np.isin(lab,codes)
    yy,xx = np.where(good)
    coords = np.column_stack((xx+.5,yy+.5))-uv
    radii = np.linalg.norm(coords,axis=1)
    local = radii<=3.
    if local.sum()<6:
        return None
    depth_init = float(np.median(z[yy[local],xx[local]]))
    q = _bank_plane(lab,z,codes,uv,pp,f,far,depth_init)
    if q is None:
        return None
    coords = coords[radii<=.0015*f/depth_init]
    A = np.column_stack((coords,np.ones(len(coords))))
    covariance = np.linalg.inv(A.T@A)
    leverage = float(covariance[2,2])
    return (float(q[0]),1./leverage) if np.isfinite(leverage) and leverage>0 else None


def split_target(labels, depth, f, far, contacts, col):
    lane = COLUMNS[col]
    pp = np.array(depth.shape[::-1])/2
    initial = _station(labels,depth,contacts,ROW,lane,pp,f,far)
    if initial is None:
        return dict(reason='original junction not verified')
    uv,_ = initial
    a = (ROW-1)*8+lane
    fits = [by_row_range(labels,depth,far,f,uv,pp,c) for c in ((a,a+1),(a+8,a+9))]
    if any(q is None for q in fits):
        return dict(reason='missing independent row fit',fits=fits)
    values,weights = np.asarray(fits).T
    if np.ptp(values)>MAX_DEPTH_DISAGREEMENT_M:
        return dict(reason='row depths disagree',fits=fits)
    depth_at_junction = 1./np.average(1./values,weights=weights)
    return dict(camera_m=(_ray(uv,pp,f)*depth_at_junction).tolist(),fits=fits)


def lateral_front(rows, front, forward, normal, current, spec):
    if not current:
        return dict(valid=False,reason='no current raw front')
    g = spec['geometry']
    lateral = np.cross(normal,forward)
    norm = np.linalg.norm(lateral)
    if not np.isfinite(norm) or norm<1e-9:
        return dict(valid=False,reason='invalid optical axes')
    lateral = lateral/norm
    pairs = {}
    for j,stations_at_row in rows.items():
        if set(stations_at_row)!=set(spec['columns']):
            continue
        l,r = map(np.asarray,(stations_at_row[k] for k in spec['columns']))
        chord = r-l
        width = np.linalg.norm(chord)
        midpoint = (l+r)*.5-front
        if (g['minimum_chord_m']<=width<=g['maximum_chord_m'] and
                abs(chord@forward)<=g['maximum_pair_skew_m'] and
                0<midpoint@forward<=g['maximum_second_station_distance_m']):
            pairs[j] = float(midpoint@forward),float(midpoint@lateral)
    for j in sorted(pairs,key=lambda j:pairs[j][0]):
        s0,b0 = pairs[j]
        if j+1 not in pairs or s0>g['maximum_first_station_distance_m']:
            continue
        s1,b1 = pairs[j+1]
        if not g['minimum_station_spacing_m']<=s1-s0<=g['maximum_station_spacing_m']:
            continue
        adjust = b0-s0*(b1-b0)/(s1-s0)
        return dict(valid=True,rows=[j,j+1],correction_m=adjust,front=(front+adjust*lateral).tolist())
    return dict(valid=False,reason='no consecutive bilateral stations ahead',eligible_rows=sorted(pairs))


def estimate_alignment(rgb, z, f, far, R, t, front, forward, normal, spec):
    labels = decode(rgb)
    rows = stations(labels, z, f, far, R, t)
    rows[ROW] = {}
    contacts = _contacts(labels, z, far)
    for col in COLUMNS:
        target = split_target(labels, z, f, far, contacts, col)
        if 'camera_m' in target:
            rows[ROW][col] = (R @ target['camera_m'] + t).tolist()
    return lateral_front(rows, front, forward, normal, True, spec)
