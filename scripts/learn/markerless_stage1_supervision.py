"""Optical weak targets; no ground-truth field is returned by the sensor decoder."""
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from build_visible_slit_labels import pixel_hits
from markerless_stage1_data import SIZE, native_crop
from render_twin_unprinted import _SURFACE_TRIS, NU, NV

ANCHOR_COLS = (9,14)
ANCHORS = (np.arange(NV)[:,None]*NU+np.array(ANCHOR_COLS)).ravel()
SEAM = NU//2-1
ACTIVE_COLS = range(ANCHOR_COLS[0]-1,ANCHOR_COLS[-1]+1)


def project(points, k):
    with np.errstate(divide='ignore',invalid='ignore'):
        uv = k[2:]-k[:2]*points[:,:2]/points[:,2,None]
    return uv


def _label_depth(raw, intr, crop):
    z = raw[crop]
    return np.where(np.isfinite(z)&(z>0)&(z<=float(intr[3])),z,0)


def _pixel_indices(uv):
    ok = np.isfinite(uv).all(-1)&(uv>=0).all(-1)&(uv<SIZE-1).all(-1)
    return np.where(ok[:,None],uv,0).round().astype(int),ok


def _cutter_pixels(a,prefix,k,depth,cad):
    """Accept only depth-corroborated pixels of the labelled cutter's moving jaws."""
    yaw = a['label_yaw_M']
    R = a[prefix+'cam_R']
    t = a[prefix+'cam_t']
    part_R,part_t = R.T@yaw[:3,:3],(yaw[:3,3]-t)@R
    angle = float(np.clip(a['label_jaw_rad'],0,cad['jaw_max']))
    zz = np.full(depth.shape,np.inf)
    for side,key in ((1,'jaw_plus'),(-1,'jaw_minus')):
        points = Rotation.from_rotvec([0.,0.,side*angle/2]).apply(cad[key+'_V'])+cad['hinge_Y']
        cam = points@part_R.T+part_t
        uv = project(cam,k)
        for tri in cad[key+'_F']:
            if not (cam[tri,2]>0).all():
                continue
            y,x,z = pixel_hits(uv[tri]+.5,cam[tri,2])
            near = z<zz[y,x]
            zz[y[near],x[near]] = z[near]
    return (depth>0)&(np.abs(zz-depth)<=.0005)


def sheet_targets(a, prefix, cutter=None):
    mask = np.full((SIZE,SIZE),255,dtype=np.uint8)
    uv_anchor = np.zeros((len(ANCHORS),2),dtype=np.float32)
    anchor_ok = np.zeros(len(ANCHORS),dtype=bool)
    points = np.zeros((3,2),dtype=np.float32)
    point_ok = np.zeros(3,dtype=bool)
    out = dict(mask=mask,points=points,point_ok=point_ok,xy=uv_anchor,anchor_ok=anchor_ok)
    nodes = a['label_nodes']
    if nodes.size==0:
        return out
    nodes = nodes.reshape(NV*NU,3)
    cam = (nodes-a[prefix+'cam_t'])@a[prefix+'cam_R']
    intr = a[prefix+'intrinsics']
    crop,k = native_crop(intr)
    depth = _label_depth(a[prefix+'depth'],intr,crop)
    uv = project(cam,k)
    key = a['label_tissue_alive']
    alive = {(min(x,y),max(x,y)):bool(ok) for x,y,ok in key}

    live_z = np.full(depth.shape,np.inf)
    dead_z = live_z.copy()
    live_id = np.zeros(depth.shape,dtype=np.uint8)
    dead_row = np.full(depth.shape,-1,dtype=np.int8)
    patch = np.zeros(depth.shape,dtype=bool)
    for ix,edges in _SURFACE_TRIS:
        row,col = divmod(ix[0],NU)
        if col not in ACTIVE_COLS:
            continue
        cam_z = cam[list(ix),2]
        if not ((cam_z>0)&(cam_z<intr[3])).all():
            continue
        y,x,z = pixel_hits(uv[list(ix)]+.5,cam_z)
        patch[y,x] = True
        if all(alive.get(e,False) for e in edges):
            near = z<live_z[y,x]
            live_z[y[near],x[near]] = z[near]
            live_id[y[near],x[near]] = 2 if col<SEAM else 3 if col>SEAM else 0
        elif col==SEAM:
            near = z<dead_z[y,x]
            dead_z[y[near],x[near]] = z[near]
            dead_row[y[near],x[near]] = row
    visible_live = np.isfinite(live_z)&(depth>0)&(np.abs(depth-live_z)<=.001)
    # Keep solid foreground as ambiguous unless a separate instrument label proves identity.
    mask[visible_live] = live_id[visible_live]
    mask[~ndimage.binary_dilation(patch,iterations=3)&(depth>0)] = 0
    candidates = (dead_row>=0)&~visible_live&(depth>0)&(depth>dead_z+.002)
    pitch,ok = _pixel_indices(uv)
    x,y = pitch.T
    # Require positive same-depth support near the vertex, not a single edge pixel.
    for dx,dy in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
        d = depth[(y+dy).clip(0,SIZE-1),(x+dx).clip(0,SIZE-1)]
        ok_at = ok&(d>0)&(np.abs(d-cam[:,2])<=.001)
        if dx==dy==0:
            supported = ok_at
        else:
            supported |= ok_at
    both = supported.reshape(NV,NU)
    for row in range(NV-1):
        if both[row:row+2,SEAM].any() and both[row:row+2,SEAM+1].any():
            mask[candidates&(dead_row==row)] = 1
    # Exclude isolated raster slivers and take the last visually supported material row.
    cc,n = ndimage.label(mask==1)
    sizes = np.bincount(cc.ravel(),minlength=n+1)
    mask[(cc>0)&(sizes[cc]<2)] = 255
    if (mask==1).any():
        row = int(dead_row[mask==1].max())
        yy,xx = np.where((mask==1)&(dead_row==row))
        mid = uv[(row+1)*NU+SEAM:(row+1)*NU+SEAM+2].mean(axis=0)
        i = np.argmin((xx-mid[0])**2+(yy-mid[1])**2)
        for i_bank,col in enumerate((SEAM,SEAM+1)):
            node = (row+1)*NU+col
            if supported[node]:
                points[i_bank] = uv[node]
                point_ok[i_bank] = True
        if point_ok[:2].all():
            points[2] = xx[i],yy[i]
            point_ok[2] = True
    if cutter is not None:
        mask[_cutter_pixels(a,prefix,k,depth,cutter)&~visible_live&(mask!=1)] = 4
    anchor_ok[:] = supported[ANCHORS]
    uv_anchor[anchor_ok] = uv[ANCHORS][anchor_ok]
    return out
