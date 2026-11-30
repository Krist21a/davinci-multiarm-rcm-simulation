"""Split the visible live centre face out of v2 background; no change to unknowns or aperture."""
import numpy as np

from markerless_stage1_supervision import SEAM, NU, _SURFACE_TRIS, native_crop, pixel_hits, project

SEAM_FACES = [(ix,edges) for ix,edges in _SURFACE_TRIS if ix[0]%NU==SEAM]


def intact_mask(a,prefix,old_mask):
    mask = old_mask.copy()
    nodes = a['label_nodes'].reshape(-1,3)
    if not len(nodes):
        return mask
    intr = a[prefix+'intrinsics']
    crop,k = native_crop(intr)
    depth = a[prefix+'depth'][crop]
    cam = (nodes-a[prefix+'cam_t'])@a[prefix+'cam_R']
    uv = project(cam,k)
    live = {tuple(sorted((x,y))) for x,y,b in a['label_tissue_alive'] if b}
    for ix,edges in SEAM_FACES:
        if not all(e in live for e in edges):
            continue
        tri = list(ix)
        z = cam[tri,2]
        if not ((z>0)&(z<intr[3])).all():
            continue
        y,x,d = pixel_hits(uv[tri]+.5,z)
        use = (old_mask[y,x]==0)&(depth[y,x]>0)&(np.abs(depth[y,x]-d)<=.001)
        mask[y[use],x[use]] = 5
    return mask
