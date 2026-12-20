"""Visible entrance walls with a moving instrument. A previous chart locates the search window only."""
import numpy as np

import phase4_slit_entrance as optical
from phase4_slit_entrance import need,Unreadable,SHAPE,SIDES,face,wall


def current(pixels,anchor,result):
    rgb,z,valid = pixels
    need(z.shape==valid.shape==SHAPE and rgb.shape==(*SHAPE,3) and z.dtype==np.float32
         and rgb.dtype==np.uint8 and valid.dtype==bool and np.array_equal(valid,z>0)
         and result['digest']==optical.fingerprint(pixels) and result['bound']
         and result['jaw'] in ('closed','open') and anchor['jaw']=='closed' and anchor['bound']
         and result['digest']!=anchor['digest'],'unbound current image')
    out = dict(digest=result['digest'],reference=anchor['digest'],jaw=result['jaw'],
               sides={},missing={},metal={},authority=False)
    frame = optical.basis(anchor['chart'])
    o,h,d = frame[:3]
    x,y = np.rint(o).astype(int)
    need(90<=x<SHAPE[1]-90 and 90<=y<SHAPE[0]-90,'out of view')
    yy,xx = np.mgrid[y-90:y+91,x-90:x+91]
    xy = np.stack([xx.ravel(),yy.ravel()],axis=1)
    depth = z[yy,xx]
    ok = valid[yy,xx]&np.isfinite(depth)&(depth>.10)&(depth<.17)
    patch = rgb[yy,xx]
    r,g,b = patch.astype(np.int16).transpose(2,0,1)
    metal = ((b>r+5)&(g>r-5)&(b>g+4)&(g>42)&(g<245)).ravel()
    s,t = (xy-o)@h,(xy-o)@d
    window = xy,s,t,depth.ravel(),face(patch).ravel(),wall(patch).ravel(),ok.ravel()
    for name,sign in zip(SIDES,(-1,1),strict=True):
        zone = (sign*s>=5.)&(sign*s<=36.)&(t>13.)&(t<70.)
        out['metal'][name] = int((zone&metal).sum())
        try:
            measured = optical.corner(sign,frame,window)
            # Metal replacing the background at the lip cannot be treated as clear space.
            p = np.asarray(measured['xy'])
            local = (abs((xy-p)@h)<=4.)&(abs((xy-p)@d)<=6.)
            need(not np.any(local&metal),'instrument at wall')
            out['sides'][name] = measured
        except Unreadable as exc:
            out['missing'][name] = str(exc)
    return out
