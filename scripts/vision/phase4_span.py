"""Independent metric cross-check for the unprinted stock REVIEW image.

Diagnostic only. This is an observed chord, not the material geodesic or
a certificate. There are 13 nominal one-mm intervals between physical
ends. Account for bulk shortening using the actual reference exposure.
"""
import math

import numpy as np

from phase4_plain_read import datum, face, wall, require, Unreadable

FOCAL = 1280/math.tan(math.radians(10))


def point(x,y,z):
    return np.array([(1279.5-x)/FOCAL,(959.5-y)/FOCAL,1.])*z


def measure(rgb,depth,valid):
    axis = datum(rgb,depth,valid,20)
    u,d = np.meshgrid(np.arange(-22,10),np.arange(360,-1,-1))
    x,y = axis.pixels(u,d)
    require(x.min()>=0 and x.max()<2560 and y.min()>=0 and y.max()<1920)
    pixels = rgb[y,x]
    skin = face(pixels)
    ends = 360-skin.argmax(0)
    rims = 360-(skin|wall(pixels)).argmax(0)-ends
    require(np.all(skin.any(0)) and np.all((ends>40)&(ends<260))
            and np.count_nonzero((rims>=22)&(rims<=42))>=26)
    sides = []
    for lo in (-22,-6):
        cols = (u>=lo)&(u<lo+16)
        mid = lo+7.5
        inside = (d<=ends-2)&(d>ends-32)&cols
        keep = inside&skin&valid[y,x]&np.isfinite(depth[y,x])
        # Reject missing depth on either bank and at the lip itself.
        require(keep.sum()>=.85*inside.sum() and np.count_nonzero(keep & (d>=ends-5))>=48)
        z = depth[y[keep],x[keep]].astype(float)*1000
        require(np.all((100<z)&(z<170)))
        design = np.column_stack((np.ones(len(z)),(d-ends)[keep],u[keep]-mid))
        fit,_,rank,_ = np.linalg.lstsq(design,z,rcond=None)
        sigma = np.std(z-design@fit)
        require(rank==3 and .25<=sigma<=.85 and abs(fit[1])<.12 and abs(fit[2])<.09)
        far = point(*axis.pixels(mid,0),1000*axis.depth)
        near = point(*axis.pixels(mid,np.mean(ends[cols[0]])),fit[0])
        length = float(np.linalg.norm(far-near))
        require(1.<length<13.5)
        sides.append(dict(samples=len(z),length_mm=length,residual_mm=float(sigma)))
    return dict(banks=sides,x=axis.x,y=axis.y,angle=axis.angle,z=axis.depth)


def observe(rgb,depth,valid,reference=None):
    try:
        current = measure(rgb,depth,valid)
        lengths = [b['length_mm'] for b in current['banks']]
        require(abs(lengths[0]-lengths[1])<=.45)
        if reference is None:
            require(all(10.5<t<12. for t in lengths))
            return dict(status='BASELINE',measurement=current)
        require(reference['status']=='BASELINE')
        ref = reference['measurement']
        require(abs(current['z']-ref['z'])<.001 and abs(current['angle']-ref['angle'])<.01
                and math.hypot(current['x']-ref['x'],current['y']-ref['y'])<8.)
        prior = [b['length_mm'] for b in ref['banks']]
        require(len(prior)==2 and all(10.5<t<12. for t in prior) and abs(prior[0]-prior[1])<=.45)
        progress = [13.*(1.-l/t) for l,t in zip(lengths,prior)]
        require(abs(progress[0]-progress[1])<=.45 and min(progress)>0)
        return dict(status='OBSERVED',measurement=current,progress_mm=sum(progress)/2,
                    bank_estimates_mm=progress)
    except (Unreadable,KeyError,TypeError,np.linalg.LinAlgError):
        return dict(status='UNKNOWN')
