"""Two disjoint visible surface strips from fixed edge to lip in a single REVIEW.

Reconstruct camera-space curves. This is an optical estimate on a non-anatomical
specimen. No plane, tool pose, band ID, cut count or simulator state is supplied.
"""
import math

import numpy as np

from phase4_plain_read import datum,face,wall,require,Unreadable
from phase4_span import FOCAL


def arc(axis,u,d,ends,good,depth):
    """Fit a smooth depth profile to a bank, then integrate in camera space."""
    mid = float(u[0].mean())
    lateral = u[0]-mid
    selected = abs(ends-np.median(ends))<8
    require(selected.sum()>=12)
    lip = np.polyfit(lateral[selected],ends[selected],1)
    residual = ends[selected]-np.polyval(lip,lateral[selected])
    require(abs(lip[0])<.6 and np.std(residual)<1.3)
    inside = (d>=2)&(d<=ends-2)&selected
    keep = inside&good
    require(keep.sum()>=.85*inside.sum() and (keep&(d>=ends-5)).sum()>=48)
    f = (d/ends)[keep]
    counts = np.histogram(f,bins=np.linspace(0,1,9))[0]
    require(counts.min()>=.06*inside.sum())
    z = depth[keep].astype(float)*1000
    require(np.all((100<z)&(z<170)))
    # A zero-centred quadratic estimates the two end depths independently
    # of either edge's single noisy depth pixel.
    design = np.column_stack((np.ones(len(f)),f-.5,(f-.5)**2))
    fit,_,rank,_ = np.linalg.lstsq(design,z,rcond=None)
    scatter = np.std(z-design@fit)
    require(rank==3 and .25<=scatter<=.85)
    t = np.linspace(0.,1.,65)
    zs = np.polyval(fit[::-1],t-.5)
    require(np.all((100<zs)&(zs<170)) and np.max(abs(np.diff(zs)))*64/lip[1]<.12)
    # Continuous pixel rays, preserving the observed perspective and taper.
    c,s = math.cos(axis.angle),math.sin(axis.angle)
    x = axis.x+c*mid+s*t*lip[1]
    y = axis.y+s*mid-c*t*lip[1]
    path = np.column_stack(((1279.5-x)/FOCAL,(959.5-y)/FOCAL,np.ones(len(x))))*zs[:,None]
    length = float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum())
    require(1.<length<13.5)
    return dict(samples=len(z),length_mm=length,residual_mm=float(scatter),lip_px=float(lip[1]))


def measure(rgb,depth,valid):
    axis = datum(rgb,depth,valid,20)
    u,d = np.meshgrid(np.arange(-22,10),np.arange(360,-1,-1))
    x,y = axis.pixels(u,d)
    require(x.min()>=0 and x.max()<2560 and y.min()>=0 and y.max()<1920)
    colors = rgb[y,x]
    skin = face(colors)
    ends = 360-skin.argmax(0)
    rims = 360-(skin|wall(colors)).argmax(0)-ends
    require(np.all(skin.any(0)) and np.all((ends>40)&(ends<260))
            and np.count_nonzero((rims>=22)&(rims<=42))>=26)
    good = skin&valid[y,x]&np.isfinite(depth[y,x])
    z = depth[y,x]
    banks = [arc(axis,u[:,i:i+16],d[:,i:i+16],ends[i:i+16],good[:,i:i+16],z[:,i:i+16])
             for i in (0,16)]
    return dict(banks=banks,x=axis.x,y=axis.y,angle=axis.angle,z=axis.depth)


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
