"""Estimate physical depth at the same centre transect from disjoint surface banks."""
import math
import numpy as np
from phase4_plain_read import datum,face,wall,require,Unreadable
from phase4_span import FOCAL,point

def bank(axis,u,d,ends,good,depth):
    # Use the same optical centre line on both sides. Each side estimates
    # its own lip and surface with no borrowing from the opposite side.
    lateral = u[0]+6.5
    chosen = abs(ends-np.median(ends))<8
    require(chosen.sum()>=12)
    lip = np.polyfit(lateral[chosen],ends[chosen],1)
    scatter = np.std(ends[chosen]-np.polyval(lip,lateral[chosen]))
    require(abs(lip[0])<.6 and scatter<1.3)
    inside = (d>=2)&(d<=ends-2)&chosen
    keep = inside&good
    require(keep.sum()>=.85*inside.sum() and (keep&(d>=ends-5)).sum()>=48)
    t = d[keep]/ends[np.where(keep)[1]]
    require(np.histogram(t,bins=np.linspace(0,1,9))[0].min()>=.06*inside.sum())
    z = depth[keep].astype(float)*1000
    require(np.all((100<z)&(z<170)))
    # A low-order fit for longitudinal curvature and lateral tilt.
    h = t-1.
    a = (u[keep]+6.5)/8
    design = np.column_stack([np.ones(len(h)),h,h*h,h**3,a])
    fit,_,rank,_ = np.linalg.lstsq(design,z,rcond=None)
    sigma = np.std(z-design@fit)
    require(rank==5 and .25<=sigma<=.85 and abs(fit[1]/lip[1])<.12 and abs(fit[4]/8)<.09)
    c,s = math.cos(axis.angle),math.sin(axis.angle)
    x = axis.x-6.5*c
    y = axis.y-6.5*s
    far = point(x,y,1000*axis.depth)
    near = point(x+s*lip[1],y-c*lip[1],fit[0])
    length = float(np.linalg.norm(far-near))
    require(1.<length<13.5)
    return dict(samples=len(z),length_mm=length,residual_mm=float(sigma),lip_px=float(lip[1]))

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
    banks = [bank(axis,u[:,i:i+16],d[:,i:i+16],ends[i:i+16],good[:,i:i+16],z[:,i:i+16])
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
