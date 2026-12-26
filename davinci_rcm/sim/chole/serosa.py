"""Material-space folds and small lobules on the mobile anterior serosa."""
from functools import lru_cache
import numpy as np
from .mesh import grid,xyz
from .tissue import NU,NV

@lru_cache(maxsize=1)
def detail():
    u,v=grid(NU,NV)
    a=(v-.5)*2*np.pi
    s,c=np.sin(a),np.cos(a)
    # Smoothly vary the contour over the visible shoulder. Preserve the
    # measured cuff, the deep face and the fibre attachment corridor.
    window=np.clip(np.minimum(u-.123,.902-u)*11.,0.,1.)
    window=window**2*(3.-2.*window)*np.clip((c+.25)*1.9,0.,1.)
    window*=np.clip((s+.98)*9.,0.,1.)
    ridge=.41*np.sin(13*u+1.7*s)+.26*np.cos(20*u-3*a)+.21*np.sin(5*a+11*u)
    ridge-=.83*np.exp(-((u-.413-.028*s)/.06)**2-((a-.45)/.69)**2)
    ridge+=.85*np.exp(-((u-.742+.027*s)/.092)**2-((a+.21)/.62)**2)
    fat=np.zeros_like(u)
    lobes=np.zeros_like(u)
    rng=np.random.default_rng(6031)
    # The lipid deposits form oblique, interrupted chains, anchored in
    # wall coordinates. Smaller daughter lobules nest against the larger ones.
    for cx,cy,w,h,skew,gain in [
          (.239,.51,.066,.28,-2.3,.95),(.298,.19,.055,.118,-1.6,.78),
          (.331,.68,.046,.21,2.7,.63),(.477,1.04,.136,.13,1.2,.73),
          (.768,-.66,.072,.164,2.9,.81),(.827,-.30,.042,.20,3.4,.74),
          (.58,-1.04,.101,.086,-1.5,.58),(.636,.34,.027,.066,.6,.40)]:
        dx=u-cx
        dy=a-cy-skew*dx+.039*np.sin(63.*u+cy)
        radius=(dx/w)**2+(dy/h)**2
        mass=np.exp(-1.13*radius)*gain
        fat+=mass
        for _ in range(21):
            tx,ty=rng.normal(0.,.64,2)
            rx,ry=rng.uniform(.010,.028),rng.uniform(.025,.094)
            d=((dx-w*tx)/rx)**2+((dy-h*ty)/ry)**2
            lobe=gain*np.exp(-d)*rng.uniform(.42,1.04)
            lobes=np.maximum(lobes,lobe)
    lipid=np.clip(window*(.89*fat+.67*lobes),0.,1.)
    relief=(ridge+.58*fat+.36*lobes)*window
    shift=xyz(-.115*s*relief,relief*s,relief*c)
    return shift.reshape(-1,3).astype('f4'),lipid.astype('f4')
