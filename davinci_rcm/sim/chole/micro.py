"""Tiled mesoscopic tissue relief. All material coordinates move with the mesh."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from .textures import _noise, maps


@lru_cache(maxsize=1)
def tissue_maps():
    # Keep the static maps in CPU memory for repeated resets in this process.
    n=1024
    rng=np.random.default_rng(753)
    y,x=np.mgrid[:n,:n].astype('f4')
    def noise(k):return _noise(rng,k,n)
    def ridges(s):
        m=gaussian_filter(rng.normal(size=(n,n)).astype('f4'),s,mode='wrap')
        return m/m.std()
    # A warped cellular partition is used for fat lobules and fine red
    # parenchymal detail. Use a periodic nearest-neighbour query at the seam.
    points=rng.uniform(0,n,(2430,2))
    grid=np.stack([x+3.45*noise(28)+1.1*noise(107),y+3.6*noise(23)+1.18*noise(91)],-1)%n
    dist,ids=cKDTree(points,boxsize=n).query(grid,k=2)
    septa=1.-np.exp(-.043*(dist[:,:,1]-dist[:,:,0])**2)
    septa=gaussian_filter(.51*septa+.36+.115*rng.normal(size=len(points))[ids[:,:,0]],1.2,mode='wrap')
    # Wavy direction field for the striae of the connective plate.
    u=x+7.*noise(9)+1.41*noise(51)+.4*noise(147)
    v=y+4.*noise(11)
    stria=map_coordinates(ridges((17.,.94))+.47*ridges((6.,.56)),[v,u],order=1,mode='grid-wrap')
    pockets=ridges((3.8,5.3))+.41*noise(175)
    drops=gaussian_filter(np.maximum(0.,noise(360)-1.72)**.64,.86,mode='wrap')
    height=.21*septa+.79*drops+.034*stria+.076*pockets
    packed=np.stack([septa,.5+.16*stria,.5+np.roll(height,-1,1)-np.roll(height,1,1),
                     .5+np.roll(height,-1,0)-np.roll(height,1,0)],axis=-1)
    return (*maps(),np.clip(packed*255,0,255).astype('u1'))
