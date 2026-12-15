"""Check convergence on the same native rays without obtaining another shutter."""
import math

import numpy as np

from phase4_open_local_surface import fit
from phase4_open_surface import require, face, FOCAL


def solve(update,half):
    height = -half
    changes = []
    for i in range(8):
        change,quality = update(height)
        height += change
        require(abs(height+half)<.45)
        changes.append(float(change))
        if i>=2 and max(map(abs,changes[-2:]))<.010:
            return height+half,dict(quality,iterations=i+1,last_changes_mm=changes[-2:])
    require(False)


def surface(inputs,ref,far,axes,u,v,half):
    rgb,z,valid = inputs
    x0,y0 = int(ref.x),int(ref.y)
    require(280<=y0<=z.shape[0]-130 and 155<=x0<=z.shape[1]-245 and .15<half<.45)
    yy,xx = np.ogrid[y0-280:y0+130,x0-155:x0+245]
    c,s = math.cos(ref.angle),math.sin(ref.angle)
    lateral = c*(xx-ref.x)+s*(yy-ref.y)
    inward = s*(xx-ref.x)-c*(yy-ref.y)
    i,j = np.nonzero((abs(lateral)<100.) & (inward>0.) & (inward<175.))
    y,x = yy[i,0],xx[0,j]
    rays = np.column_stack([(959.5-x)/FOCAL,(719.5-y)/FOCAL,np.ones(len(x))])@axes.T
    anchor = 1000.*far@axes.T
    require(len(rays)>1000 and rays[:,2].min()>.15)
    noise = z[y,x].astype(float)*1000.
    visible = face(rgb[y,x][None,:,:])[0] & valid[y,x] & (noise>100.) & (noise<170.)

    def update(height):
        plane = (anchor[2]+height)/rays[:,2]
        dx = plane*rays[:,0]-anchor[0]-u
        dy = plane*rays[:,1]-anchor[1]-v
        return fit(dx,dy,visible,(noise-plane)*rays[:,2])

    return solve(update,half)
