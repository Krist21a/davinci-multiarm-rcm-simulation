"""Current distance to a material diagonal under the open tool. No actuator output."""
import math

import numpy as np

import phase4_closed_surface as material
from phase4_closed_surface import require, face, FOCAL


def sections(relative,geometry):
    """Find a neighbouring material section geometrically, without using a command."""
    u = geometry['lateral']
    require(np.shape(relative)==(3,) and np.isfinite(relative).all()
            and abs(u)<.15 and abs(relative[0]+u)<.25)
    matches = []
    for prefix in (0,3,5,7):
        v = float(material.design(prefix)@geometry['along'])
        require(-10.<v<-3.)
        if -.05<=relative[1]+v<=.65:
            matches.append((prefix+(2 if prefix else 3),u,v))
    require(len(matches)==1)
    return matches[0]


def fit(x,y,visible,delta):
    """Interpolate through two directly measured flanks. Never fill a missing flank."""
    inside = (abs(x)>=1.15) & (abs(x)<2.80) & (abs(y)<1.05)
    keep = inside & visible
    support,estimates = [],[]
    for direction in (-1,1):
        patch = inside & (direction*x>0.)
        valid = patch & keep
        n = int(valid.sum())
        require(n>=500 and n>=.90*patch.sum() and np.ptp(x[valid])>1.4 and np.ptp(y[valid])>1.8)
        support.append(n)
        rows = np.column_stack([np.ones(n),x[valid],y[valid]])
        local,_,rank,_ = np.linalg.lstsq(rows,delta[valid],rcond=None)
        require(rank==3 and np.isfinite(local).all() and np.linalg.norm(local[1:])<.25)
        estimates.append(float(local[0]))
    disagreement = abs(estimates[0]-estimates[1])
    require(disagreement<=.20)
    u,v = x[keep],y[keep]
    model = np.column_stack([np.ones(len(u)),u,v,u*u,v*v,u*v])
    coeff,_,rank,_ = np.linalg.lstsq(model,delta[keep],rcond=None)
    require(rank==6 and np.linalg.norm(coeff[1:3])<.25 and max(abs(coeff[3:]))<.10)
    noise = model@coeff-delta[keep]
    scatter = [float(np.std(noise[sign*u>0])) for sign in (-1,1)]
    require(max(scatter)<.30)
    return float(coeff[0]),dict(support=support,disagreement_mm=disagreement,scatter_mm=scatter)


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
    height = -half
    for _ in range(3):
        plane = (anchor[2]+height)/rays[:,2]
        dx = plane*rays[:,0]-anchor[0]-u
        dy = plane*rays[:,1]-anchor[1]-v
        change,quality = fit(dx,dy,visible,(noise-plane)*rays[:,2])
        height += change
    require(abs(change)<.025 and abs(height+half)<.45)
    return height+half,quality


def observe(inputs,reading,geometry,bias_mm):
    require(set(geometry)=={'rim','profile','bearing','along','lateral','bias_mm'}
            and type(bias_mm) is float and abs(bias_mm)<.05 and reading['jaw']=='open'
            and reading['observed'])
    ref = material.datum(*inputs,36)
    far,axes,half,check = material.reference_frame(inputs,ref,geometry['rim'],geometry['bearing'])
    tip = np.array(reading['tip_m'])
    require(np.linalg.norm(far-reading['edge_m'])<1.e-9)
    station,u,v = sections((far-tip)@axes.T*1000.,geometry)
    height,quality = surface(inputs,ref,far,axes,u,v,half)
    point = far+.001*np.array([u,v,height+bias_mm])@axes
    vector = (point-tip)*1000.
    return dict(station=station,diagonal_m=point.tolist(),vector_mm=vector.tolist(),
                distance_mm=float(vector@axes[1]),axes=axes.tolist(),height_mm=float(height),
                depth_check_mm=check,**quality)
