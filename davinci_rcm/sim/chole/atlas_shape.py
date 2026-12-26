"""Map atlas coordinates to the retracted M0 local field, in millimetres."""
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.interpolate import CubicSpline
from .mesh import xyz
from . import resource


@lru_cache(maxsize=1)
def atlas():
    path=resource('hepatobiliary.npz')
    doc=json.loads(resource('manifest.json').read_text(encoding='utf8'))
    if sha256(path.read_bytes()).hexdigest()!=doc['sha256']:raise ValueError('Invalid atlas digest')
    with np.load(path,allow_pickle=False) as z:return dict(z)


def blend(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def sample(img,x,y):
    x,y=np.broadcast_arrays(x,y)
    return map_coordinates(img,[x.ravel(),y.ravel()],order=1,mode='nearest').reshape(x.shape)


def wall(u,a,p):
    bp=atlas()
    v=np.clip((u-.015)/.97,0,1)*110.
    t=(a%(2.*np.pi))*(144/(2*np.pi))
    radii=bp['radius']
    r=sample(np.c_[radii,radii[:,:1]],v,t)
    cy,cz=(np.interp(u,bp['u'],x) for x in bp['center'].T)
    # Register to a partially elevated bed, preserving the two calibrated bites.
    mid=blend((u-.055)/.15)*blend((.978-u)/.10)
    s,c=np.sin(a),np.cos(a)
    w=mid*(.91-.85*np.exp(-((s+1.)/.22)**2))
    # Local traction and distension inflate the flattened atlas across the
    # depth axis. Detrend the centre so both grasps remain at the same ports.
    yc=-3.7+14.8*u+1.1*np.sin(7*u+.63)+.62*(3.3+4.88*np.sin(np.pi*u)+1.45*np.cos(np.pi*u))
    yc+=2.45*np.exp(-((u-.145)/.23)**2)+.54*(cy-2.)
    zc=2.25+5.8*u+.62*(2.3+4.4*np.sin(np.pi*u)+1.52*np.cos(np.pi*u))+.84*np.sin(6*u-.21)+.59*cz
    # Additional small, non-periodic serosal creases near the infundibulum.
    r+=.33*np.sin(4*a+9*u)*np.sin(17*u)+.13*np.sin(8*a+10*u)*np.sin(32*u)
    yz=xyz(yc+r*s,zc+1.235*r*c)
    p[...,1:]+=w[...,None]*(yz-p[...,1:])
    p[...,0]+=mid*(.48*np.sin(a*2+4*u)-.51*np.cos(3.*a+8*u)*np.sin(2.3*u))
    return p


def liver_relief(x,y):
    bp=atlas()
    # The neck rotates up and laterally under traction, while the bed remains
    # oblique. Modulate the far transition using the original occupancy mask.
    i=112.+2*(x-3.5+.07*y)
    j=112.+2*(y-5.-.145*x)
    skin=sample(bp['floor'],i,j)
    weight=sample(bp['coverage'],i,j)
    blend_in=.23+.50*blend((y+6.)/17.)
    relief=weight*blend_in*(np.clip(skin+6.5,-8.,10.)-.5)
    return relief


@lru_cache(maxsize=2)
def duct_profile(k):
    d=atlas()
    raw=d[f'line{k}']
    caliber=d[f'caliber{k}']
    q=np.r_[0,np.cumsum(np.linalg.norm(np.diff(raw,axis=0),axis=1))]
    q/=q[-1]
    # Preserve local bends and calibre variation along the staged duct remnant.
    detail=raw-((1.-q[:,None])*raw[0]+q[:,None]*raw[-1])
    profile=np.c_[detail,caliber/np.median(caliber)]
    return CubicSpline(q,profile)


def duct(path,radii,k):
    path=np.asarray(path,float)
    u=np.linspace(0,1,len(path))
    mark=duct_profile(k)(u)
    if k==3079:
        path+=mark[:,:3]*[.15,.12,.10]
    else:
        path+=mark[:,:3]*[.18,.25,.19]*(1.-u[:,None])
    return path,np.asarray(radii)*np.clip(.57+.43*mark[:,3],.77,1.14)
