"""Remeshed inferior liver, clipped hilum and lobulated omental apron."""
import numpy as np
from numpy import sin,cos,exp,pi
from .anatomy import abdomen,hilum,adipose,liver_edge,gallbladder
from .mesh import Mesh,xyz,grid,DUCT,LIVER,BED
from .tissue import field,LIFT
from .atlas_shape import duct


class AtlasMesh(Mesh):
    def tube(self,path,radius,kind,**kw):
        if kind==DUCT:
            path,radius=duct(path,radius,3079 if kw.get('steps')==78 else 3080)
        return super().tube(path,radius,kind,**kw)


def liver(m):
    u,v=grid(411,224)
    # Concentrate samples around the turning lip and the exposed plate.
    t=41.*v+58.*v**3-17.
    x=(u-.5)*(135.+272.*(u-.5)**2)
    roll=np.minimum(0.,t)/7.
    y=liver_edge(x)+np.maximum(t,0.)+7.*sin(roll)
    z=field(x,y)
    underside=np.minimum(0.,cos(roll))
    z+=2.*(7.6+1.4*sin(x*.124))*underside
    groove=exp(-((x+34-.37*y+.007*y*y+1.5*sin(.24*y))/3.3)**2)
    ao=(1.-.34*groove)*(1.-.31*exp(-((x-2)/24)**2-((y-5)/12)**2))
    ao*=np.clip(1.+roll*.26,.28,1.)
    m.surface(xyz(x,y,z),xyz(x/68,(t+.18*x)/68),LIVER,ao,.41*sin(.071*x-.11*y)+.3*groove)


def skirts(m,rng):
    # Interleaved translucent tags anchored along both lips of the opened bed.
    # Each narrow band has its own width, attachment angle and folded free edge.
    u,v=grid(15,11)
    for i in range(198):
        cx=rng.uniform(-21.5,22.1)
        cy=-9.3+.113*cx+1.24*sin(.317*cx)+rng.normal(0,2.42)
        length=rng.uniform(.5,4.8)
        width=rng.uniform(.12,1.24)
        phase=rng.random()*6.28
        x=cx+width*(u-.5)*(1.32-.93*v)+v*length*(.14+.31*sin(phase))+.125*v*sin(5*v+phase)
        y=cy+v*length+.27*width*sin(4*u+phase)
        z=field(x,y)+.052+v*rng.uniform(.18,.92)+sin(pi*v)*(.13+.08*sin(5*u+phase))
        opacity=(.26+.18*cos(5*u+phase))*np.maximum(0.,sin(pi*u)*sin(pi*v))**.39
        m.surface(xyz(x,y,z),xyz(.02*x+.02*u,.03*y),BED,.94,.32*sin(phase),opacity)


def apron(m,rng):
    for info in [
        ((-50,-27),(32,19),-.29,1.8,-.22),
        ((-30,-32.5),(24,13),.31,2.55,.19),
        ((-53,-12),(25,11),-.09,-.46,.15),
        ((-27,-21),(17,9),.4,-4.45,.42),
        ((-21,-25),(15,7),.41,-1.24,.39),
        ((-19,-17),(10,5.5),-.24,-2.66,.52),
        ((-11,-35),(24,12),-.12,-3.4,.22),
        ((18,-36),(31,13),-.18,-3.8,.16),
        ((51,-22),(31,18),.38,.15,-.12),
        ((66,-10),(26,11),.8,1.82,.31)]:
        adipose(m,rng,*info)


def build():
    solid,film=AtlasMesh(),Mesh()
    rng=np.random.default_rng(32721)
    abdomen(solid)
    liver(solid)
    apron(solid,rng)
    hilum(solid,film)
    gallbladder(solid,LIFT)
    skirts(film,rng)
    return solid,film
