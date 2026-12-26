"""Two static anatomical states sharing a common local field and material IDs.
Analytic research phantom, not segmented patient data. No tissue solver in M1.
"""
import numpy as np
from numpy import sin, cos, exp, pi
from scipy.interpolate import CubicSpline
from .mesh import (grid, xyz, SAC, FAT, BOWEL, WALL, ARTERY,
                   DUCT, FILM, CLIP)


def gauss(x):
    return exp(-x*x)


def liver_edge(x):
    return -12.8 + 3.6*sin(x*.068+.29) + 6.9*gauss((x+32)/6.5) + .004*(x-6)**2


def liver_z(x,y):
    return (-3.3 + .058*x - .0048*(x-6)**2 + .128*y
            + 2.3*sin(.11*x+.045*y) + 2.4*sin(.126*y-.029*x)
            - 5.7*gauss((x-4)/19)*gauss((y-3)/14)
            + 3.85*gauss((x-19)/14)*gauss((y+6)/9)
            - 6.1*gauss((x+34-.37*y+.007*y*y+1.5*sin(.24*y))/3.1)
            - 3.3*gauss((x-42.+.27*y+2.5*sin(.13*y))/4.5)*gauss((y-8)/18)
            + .23*cos(.4*y+.21*x) + .13*cos(.51*x-.29*y))


def abdomen(m):
    u,v = grid(121,101)
    x,y = (u-.5)*560,(v-.5)*466
    z = -68 + .0012*(x*x+y*y) + 6*sin(.08*x+.061*y)+2*sin(.11*x-.27*y)
    m.surface(xyz(x,y,z),xyz(x/80,y/80),WALL,.78)
    # Overlapping convolutions, partly hidden below the liver and peritoneal apron.
    for path,r in [
        ([(-109,-34,-17),(-76,-36,-19),(-42,-22,-26),(2,-34,-29),(32,-28,-24),(67,-7,-21),(108,7,-16)],17),
        ([(-87,-71,-9),(-58,-52,-16),(-21,-51,-11),(25,-45,-12),(46,-32,-11),(77,-24,-6),(98,-39,-8)],15),
        ([(-117,-51,-10),(-82,-32,-8),(-74,-5,-7),(-85,19,-11),(-118,40,-9)],16),
        ([(111,-70,-9),(83,-62,3),(65,-49,1),(44,-45,-1),(21,-69,-3)],14),
        ([(-96,-77,7),(-54,-65,-1),(-43,-47,-6),(-5,-46,-3),(24,-59,0),(103,-76,-14)],12.6),
    ]:
        m.tube(path,r,BOWEL,sides=52,steps=110,rough=.066,ao=.84)


def adipose(m,rng,center,span,angle,depth,seed_tone):
    # A continuous lobulated fascia sheet, including fine wrinkles at the rounded lip.
    u,v = grid(135,91)
    a,b = (u-.5)*2,(v-.5)*2
    sx,sy = span
    X,Y = a*sx, b*sy
    x = center[0]+X*cos(angle)-Y*sin(angle)
    y = center[1]+X*sin(angle)+Y*cos(angle)
    rim = a*a+b*b+.045*sin(6*a+1)*sin(9*b) + .046*sin(11*a+11*b)
    h = np.zeros(a.shape)
    for radius, amount, gain in ((.28,43,1.11),(.115,261,.66),(.054,437,.23)):
        scale = radius*sy
        for _ in range(amount):
            ci,cj = rng.uniform(-1,1,2)
            sd = rng.uniform(.6,1.4)*scale
            i,j = int((ci+1)*67),int((cj+1)*45)
            w,q = round(2.8*sd/sx*67)+1,round(2.8*sd/sy*45)+1
            sl = np.s_[max(0,i-w):i+w+1,max(0,j-q):j+q+1]
            d = ((X[sl]-ci*sx)/sd)**2 + ((Y[sl]-cj*sy)/sd)**2
            h[sl] += gain*rng.uniform(.55,1.8)*np.exp(-.93*d)
    h -= np.mean(h)
    h += .104*sin(.91*x+1.3*y)*sin(1.41*x-.72*y)+.06*cos(.32*x+2.48*y)
    z = depth + h - 2.4*rim - 17*np.maximum(0.,rim-.63)**1.29 - 15*np.maximum(0.,rim-.9)
    # Roll the square boundaries underneath the visible surface.
    z -= 21*(a**16+b**16)
    ao = np.clip(1.+.1*h-.45*rim,.34,1.15)
    m.surface(xyz(x,y,z),xyz(x/53,y/53),FAT,ao,seed_tone+.26*h)


def hilum(m,film):
    # A short clipped pair of remnants. All cut ends are closed and dry in M1.
    for kind, offset, r in ((DUCT,0.,1.91),(ARTERY,5.3,1.12)):
        base = np.array([-24.2+offset,-19.53+.48*offset,-.34])
        p = np.array([[-10,-12,-10],[-5,-6,-5],[-2,-2,-2],[0,0,0],[2.1,2.7,1.4],
                      [3.2,4.7,2.1],[3.5,5.1,2.3],[3.6,5.3,2.4]])
        if kind == ARTERY:
            p[:,0] -= np.linspace(-1,2,len(p))
        profile = np.array([1.17,1.11,1.08,.84,.73,.89,.53,.012])
        if kind==ARTERY:
            p[4:,1]-=1.89
            p[4:,2]-=.71
            p[4:,0]-=.26
        m.tube(p+base,profile*r,kind,sides=32,steps=47,ao=.78,rough=.172)
        # Small U-shaped clips with flattened center and rounded end.
        for t in ([.18,2.83] if kind==DUCT else [.9]):
            c = base + np.array([t*.69,t,t*.54])
            if kind==ARTERY:
                c[0]-=1.1
            size = r+1.19
            axis = np.array([.88,-.44,-.22])
            back = np.array([.05,-.22,.97])
            line = [c+axis*x*size+back*z*r for x,z in
                    ((.99,-.21),(.36,-.45),(-.45,-.46),(-.95,-.28),(-1.05,.37),(-.91,.93),
                     (-.44,1.01),(.26,.96),(.83,.60),(.99,.17))]
            # Rounded rectangular titanium strip, continuously bent across the stump.
            u,v = grid(55,23)
            center = CubicSpline(np.linspace(0,1,len(line)),line)(u[:,0])
            tang = np.gradient(center,axis=0)
            n = np.cross(tang,np.array([.44,.84,.21]))
            n /= np.linalg.norm(n,axis=1,keepdims=True)
            def flat(x):
                return np.sign(x)*abs(x)**.51
            clip = (center[:,None]+.22*n[:,None]*flat(cos(v*pi*2))[...,None]
                    +np.array([.25,.44,.115])*flat(sin(v*pi*2))[...,None])
            m.surface(clip,xyz(u,v),CLIP,closed=True)
    m.tube([(-53,-50,-12),(-41,-31,-9),(-33,-23,-6),(-32,-16,-10),(-37,-8,-18)],
           [3.5,3.6,3.,3.2,3.1],DUCT,steps=78,sides=28,ao=.62,rough=.045)
    # Wisps of fatty serosa overlap the bases. The clipped stumps are not
    # free-standing cylinders and the deeper duct stays mostly obscured.
    t,v=grid(67,31)
    x=-32.+16.5*t+1.27*v+.46*sin(13*t+4*v)
    y=-26.5+9.1*v+2.8*t+1.01*sin(8*t+v)+.42*cos(31*t-.44*v)
    z=-1.35+2.9*sin(pi*v)+.69*cos(13*t)+.28*sin(32*t+2*v)+.161*sin(61*t-v)
    opacity=(.74+.20*sin(29*t+2*v))*np.clip(np.minimum(t,1.-t)*6.,0.,1.)
    opacity*=np.clip(np.minimum(v,1.-v)*6.,0.,1.)
    film.surface(xyz(x,y,z),xyz(.37*t,.28*v),FILM,.79,0.,opacity)
    for x,y,z,s in [(-26.7,-20.7,.46,1.16),(-20.2,-20.9,-.95,1.52),(-16.5,-18.8,-1.64,1.64)]:
        a,b=grid(26,19)
        rho=s*sin(pi*a)**.67*(1.+.106*sin(6*pi*b+2*a)+.069*sin(10*pi*b-4*a))
        tuft=xyz(x+1.23*rho*cos(2*pi*b)+1.66*a,y+1.14*rho*sin(2*pi*b)+2.*a,z+3.2*a-1.7)
        m.surface(tuft,xyz(a*.19,b*.14),FAT,.72,.32,closed=True)


def sac(u,a,lift):
    # Longitudinal profile, noncircular cross sections and two small static traction folds.
    x = -22.+51.*u - 3.8*gauss(u/.076)+5.*gauss((1.-u)/.042)
    r = CubicSpline([0,.029,.10,.18,.29,.44,.60,.69,.79,.88,.94,.982,1],
                    [.23,2.17,5.77,7.28,7.18,10.44,13.4,14.34,14.1,12.2,9.51,3.06,.24])(u)
    s,c = sin(a),cos(a)
    fold = .82*gauss((u-.16)/.157)+.63*gauss((u-.98)/.092)
    r *= 1. + .031*sin(3*a+6*u) + .019*cos(4*a-7*u) + .012*cos(6*a+11*u)
    r += (.32*sin(11*a+6*u+2*sin(11*u))+.183*sin(16*a+22*u)+.16*cos(23*a-7*u))*fold
    r += .17*sin(21*u+2.2*a)*sin(4*a-7*u)+.062*sin(51*u+3*sin(6*a))*cos(9*a+8*u)
    y = -4.7+14.8*u+1.34*sin(7*u+.63) + r*s + 2.45*gauss(u/.084)+4.65*gauss((u-1)/.054)
    y -= 1.26*gauss((u-.29)/.13)*(.3-s)
    z = 1.8 + 5.8*u + .96*r*c + .68*sin(6*u-.21)
    x -= 2.27*s*sin(pi*u)
    z += 2.2*gauss(u/.13)+4.2*gauss((u-1)/.062)
    z += .032*sin(67*u+4*sin(a*7))*cos(13*a-4*u)
    # Neck already mobilised, fundal attachment closer to the bed.
    y += 2.88*gauss((u-.145)/.24) + lift*(3.3+4.88*sin(pi*u)+1.45*cos(pi*u))
    z += 1.21*gauss((u-.18)/.24) + lift*(2.3+4.4*sin(pi*u)+1.52*cos(pi*u))
    return xyz(x,y,z)


def gallbladder(m,lift):
    u,v = grid(225,159)
    a = (v-.5)*2*pi
    p = sac(u,a,lift)
    ao = np.clip(.88+.14*cos(a)+.06*sin(a)+.08*lift,.54,1.04)
    tone = (.15+.71*cos(1.49*pi*u+.45) - .37*sin(a) + .16*cos(3*a+6*u)
            + .51*gauss((u-.98)/.095)+.14*sin(15*u+2*a))
    m.surface(p,xyz(u,v),SAC,ao,tone,closed=True)
