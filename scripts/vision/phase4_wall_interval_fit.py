"""Fit a wall normal consistent with its measured chord. No motion or mesh inputs."""
from unittest.mock import patch

import numpy as np

import phase4_observed_wall as wall
from phase4_observed_wall import unit,require,lift,planar,window


def solve(u,ray,back,centre,prior):
    # Offset along the lip ray is the only unknown. The neutral chord perpendicular
    # to u should itself be perpendicular to every in-plane displacement of the wall.
    proj = np.eye(3)-np.outer(u,u)
    a = ray@proj@ray
    b = -ray@proj@(back+centre)
    c = centre@proj@back
    require(a>1.e-6 and b*b>4.*a*c)
    candidates = []
    for sign in (-1.,1.):
        depth = (-b+sign*np.sqrt(b*b-4.*a*c))/(2.*a)
        point = ray*depth
        diff = back-point
        if not (.1<depth<.17 and np.linalg.norm(point-prior)<=.0004 and
                .0025<np.linalg.norm(proj@diff)<.0125 and abs(diff@u)<.0004):
            continue
        v = unit(proj@diff)
        if abs(v@ray)>.5 and abs((centre-point)@v)<1.e-9:
            candidates.append((v,point))
    require(len(candidates)==1)
    return candidates[0]


def observe(packet,constants):
    samples = []
    project = wall.project
    def trace(ray,axis,actual):
        front = project(ray,axis,actual)
        samples.append((ray,actual,front))
        return front
    with patch.object(wall,'project',trace):
        base = wall.measure(packet,constants)
    require(len(samples)==1)
    ray,actual,front = samples[0]
    u = np.array(base['u'])
    a = planar.datum(*(window.Window(x) for x in packet),36)
    back = np.array(lift(a.x+2.*np.cos(a.angle),a.y+2.*np.sin(a.angle),a.depth))
    m = actual.mean(0)
    require(np.allclose(unit((np.eye(3)-np.outer(u,u))@(back-front)),base['heading'],
                        rtol=0.,atol=1.e-8))
    fit,point = solve(u,ray,back,m,front)
    # Conditional on the measured image edge and the far datum. No assumption that
    # a 2-sigma wall interval also covers other sources of optical error.
    normal = actual@fit
    sigma = float(normal.std(ddof=1)/np.sqrt(len(actual)))
    require(0.<sigma<.0012 and abs((m-point)@fit)<1.e-9)
    endpoints = [solve(u,ray,back,m+sign*2.*sigma*fit,front)[0] for sign in (-1,1)]
    radius = max(float(np.rad2deg(np.arccos(np.clip(fit@e,-1.,1.)))) for e in endpoints)
    return dict(base,adjusted=fit.tolist(),sigma_mm=1000.*sigma,radius_deg=radius)
