"""Fit a single native-wide optical scale across camera stops. No narrow or structural inputs."""
import math

import numpy as np

import phase4_wide_axis as origin
from phase4_wide_axis import curve,require,Unreadable


def projected(h,k):
    """Image extent on a perspective plane through the calibrated fixed edge."""
    return h/(1.+k*h)


def fit(inputs):
    return curve.observe(inputs,[{},{}])


def calibration(samples,station):
    require(len(samples)==4 and all(len(row)==5 for row in samples))
    xs,ys = [],[]
    counts = []
    for row in samples:
        available = [r for r in row if r['surface'] in ('CONTINUOUS','GAP')]
        counts.append(len(available))
        require(len(available)>=4 and any(r['surface']=='CONTINUOUS' for r in available))
        for r in available:
            measured = r['measurement']
            require(len(measured['banks'])==2)
            for b in measured['banks']:
                xs.append(projected(b['lip_px']+.5,station['gradient']))
                ys.append(b['length_mm'])
    # The direct curvature measurements are the response, not row numbers. Every usable
    # shutter and both sides contribute equally. No fitted offsets by arm, slot or side.
    require(min(xs)<9. and max(xs)>23.)
    X = np.column_stack((xs,np.ones(len(xs))))
    fit,_,rank,_ = np.linalg.lstsq(X,ys,rcond=None)
    error = float(np.sqrt(np.mean((X@fit-ys)**2)))
    require(rank==2 and fit[0]>0. and error<=.45)
    return dict(station,slope=float(fit[0]),intercept=float(fit[1]),rms_mm=error,counts=counts)


def project(data,axis):
    require(len(data['banks'])==2 and 0.<axis['gradient']<.01 and axis['slope']>0.
            and 0.<=axis['rms_mm']<=.45 and 100.<axis['origin_mm']<170.)
    require(abs(data['z_mm']-axis['origin_mm'])<1. and abs(data['angle']-axis['angle'])<.01
            and math.hypot(data['x']-axis['x'],data['y']-axis['y'])<1.)
    banks = []
    for b in data['banks']:
        require(b['margin_mm']>2. and b['face']>=10 and b['wall']>=5 and b['background']>=6
                and abs(b['offset_mm'])<=.45 and 5.<b['lip_px']<32.)
        value = axis['slope']*projected(b['lip_px']+.5,axis['gradient'])+axis['intercept']
        require(1.<value<13.5 and abs(value-b['length_mm'])<=1.)
        banks.append(dict(b,raw_length_mm=b['length_mm'],length_mm=value))
    return dict(data,banks=banks)


def measurement(obs,axis):
    require(obs['bound'] is True and obs['surface'] in ('CONTINUOUS','GAP')
            and curve.classify(obs['measurement'])==obs['surface'])
    return dict(obs,measurement=project(obs['measurement'],axis))


def progress(first,now,axis):
    return curve.progress(measurement(first,axis),measurement(now,axis))
