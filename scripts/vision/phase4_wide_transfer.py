"""An optical cross-calibration, used for passive measurement only. The current image is wide."""
import math

import numpy as np

from phase4_wide_scale import projected,curve,require,Unreadable


def features(bank,gradient):
    # Fixed angular height, local recess from the outer edges and direct noisy chord.
    return [1.,projected(bank['lip_px']+.5,gradient),bank['gap_px'],bank['length_mm']]


def calibration(pairs,station):
    require(len(pairs)==4 and all(len(row)==5 for row in pairs))
    X,y,groups = [],[],[]
    counts = []
    for i,row in enumerate(pairs):
        n = 0
        for sample in row:
            if sample['wide']['surface']=='UNKNOWN' or sample['narrow_mm'] is None:
                continue
            require(sample['wide']['surface'] in ('CONTINUOUS','GAP'))
            banks = sample['wide']['measurement']['banks']
            require(len(banks)==len(sample['narrow_mm'])==2)
            for b,target in zip(banks,sample['narrow_mm'],strict=True):
                X.append(features(b,station['gradient']))
                y.append(target)
                groups.append(i)
            n += 1
        counts.append(n)
    require(min(counts)>=4)
    X,y,groups = np.array(X),np.array(y),np.array(groups)
    require(np.isfinite(X).all() and np.isfinite(y).all() and min(y)>1. and max(y)<13.5)
    def regress(fit,test):
        values,_,rank,_ = np.linalg.lstsq(X[fit],y[fit],rcond=None)
        require(rank==4)
        return values,float(np.sqrt(np.mean((X[test]@values-y[test])**2)))
    left_out = [regress(groups!=i,groups==i)[1] for i in range(4)]
    coefficients,error = regress(groups>=0,groups>=0)
    return dict(station,coefficients=coefficients.tolist(),rms_mm=error,held_pilot_rms_mm=left_out,
                counts=counts,usable=max(error,*left_out)<=.45)


def project(data,axis):
    require(axis['usable'] is True and len(axis['held_pilot_rms_mm'])==4
            and all(0.<=v<=.45 for v in (axis['rms_mm'],*axis['held_pilot_rms_mm']))
            and len(data['banks'])==2 and 0.<axis['gradient']<.01 and 100.<axis['origin_mm']<170.)
    require(abs(data['z_mm']-axis['origin_mm'])<1. and abs(data['angle']-axis['angle'])<.01
            and math.hypot(data['x']-axis['x'],data['y']-axis['y'])<1.)
    banks = []
    for b in data['banks']:
        require(b['margin_mm']>2. and b['face']>=10 and b['wall']>=5 and b['background']>=6
                and abs(b['offset_mm'])<=.45 and 5.<b['lip_px']<32.)
        value = float(np.dot(axis['coefficients'],features(b,axis['gradient'])))
        require(1.<value<13.5 and abs(value-b['length_mm'])<=1.)
        banks.append(dict(b,raw_length_mm=b['length_mm'],length_mm=value))
    return dict(data,banks=banks)


def measurement(obs,axis):
    require(obs['bound'] is True and obs['surface'] in ('CONTINUOUS','GAP')
            and curve.classify(obs['measurement'])==obs['surface'])
    return dict(obs,measurement=project(obs['measurement'],axis))


def progress(first,now,axis):
    return curve.progress(measurement(first,axis),measurement(now,axis))
