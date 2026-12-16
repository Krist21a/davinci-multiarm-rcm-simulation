"""Passive depth-checked angular metrology of a P1 aperture. No motion or endpoint API."""
import math

import numpy as np

from phase4_wide_scale import projected,curve,require,Unreadable


def heights(surface,gradient):
    banks = surface['measurement']['banks']
    require(surface['surface'] in ('CONTINUOUS','GAP') and len(banks)==2
            and curve.classify(surface['measurement'])==surface['surface'] and 0.<gradient<.01)
    heights = np.asarray([projected(b['lip_px']+.5,gradient) for b in banks])
    require(np.isfinite(heights).all() and np.all((5.<heights)&(heights<31.)))
    return heights


def fit(sequences,gradient):
    """Estimate a bounded monotone calibration from simultaneous ray measurements only."""
    from scipy.optimize import lsq_linear

    x,y,counts = [],[],[]
    for sequence in sequences:
        seen = 0
        for pair in sequence:
            wide,narrow = pair['wide'],pair['narrow_mm']
            if wide['surface']=='UNKNOWN' or narrow is None:
                continue
            require(len(narrow)==2 and all(1.<length<13.5 for length in narrow))
            x.extend(heights(wide,gradient))
            y.extend(narrow)
            seen += 1
        counts.append(seen)
    require(len(counts) in (3,4) and min(counts)>=4)
    x,y = np.asarray(x),np.asarray(y)
    lo,hi = float(np.min(x)),float(np.max(x))
    require(hi-lo>16.)
    # Integrated linear segments. The small roughness penalty acts on changes
    # of slope. Bounds exclude hard quantisation and arbitrary large jumps.
    knots = np.linspace(lo,hi,11)
    widths = np.diff(knots)
    design = np.clip(x[:,None]-knots[:-1],0.,widths)
    design = np.column_stack((np.ones(len(x)),design))
    smooth = np.column_stack((np.zeros(9),np.diff(np.eye(10),axis=0)))
    result = lsq_linear(np.vstack([design,.5*smooth]),np.r_[y,np.zeros(9)],
                        bounds=(np.r_[1.,np.full(10,.10)],np.r_[6.,np.full(10,.70)]))
    require(result.success and np.isfinite(result.x).all())
    values = np.r_[result.x[0],result.x[0]+np.cumsum(result.x[1:]*widths)]
    return dict(x=knots.tolist(),y=values.tolist(),counts=counts,gradient=gradient,
                rms_mm=float(np.sqrt(np.mean((design@result.x-y)**2))))


def lengths(surface,model):
    h = heights(surface,model['gradient'])
    x,y = np.asarray(model['x']),np.asarray(model['y'])
    require(x.shape==y.shape==(11,) and np.isfinite([x,y]).all() and np.all(np.diff(x)>0.)
            and np.all(np.diff(y)>=.099999*np.diff(x)) and np.all(np.diff(y)<=.700001*np.diff(x)))
    outside = h-np.clip(h,x[0],x[-1])
    require(max(abs(outside))<=3.)
    # Use the minimum allowed slope for at most three pixels of extrapolation.
    out = np.interp(h,x,y)+.10*outside
    require(all(1.<x<13.5 for x in out))
    return out


def center(raw,line):
    require(.8<=line[0]<=1.2 and 1.5<=raw<=10.4)
    return float(raw*line[0]+line[1])


def calibration(samples,gradient,selection):
    """Leave one whole pilot out. Distances are measured against the paired optical channel."""
    main = fit(samples,gradient)
    residuals = dict(approach=[],distal=[])
    folds = []
    for i,seq in enumerate(samples):
        model = fit(samples[:i]+samples[i+1:],gradient)
        errors = []
        require(seq[0]['wide']['surface']=='CONTINUOUS')
        initial = lengths(seq[0]['wide'],model)
        anchor = np.asarray(seq[0]['narrow_mm'])
        for pair in seq:
            wide,narrow = pair['wide'],pair['narrow_mm']
            if wide['surface']=='UNKNOWN' or narrow is None:
                continue
            est = lengths(wide,model)
            errors.extend(est-narrow)
            if wide['surface']=='GAP':
                raw = float(np.mean(13.*(1.-est/initial)))
                measured = float(np.mean(13.*(1.-np.asarray(narrow)/anchor)))
                err = abs(center(raw,selection['line'])-center(measured,selection['line']))
                residuals['distal' if raw>=8. else 'approach'].append(err)
        folds.append(float(np.sqrt(np.mean(np.square(errors)))))
    require(all(len(group)>=4 for group in residuals.values()))
    # Keep the entire frozen optical radius and add, not subtract, the
    # largest observed transfer discrepancy. No coverage claim on new stock.
    radii = {k:selection['limits'][k]+max(group) for k,group in residuals.items()}
    return dict(main,fold_rms_mm=folds,usable=max(main['rms_mm'],*folds)<=.45,
                line=selection['line'],errors_mm=residuals,radii_mm=radii)


def checked(surface,model,axis):
    require(model['usable'] is True and surface['bound'] is True and model['gradient']==axis['gradient'])
    data = surface['measurement']
    require(data is not None and abs(data['angle']-axis['angle'])<.01
            and abs(data['z_mm']-axis['origin_mm'])<1.
            and math.hypot(data['x']-axis['x'],data['y']-axis['y'])<1.)
    values = lengths(surface,model)
    banks = []
    for b,value in zip(data['banks'],values,strict=True):
        require(b['margin_mm']>2. and b['face']>=10 and b['wall']>=5 and b['background']>=6
                and abs(b['offset_mm'])<=.45 and 5.<b['lip_px']<32. and abs(value-b['length_mm'])<=1.)
        banks.append(dict(b,raw_length_mm=b['length_mm'],length_mm=float(value)))
    require(np.ptp(values)<=.45)
    if surface['surface']=='CONTINUOUS':
        require(np.all((10.5<values)&(values<12.)))
    return dict(surface,measurement=dict(data,banks=banks))


def measure(first,current,model,axis):
    """One calibrated interval for two live, distinct wide images. No target status."""
    require(first['digest']!=current['digest'])
    base,now = (checked(frame,model,axis) for frame in (first,current))
    banks = curve.progress(base,now)
    raw = sum(banks)*.5
    value = center(raw,model['line'])
    radius = model['radii_mm']['distal' if raw>=8. else 'approach']
    require(math.isfinite(radius) and radius>0.)
    return dict(raw_mm=raw,banks_mm=banks,mm=value,interval_mm=[value-radius,value+radius])
