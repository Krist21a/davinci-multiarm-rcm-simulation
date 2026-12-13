"""Narrow stock ECM experiment. Pure observations, no commands or Q certificates."""
from hashlib import sha256
import math

import numpy as np

import phase4_plain_read as wall
import phase4_span as chord

NAMES = ('current','previous_current')
SHAPE = (1920,2560)
UNKNOWN = {'decision':'UNKNOWN','head':'unknown','candidate':False}


def fingerprint(inputs):
    digest = sha256()
    for x in inputs:
        digest.update(memoryview(x).cast('B'))
    return digest.hexdigest()


def contour(rgb,depth,valid,p):
    """Subdivide the observed physical lip. No verdict or prefix in features."""
    axis = wall.Datum(*(p[k] for k in ('x','y','angle','scale','depth')))
    u,d = np.meshgrid(np.arange(-22,10),np.arange(360,-1,-1))
    x,y = axis.pixels(u,d)
    wall.require(x.min()>=0 and x.max()<2560 and y.min()>=0 and y.max()<1920)
    colors = rgb[y,x]
    skin = wall.face(colors)
    rim = wall.wall(colors)
    top = 360-(skin|rim).argmax(0)
    bottom = 360-skin.argmax(0)
    zone = (d<top-2)&(d>bottom+2)&rim
    good = zone&valid[y,x]&np.isfinite(depth[y,x])
    wall.require(np.count_nonzero(good)>=480 and good.sum()>=.85*zone.sum() and
                 np.count_nonzero(good.any(0))>=27)
    z = depth[y[good],x[good]]
    wall.require(.1<np.median(z)<.17 and np.std(z)<.0015)
    # Local contour relative to this exposure. Reject outliers from columns
    # outside the slit rather than moving a missing pixel to the lip.
    heights = []
    for line in (top,bottom):
        med = np.median(line)
        sections = line.reshape(8,4)
        heights.extend(np.clip(np.median(sections,axis=1)-med,-6,6).tolist())
    return heights


def descriptor(current,previous,name):
    if name not in NAMES or current is None:
        return None
    a = np.asarray(current,dtype=float)
    if a.shape!=(16,) or not np.isfinite(a).all():
        return None
    if name=='current':
        return a
    before = descriptor(previous,None,'current')
    return None if before is None else np.concatenate((a,before,a-before))


def probability(model,x):
    if x is None:
        return None
    w = np.array(model['w'],dtype=float)
    wall.require(w.shape==x.shape and np.isfinite(w).all())
    logit = float(x@w+model['b'])
    wall.require(math.isfinite(logit))
    return 1./(1.+math.exp(-max(-40.,min(40.,logit))))


def interval(raw,fit,limits):
    """Return calibrated bounds only within observed stock ranges."""
    if raw is None or not 1.5<=raw<=10.4:
        return None
    scale,bias = fit
    estimate = scale*raw+bias
    radius = limits['distal' if raw>=8 else 'approach']
    if not (math.isfinite(estimate) and 0<radius<1. and .8<=scale<=1.2):
        return None
    return [estimate-radius,estimate+radius]


def decide(item,model):
    # No motion API. The two sensors share a shutter. Neither can overrule
    # the other, and no classifier alone can turn a refusal into a target.
    ans = dict(UNKNOWN)
    if not item['bound']:
        return ans
    if item['initial']:
        return dict(ans,decision='UNCUT')
    if model is None:
        return ans
    name = model['variant']
    prob = item['probabilities'][name]
    threshold = model['cutoff']
    if prob is not None and 0<=prob<=1 and 0<threshold<1:
        ans.update(head='partial' if prob>=threshold else 'clean')
    bounds = interval(item['mm'],model['line'],model['limits'])
    if bounds is None:
        return ans
    ans['bounds_mm'] = bounds
    lo,hi = bounds
    prefix = item['prefix']
    banks = item.get('banks_mm')
    if not banks or len(banks)!=2 or not all(math.isfinite(x) for x in banks):
        return ans
    if abs(sum(banks)*.5-item['mm'])>1e-8 or abs(banks[0]-banks[1])>.45:
        return ans
    a,b = model['line']
    measured = [a*x+b for x in banks]
    if item['wall']!='FULL' or not lo<=hi:
        return ans
    if prefix in (3,5,7) and hi<9. and max(measured)<9. and lo-.5<=prefix<=hi+.5 and ans['head']!='unknown':
        return dict(ans,decision='BELOW')
    if (prefix==9 and ans['head']=='clean' and 8.5<lo<=hi<10.5 and hi-lo<=.50
            and lo<=9.<=hi and item['previous_supported'] and all(8.5<x<10.5 for x in measured)):
        return dict(ans,decision='TARGET_CANDIDATE',candidate=True)
    return ans


class Observer:
    def __init__(self,models=None,selection=None):
        self.models = models or {}
        self.selection = selection
        self.reset()

    def reset(self):
        self.anchor = self.scale = self.previous = self.prior_prefix = None
        self.failed = False
        self.seen = set()

    def observe(self,inputs):
        rgb,depth,valid = inputs
        wall.require(rgb.shape==(*SHAPE,3) and depth.shape==valid.shape==SHAPE
                     and rgb.dtype==np.uint8 and depth.dtype==np.float32 and valid.dtype==bool
                     and all(x.flags.c_contiguous for x in inputs))
        digest = fingerprint(inputs)
        initial = not self.seen
        item = dict(initial=initial,bound=False,digest=digest,features=None,wall='UNKNOWN',prefix=None,
                    previous_supported=self.previous is not None and self.prior_prefix in (3,5,7),mm=None,
                    probabilities={n:None for n in NAMES},**UNKNOWN)
        if self.failed or digest in self.seen:
            self.failed = True
            return item
        self.seen.add(digest)
        try:
            wall.require(np.isfinite(depth).all() and np.array_equal(depth>0,valid)
                         and depth.min()>=0 and depth.max()<=.30)
            w = wall.read(rgb,depth,valid,self.anchor)
            s = chord.observe(rgb,depth,valid,self.scale)
            item.update(wall=w['verdict'],prefix=w['prefix'],mm=s.get('progress_mm'),
                        banks_mm=s.get('bank_estimates_mm'))
            if initial:
                wall.require(w['verdict']=='UNCUT' and s['status']=='BASELINE')
                self.previous = item['features'] = contour(rgb,depth,valid,w['evidence'])
                self.anchor,self.scale = w,s
            else:
                wall.require(self.anchor is not None and s['status']=='OBSERVED'
                             and 'evidence' in w and w['verdict']!='UNCUT')
                current = contour(rgb,depth,valid,w['evidence'])
                item['features'] = current
                for name,model in self.models.items():
                    vector = descriptor(current,self.previous,name)
                    item['probabilities'][name] = probability(model,vector)
            item['bound'] = True
            item.update(decide(item,self.selection))
            if not initial:
                if w['verdict']=='FULL' and w['prefix'] in (3,5,7):
                    self.previous = current
                    self.prior_prefix = w['prefix']
                else:
                    self.previous = None
                if w['verdict']!='FULL' or self.selection is not None and item['decision']!='BELOW':
                    self.failed = True
        except (wall.Unreadable,KeyError,TypeError,np.linalg.LinAlgError):
            self.failed = True
            item.update(UNKNOWN,bound=False)
        return item
