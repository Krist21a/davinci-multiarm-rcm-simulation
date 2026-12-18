"""Direct optical displacement from two independently normalized local edge fields."""
import numpy as np
from scipy.signal import fftconvolve

import phase4_surface_transport as local

S = local.SEARCH


def similarity(first,second):
    """Return a complete response surface or abstain for missing texture."""
    if first is None or second is None:
        return None
    window = first[:,S:-S,S:-S]
    energy = np.sum(window**2)
    if energy<=1.e-8:
        return None
    cross = fftconvolve(second,window[:,::-1,::-1],mode='valid',axes=(1,2)).sum(0)
    norm = fftconvolve((second*second).sum(0),np.ones(window.shape[1:]),mode='valid')
    return np.divide(cross,np.sqrt(energy*np.maximum(0.,norm)),out=np.full_like(norm,-np.inf),
                     where=norm>1.e-8)


def peak(stock,jaw):
    """Track a shared location. Report whether each cue favors it over zero independently."""
    if stock is None or jaw is None:
        return None
    joint = (stock+jaw)*.5
    y,x = np.unravel_index(joint.argmax(),joint.shape)
    if (min(x,y,2*S-x,2*S-y)==0 or not np.isfinite(joint[S,S]) or
            not np.isfinite(joint[y,x]) or min(stock[y,x],jaw[y,x])<=0.):
        return None
    yy,xx = np.indices(joint.shape)
    rival = joint[(xx-x)**2+(yy-y)**2>25].max()
    if not np.isfinite(rival) or joint[y,x]-rival<1.e-8:
        return None
    info = dict(uv=[int(x-S),int(y-S)],score=float(joint[y,x]),gap=float(joint[y,x]-rival))
    for name,field in (('stock',stock),('jaw',jaw)):
        j,i = np.unravel_index(field.argmax(),field.shape)
        info[name] = dict(best=[int(i-S),int(j-S)],zero=float(field[S,S]),chosen=float(field[y,x]))
    return info


def match(a,b,point):
    maps = []
    for first,second,kind in zip(a,b,('stock','jaw'),strict=True):
        maps.append(similarity(local.features(first,point,kind),local.features(second,point,kind)))
    return peak(*maps)


def witness(result,scale):
    if np.linalg.norm(result['uv'])<=1.5*scale:
        return all(np.linalg.norm(result[key]['best'])<=1.5*scale for key in ('stock','jaw'))
    return all(result[key]['chosen']>result[key]['zero'] for key in ('stock','jaw'))


def track(a,b,point,scale):
    fwd = match(a,b,point)
    if fwd is None:
        return None
    reverse = match(b,a,point+np.asarray(fwd['uv']))
    if reverse is None:
        return None
    cycle = float(np.linalg.norm(np.add(fwd['uv'],reverse['uv']))/scale)
    return dict(forward=fwd,backward=reverse,cycle_hd=cycle,paired=cycle<=1.5,
                supported=bool(witness(fwd,scale) and witness(reverse,scale)))


def observe(reference,current,anchor,inner,k,scale):
    """Only stock supplies the depth plane. Separate input pairs allow channel-swap controls."""
    xyz = np.asarray(anchor,float)
    start,transported = np.zeros_like(xyz),np.zeros_like(xyz)
    start[:,2],transported[:,2] = xyz[:,2],inner
    support = np.zeros(4,bool)
    logs = {}
    for i in np.flatnonzero(xyz[:,0,2]>0.):
        origin = local.rays(xyz[i:i+1,0],k)[0]
        event = track(reference,current,origin,scale)
        logs[str(i+4)] = event
        if event is None or not event['paired']:
            continue
        q = origin+np.asarray(event['forward']['uv'])
        a,b = local.lift(reference[0],origin,k),local.lift(current[0],q,k)
        if a is None or b is None:
            continue
        start[i,0],transported[i,0] = a,b
        support[i] = event['supported']
    checked = transported.copy()
    checked[~support,0] = 0.
    return dict(reference=start.tolist(),fused=transported.tolist(),checked=checked.tolist(),logs=logs)
