"""Independent optical warnings and a shadow recovery check. No actuator or task state."""
from math import isfinite

import phase4_direction_pair_reader as signed
from phase4_global_uncertainty import SOURCES,PRIMARY

UNKNOWN = 'unknown'
LABELS = ('would_pull','in_band','overstretch_veto',UNKNOWN)


def require(condition):
    if not condition:
        raise ValueError('unbound bilateral evidence')


def measure(channels):
    require(list(channels)==list(SOURCES))
    values = {}
    for name,v in channels.items():
        a,b = v['sides']
        require(all(x is None or type(x) in (int,float) and isfinite(x) for x in (a,b,v['mm'])))
        value = None if a is None or b is None else a+b
        require(value==v['mm'])
        values[name] = value
    return values


def evidence(rows,radii,limits):
    history = []
    predictions = []
    reference = None
    for r in rows:
        require(all(r[k] in LABELS for k in ('local','joint','spatial','transverse')))
        if r['pair'] is None:
            predictions.append(None)
            history.clear()
            continue
        images = r['pair']
        require(len(images)==len(set(images))==5 and [images[0],images[3]]==r['images'] and
                all(type(k) is str and len(k)==64 for k in images))
        if reference is None:
            reference = images[:3]
        require(reference==images[:3])
        values = measure(r['channels'])
        history.append((images[-2:],values))
        result = signed.causal(history,radii,limits)[-1]
        a,b = r['channels'][PRIMARY]['sides']
        # Relative to the parked frame. A warning is neither a force nor a slip measurement.
        warnings = [None if x is None else x<-.12 for x in (a,b)]
        dirs = dict(inward='would_pull',quiet='in_band')
        state = dirs.get(result['label'],UNKNOWN)
        local = r['local'] if r['local']==state else UNKNOWN
        joint = r['joint'] if r['joint']==r['transverse']==state else UNKNOWN
        strict = UNKNOWN
        if a is not None and b is not None and joint==r['spatial']:
            if (joint=='would_pull' and min(a,b)>.12 or
                    joint=='in_band' and max(abs(a),abs(b))<=.12):
                strict = joint
        # Also isolate a return after a previously supported, strictly larger inward observation.
        returning = len(history)>1 and signed.approaching(history[-2][1],values,radii)
        predictions.append(dict(warnings=warnings,full=state,recorded=local,paired=joint,
                                bilateral=strict,returning=strict if returning else UNKNOWN,
                                repeat=bool(result['repeat']),authority=False))
    return predictions
