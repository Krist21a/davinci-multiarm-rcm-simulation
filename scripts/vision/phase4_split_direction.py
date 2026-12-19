"""Fuse independently measured instrument directions, without authority to move either arm."""
import math

from phase4_left_motion import direction,UNKNOWN

PRIMARY = 'jaw_texture'
WIDTH = 'chord_jaw_bank'
STATES = ('would_pull','in_band','missing','dispersion','overstretch_veto')
SIDES = ('left','right')


def require(condition):
    if not condition:
        raise ValueError('invalid paired observations')


def delta(first,last):
    if not all(type(x) in (int,float) and math.isfinite(x) for x in (first,last)):
        return None
    return last-first


def estimate(wide,a,b):
    """Each wide displacement is from the corresponding image pair, not a difference of fits."""
    jaw = delta(a,b)
    left,right = [delta(0.,wide[side]['texture']['mm']) for side in SIDES]
    return dict(split=[direction(jaw),direction(right)],wide=[direction(left),direction(right)],
                split_mm=[jaw,right],wide_mm=[left,right])


def suggestion(states,bank,original):
    """A displacement is insufficient to infer a width deficit. Both are required even for a preview."""
    require(len(states)==2 and all(x in ('quiet','inward','outward',UNKNOWN) for x in states)
            and bank in STATES and original in STATES)
    active = [s for s,state in zip(SIDES,states,strict=True) if state=='inward']
    candidate = active if bank=='would_pull' and all(x in ('quiet','inward') for x in states) else []
    return dict(candidate=candidate,corroborated=candidate if original=='would_pull' else [],
                original=original,bank=bank,authority=False)


def assess(wide,hd,original):
    """Read the current prefix only. Inputs are optical receipts in chronological order."""
    n = len(hd)
    require(2<=n<=4 and len(wide['images'])==n+1)
    wi = [v['digest'] for v in wide['images']]
    hi = [v['digest'] for v in hd]
    require(len(set(wi+hi))==len(wi+hi) and all(type(x) is str and len(x)==64 for x in wi+hi))
    pairs = {(p['i'],p['j']):p['result'] for p in wide['pairs']}
    require(len(pairs)==len(wide['pairs']) and all(0<=a<b<=n for a,b in pairs)
            and (1,n) in pairs and (n-1,n) in pairs)
    def compare(i):
        return estimate(pairs[i,n],hd[i-1]['jaw'],hd[-1]['jaw'])
    fixed = compare(1)
    return dict(wide=wi,hd=hi,fixed=fixed,recent=compare(n-1),
                preview=suggestion(fixed['split'],hd[-1]['action'],original))


def sample(digest,step):
    return dict(digest=digest,jaw=step['jaw'],action=step['widths'][WIDTH]['action'])
