"""Counterfactual recovery distances from two visual estimates only. No motion interface."""
from math import isfinite

from phase4_uneven_reader import side,require

MODES = ('equal','reserve','independent')


def forecast(pair):
    if pair is None or pair['side'] not in ('left','right') or not pair['stable']:
        return None
    require(pair['authority'] is False and len(pair['views'])==2)
    a,b = pair['views']
    for x in (a,b):
        require(len(x['estimate'])==2 and len(x['offsets'])==2 and
                all(isfinite(v) and v>.12 for v in x['estimate']) and
                all(isfinite(z) and side(z)==pair['side']==x['side'] for z in x['offsets']) and
                x['estimate'][0]-x['estimate'][1]==x['offsets'][0])
    require(all(abs(x-y)<=.01 for x,y in zip(a['estimate'],b['estimate'],strict=True)))
    # One common prescription for all slots. Use neither the assigned amplitude nor the direction label
    # to choose a preset path. Limit each measurement separately to the existing travel budget.
    mm = [min(1.5,(x+y)/2.) for x,y in zip(a['estimate'],b['estimate'],strict=True)]
    if min(mm)*.2<=.11 or side(mm[0]-mm[1])!=pair['side']:
        return None
    mean = sum(mm)/2.
    moves = dict(equal=[mean-.05,mean-.05],reserve=[mean,mean-.10],independent=[mm[0],mm[1]-.10])
    require(all(abs(sum(v)-sum(mm)+.10)<1.e-12 and min(v)>0. and max(v)<=1.5 for v in moves.values()))
    return dict(mm=mm,moves=moves,authority=False)
