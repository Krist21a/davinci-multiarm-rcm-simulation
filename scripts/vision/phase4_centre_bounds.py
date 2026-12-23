"""Compare two displacement fields from visible instrument motion after the second cut.
No estimate can certify tissue support, issue a command or measure physical slip.
"""
from math import isfinite

from phase4_transverse_observer import action,require

MODES = ('separate','uniform','centre','both')
PULL,NORMAL,UNKNOWN = 'would_pull','in_band','unresolved'


def changes(a,b):
    """Four nominal measurement stations on a 21-pitch strip.
    At 13 pitches, the inner point is 2.5 pitches past the midline.
    The fixed-centre field is linear on either side. The uniform field
    allows the midline to move by half the difference between the jaws.
    """
    require(all(type(v) in (float,int) and isfinite(v) for v in (a,b)))
    total = a+b
    separate = (a,b,total)
    uniform = (13./21.*total,13./21.*total,total)
    centre = (a+5./21.*b,b+5./21.*a,total)
    return separate,uniform,centre


def predict(left,right):
    votes = dict.fromkeys(MODES,UNKNOWN)
    out = dict(votes=votes,ranges=None,authority=False)
    if left is None or right is None:
        return out
    require(len(left)==2 and len(right)==4 and all(type(v) in (float,int) and isfinite(v)
            for v in (*left,*right)) and max(left)-min(left)<=.05 and max(right)-min(right)<=.05)
    samples = [changes(a,b) for a in left for b in right]
    fields = list(zip(*samples,strict=True))
    fields.append(fields[1]+fields[2])
    out['ranges'] = {}
    for m,rows in zip(MODES,fields,strict=True):
        ranges = [[min(col),max(col)] for col in zip(*rows,strict=True)]
        out['ranges'][m] = ranges
        labels = {action(x) for p in ranges for x in p}
        if labels=={PULL} and min(*left,*right)>0.:
            votes[m] = PULL
        elif labels=={NORMAL} and (m!='both' or votes['separate']==NORMAL):
            votes[m] = NORMAL
    return out
