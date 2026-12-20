"""One current set of optical chords, compared to an immutable set of earlier observations."""
import numpy as np

from phase4_stationary_rays import require

LOADED = 'arrival'
BEFORE_CUT = 'third_arrival'
NEAR = 'fourth_near'
CONFIRM = 'fourth_confirm'
BASES = (LOADED,BEFORE_CUT,'third_post','third_park',NEAR,CONFIRM)


def history(widths,rows):
    """Use identical physical rows, excluding the pre-cut approach only from the extra row test."""
    require(len(widths)>=2 and list(widths)[0]==LOADED and len(rows)>=3 and
            sorted(set(rows))==rows and set(rows)<=set(range(4,8)))
    values = {}
    current = widths[LOADED]['cur_mm']
    for k,s in widths.items():
        require(s['rows']==rows and s['pair']==[1,14] and s['cur_mm']==current and
                s['action']=='in_band' and s['usable'])
        values[k] = s['ref_mm']
    data = np.asarray([*values.values(),current],float)
    require(data.shape==(len(widths)+1,len(rows)) and np.isfinite(data).all() and
            np.all((data>=8.)&(data<=18.)))
    return dict(values,now=current)


def screen(series):
    """Retain medians on all baselines. Limit each row's total range, without rolling the origin."""
    keys = list(series)
    require(keys[0]==LOADED and keys[-1]=='now' and len(keys)>=3)
    data = np.asarray(list(series.values()),float)
    require(data.ndim==2 and data.shape[1] in (3,4) and np.isfinite(data).all())
    diff = data[:-1]-data[-1]
    med = np.median(diff,axis=1)
    mad = np.median(abs(diff-med[:,None]),axis=1)
    valid = (abs(med)<=.12)&(mad<=.15)
    ranges = np.ptp(data[[k!=BEFORE_CUT for k in keys]],axis=0)
    return dict(recent=bool(valid[-1]),medians=bool(valid.all()),ranges_mm=ranges.tolist(),
                accepted=bool(valid.all() and (ranges<=.12).all() and (data>=8.).all() and (data<=18.).all()))


def evaluate(test):
    if not test['accepted']:
        return None
    return screen(history(test['widths'],test['rows']))
