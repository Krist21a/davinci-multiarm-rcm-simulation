import numpy as np
from m5_v3_perception import WorkChart

ROWS=np.array([0.,2.,4.,6.,8.,10.]);
def make_chart(pairs, mm):
    a=np.asarray(pairs,dtype=float)
    if a.shape!=(6,2,3) or mm is None or not np.isfinite(mm) or not 0<=mm<=10: return None
    good=np.isfinite(a).all((1,2)) & (a[:,:,2]>0).all(1)
    if not (good[0] and good[-1] and good[-2]) or good.sum()<3:return None
    mid=a.mean(1);axis=mid[-1]-mid[0]; norm=np.linalg.norm(axis)
    if norm<1e-6:return None
    d=axis/norm
    if np.any(np.diff(mid[good]@d)<=0):return None
    def at(s):
        j=int(np.searchsorted(ROWS,s));
        if ROWS[j]==s:return a[j] if good[j] else None
        return None if not (good[j-1] and good[j]) else a[j-1]+(s-ROWS[j-1])/(ROWS[j]-ROWS[j-1])*(a[j]-a[j-1])
    pair=at(mm)
    if pair is None:return None
    chord=pair[1]-pair[0];opening=chord-(chord@d)*d;norm=np.linalg.norm(opening)
    if norm<1e-6:return None
    return WorkChart(int(np.floor(mm+.5)),pair.mean(0),d,opening/norm,at(9.).mean(0),mid[-1])
