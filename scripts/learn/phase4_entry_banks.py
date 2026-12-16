"""Read-only decomposition of the original uncut bank check, on native RGB and noisy depth."""
import numpy as np

import phase4_wide_landmarks as baseline


def capture(reader,decoded,depth,k,observe,witness,first):
    if not first:
        return None
    geo,loc = observe(reader.read_geometry,decoded,depth,k,work=False,prior=None)
    where = witness(loc)
    xy,vis,_,_,off,mask,_,_ = decoded
    banks = xy[3:].reshape(6,2,2)
    paired = reader.geometry.optical.paired_banks(mask,banks,loc['r'])
    samples = []
    for station in range(3):
        row = []
        for side in range(2):
            p = banks[station,side]
            y,x = np.nonzero(mask==2+side)
            nearest = np.hypot(x-p[0],y-p[1])
            d = float(nearest.min()) if len(nearest) else None
            cycle = float(loc['cycle'][station,side])
            row.append(dict(xy=(p+off+[384,224]).tolist(),visible=bool(vis[3+station*2+side]),
                            cycle=cycle if np.isfinite(cycle) else None,nearest=d,
                            mask=bool(reader.geometry.optical.old.near_mask(mask==2+side,p,loc['r'])),
                            lifted=bool(np.isfinite(loc['lifted'][station,side]).all())))
        assert bool(paired[station]) == all(v['mask'] for v in row)
        samples.append(dict(sides=row,valid=bool(loc['valid'][station])))
    return dict(reason=geo['reason'],intact=bool(geo['uncut']),witness=where,stations=samples)


if __name__=='__main__':
    baseline.record = capture
    baseline.worker()
