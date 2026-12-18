"""Local length scale at the same two observed slit banks. Never infer a cut count."""
import numpy as np

from phase4_bank_frontier import locate,require


def extent(banks,gradient):
    require(len(banks)==2 and 0.<gradient<.01 and all(5.<b['lip_px']<32. and b['face']>=10
            and b['wall']>=5 and b['background']>=6 and b['margin_mm']>2.
            and 2.<b['rim_px']-b['lip_px']<6. for b in banks))
    height = np.asarray([b['lip_px']+.5 for b in banks])
    require(np.ptp(height)<=2.)
    return height/(1.+gradient*height)


def length(x,model):
    a,b = model
    require(.1<a<.9 and np.isfinite(b))
    return a*x+b


def measure(banks,cal):
    h = extent(banks,cal['gradient'])
    scale,offset = cal['line']
    require(.8<=scale<=1.2 and np.isfinite(offset))
    def progress(model):
        remaining = length(h,model)
        require(np.ptp(remaining)<=.45 and min(remaining)>0. and max(remaining)<13.)
        return (13.-remaining)*scale+offset
    station = progress(cal['fit'])
    folds = [progress(x) for x in cal['folds']]
    require(len(folds)==4 and np.isfinite(folds).all())
    return dict(mm=float(station.mean()),banks_mm=station.tolist(),
                fold_mm=[float(y.mean()) for y in folds],
                spread_mm=float(np.max(abs(np.mean(folds,axis=1)-station.mean()))))


def read_frame(rgb,z,models):
    front = locate(rgb,z)
    return dict(front=front,values={m:measure(front['banks'],cal) for m,cal in models.items()})
