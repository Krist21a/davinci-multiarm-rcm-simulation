"""Diagnostic camera-only cues for a closed blade and a visible slit in one native WORK image."""
import numpy as np

import phase4_visible_rim as rim
from phase4_curved_surface import planar,surface,window,require,lift

# Fixed tool dimensions in metres, in the existing tool frame. Never a live tool pose.
PIVOT = (0.00158540313,0.0000415088396,-0.0106022410)


def unit(x):
    require(np.isfinite(x).all() and np.linalg.norm(x)>1.e-9)
    return x/np.linalg.norm(x)


def occlusion(rgb,z,valid,tip,u,v):
    """Check depth at the predicted hinge neighbourhood. This cannot identify the pivot itself."""
    angle = .5*np.arctan2(PIVOT[0],-PIVOT[2])
    x = -np.cos(angle)*u-np.sin(angle)*v
    axis = np.cos(angle)*v-np.sin(angle)*u
    p = tip+np.column_stack((x,np.cross(axis,x),axis))@PIVOT
    require(.10<p[2]<.17)
    a,b = np.rint([959.5,719.5]-window.FOCAL*p[:2]/p[2]).astype(int)
    yy,xx = np.mgrid[b-3:b+4,a-3:a+4]
    values = z[yy,xx]
    ok = valid[yy,xx] & np.isfinite(values)
    if ok.sum()<40:
        return dict(state='missing')
    delta = float(1000.*(p[2]-np.median(values[ok])))
    return dict(state='foreground' if delta>1.5 else 'unresolved',difference_mm=delta)


def profile(rgb,z,valid,a):
    """Sample both sides of the visible curve above the original distal 23 rows."""
    x0,y0 = round(a.x)-65,round(a.y)-320
    r,g,b = rgb[y0:y0+485,x0:x0+300].astype(np.int16).transpose(2,0,1)
    y,x = np.where((b>r+5)&(g>r-5)&(b>g+4)&(g>42)&(g<245))
    require(len(y)>1500)
    dy = y.max()-y
    centre = np.median(x[dy<6])
    keep = (dy>=24)&(dy<39)&(abs(x-centre)<48)
    rows = dy[keep]-24
    xx,yy = x[keep]+x0,y[keep]+y0
    require(len(rows)>300)
    left,right = np.full(15,1920),np.full(15,-1)
    np.minimum.at(left,rows,xx)
    np.maximum.at(right,rows,xx)
    width = right-left+1
    require(min(width)>=22 and max(width)<=65 and max(abs(np.diff(width)))<=5)
    # The two blades can have a visible seam. Fit only the two observed flanks.
    depth = z[yy,xx]
    ok = np.zeros(len(rows),dtype=bool)
    for delta in (xx-left[rows],right[rows]-xx):
        good = (delta>=2)&(delta<=10)&valid[yy,xx]&np.isfinite(depth)
        require(np.bincount(rows[good],minlength=15).min()>=7 and good.sum()>=.90*9*15)
        ok |= good
    depths = depth[ok].astype(float)
    require(depths.min()>.10 and depths.max()<.17 and np.std(depths)<.0015)
    # The two edge midpoints and the depth band only locate a visible metal patch.
    # Its offset from the working tip is fitted from disjoint calibration trajectories.
    return np.array(lift(.5*(left+right).mean(),y0+y.max()-31.,depths.mean())),int(ok.sum())


def observe(inputs,constants):
    require(len(inputs)==3 and all(not x.flags.writeable for x in inputs))
    arrays = tuple(window.Window(x) for x in inputs)
    item = rim.observe(inputs,constants)
    chart,mark = item['chart'],item['landmark']
    require(item['jaw']=='closed' and chart and chart['state']=='near' and mark and
            mark['prefix'] in (5,7) and not mark['cross_checked'])
    tip = np.array(chart['tip_m'])
    u,v = np.array(chart['u']),np.array(chart['v'])
    wall = np.add(chart['front_m'],chart['correction_m'])
    a = planar.datum(*arrays,36)
    patch,info = surface(*arrays,a)
    metal,samples = profile(*arrays,a)
    mid = patch+.001*chart['half_mm']*np.cross(u,v)
    disagreement = float(1000.*np.linalg.norm(mid-wall))
    require(np.isfinite(disagreement))
    # Both endpoints are now on the visible face. No half-rim adjustment on the chord.
    back = np.array(lift(a.x+2*np.cos(a.angle),a.y+2*np.sin(a.angle),a.depth))
    ray = back-patch
    heading = unit(ray-(ray@u)*u)
    require(heading@v>0. and .0025<ray@heading<.0125)
    ranges = [float(1000.*(delta@v)) for delta in (wall-tip,mid-tip,mid-metal)]
    return dict(prefix=mark['prefix'],v=v.tolist(),direction=heading.tolist(),ranges=ranges,
                disagreement_mm=disagreement,consistent=disagreement<=.40,
                hinge=occlusion(*arrays,tip,u,v),sigma_mm=info['sigma_mm'],samples=samples,
                rays=info['rays'],tip=tip.tolist(),wall=wall.tolist())


def fit(residuals):
    """Estimate correlated errors on separate calibration shots, with one covariance per application."""
    r = np.array(residuals,dtype=float)
    require(r.ndim==2 and r.shape[1]==3 and len(r)>=12 and np.isfinite(r).all())
    cov = np.cov(r.T)
    require(np.all(np.diag(cov)>0.))
    # Shrink a noisy sample covariance toward its diagonal, retaining cross-cue dependence.
    cov = .8*cov+.2*np.diag(np.diag(cov))
    return dict(offset_mm=r.mean(0).tolist(),cov_mm2=cov.tolist(),count=len(r))


def combine(obs,calibration,count):
    require(count in (2,3) and obs['consistent'] and 0.<=obs['disagreement_mm']<=.40)
    values = np.array(obs['ranges'])-np.array(calibration['offset_mm'])
    cov = np.array(calibration['cov_mm2'])[:count,:count].copy()
    require(values.shape==(3,) and np.isfinite(values).all() and np.isfinite(cov).all()
            and cov.shape==(count,count) and np.allclose(cov,cov.T)
            and np.linalg.eigvalsh(cov).min()>0 and 0.<=obs['sigma_mm']<.4)
    s = np.ones(count)
    common = s.copy()
    common[0] = 0.
    cov += obs['sigma_mm']**2*np.outer(common,common)
    # Minimum variance among convex combinations. Solve each nonempty face of the simplex.
    candidates = []
    for bits in range(1,2**count):
        take = [i for i in range(count) if bits & (1<<i)]
        w = np.zeros(count)
        w[take] = np.linalg.solve(cov[np.ix_(take,take)],s[take])
        w /= w.sum()
        if min(w)>=0.:
            candidates.append((float(w@cov@w),w))
    var,w = min(candidates,key=lambda pair:pair[0])
    gap = float(w@values[:count])
    residual = values[:count]-gap
    nis = float(residual@np.linalg.solve(cov,residual))
    return dict(mm=gap,weights=w.tolist(),sigma_mm=float(np.sqrt(var)),nis=nis)
