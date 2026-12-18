"""Fourth closed tip. Current shutter only. No authority or access to the machine state."""
import numpy as np

from phase4_relative_cues import window,planar,profile,require,occlusion,lift


def information(ids,projection,face_sigma):
    """Repeated addresses on the rotated sensor grid carry the same noise."""
    require(ids.ndim==1 and len(ids)>=24 and ids.dtype.kind in 'iu'
            and .5<projection<1.5 and 0.<face_sigma<.4)
    counts = np.unique(ids,return_counts=True)[1].astype(float)
    effective = float(counts.sum()**2/(counts@counts))
    # Existing independent 0.5 mm depth perturbation per native ray.
    sigma = .5*projection/np.sqrt(effective)
    gain = sigma**2/(sigma**2+face_sigma**2)
    return dict(rays=len(ids),unique=len(counts),effective=effective,wall_sigma_mm=float(sigma),
                face_sigma_mm=face_sigma,gain=float(gain),sigma_mm=float(sigma*np.sqrt(1.-gain)))


def measure(inputs,chart,face,profile_bias):
    require(len(inputs)==3 and all(not a.flags.writeable for a in inputs)
            and chart['state']=='near' and np.isfinite(profile_bias))
    rgb,z,valid = (window.Window(x) for x in inputs)
    a = planar.datum(rgb,z,valid,36)
    u,v = np.asarray(chart['u']),np.asarray(chart['v'])
    # The original depth patch, including any repeated pixel addresses.
    across,d = np.meshgrid(np.arange(-55,56),np.arange(155,-1,-1))
    x,y = a.pixels(across,d)
    colors = rgb[y,x]
    near = 155-planar.face(colors).argmax(0)
    edge = float(np.median(near[abs(across[0]-2)<8]))
    span = 2.*chart['half_mm']*a.scale
    require(abs(span*2.-round(span*2.))<1.e-7 and 8.-1.e-7<=span<=18.+1.e-7)
    span = .5*round(span*2.)
    mask = (d>edge-1)&(d<edge+span+2)&(abs(across-2)<9)&planar.wall(colors)
    good = mask&valid[y,x]&np.isfinite(z[y,x])
    require(good.sum()>=24 and good.sum()>=.85*mask.sum())
    xx,yy = x[good],y[good]
    c,s = np.cos(a.angle),np.sin(a.angle)
    h = edge+.5*span
    ray = np.array(lift(a.x+2.*c+s*h,a.y+2.*s-c*h,1.))
    raw,tip = np.asarray(face['raw_m']),np.asarray(chart['tip_m'])
    require(np.linalg.norm(ray*z[yy,xx].mean(dtype=float)-chart['front_m'])<1.e-10 and
            np.linalg.norm(raw-chart['correction_m']-chart['front_m'])<1.e-10 and
            np.linalg.norm(tip-face['tip_m'])<1.e-10)
    result = information(yy*1920+xx,float(ray@v),face['sigma_mm'])
    delta = float(face['delta_mm'])
    require(abs(delta)<=.40)
    result.update(correction_mm=result['gain']*delta,
                  residual=float(delta/np.hypot(face['sigma_mm'],result['wall_sigma_mm'])),
                  pivot=occlusion(rgb,z,valid,tip,u,v))
    # Disjoint metal pixels in rows 24-38. They never establish the working tip by themselves.
    try:
        point,n = profile(rgb,z,valid,a)
        gap = float(1000.*((np.array(face['neutral_m'])-point)@v)-profile_bias)
        require(n>=2*7*15 and np.isfinite(gap))
        result.update(profile=dict(samples=n,gap_mm=gap,
            tip_offset_mm=float(1000.*((np.array(face['front_m'])-tip)@v)-gap)))
    except (ValueError,IndexError,np.linalg.LinAlgError):
        result.update(profile=None)
    return result
