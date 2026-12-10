"""Native sensor packets only. No training labels, episode metadata, or simulator interface."""
import numpy as np

from render_twin_unprinted import make_stream_rgbd


def read_stream(a,view,kind,*,sigma=None,seed=None):
    if view not in ('main','hd'): raise ValueError(view)
    p='' if view=='main' else 'hd_'
    rgb,intr=a[p+'rgb'],a[p+'intrinsics']
    if kind=='stream_rgbd' and sigma is not None and seed is not None:
        im,z,_=make_stream_rgbd(rgb,a[p+'depth'],intr,sigma,seed)
        return im,z,intr
    if kind=='stream_rgb_fk' and sigma is None and seed is None:
        R,t=a[p+'cam_R'],a[p+'cam_t']
        tcp=a['sensor_fk_tcp_M'].copy()
        tcp[:3,:3]=R.T@tcp[:3,:3];tcp[:3,3]=R.T@(tcp[:3,3]-t)
        return rgb,intr,(tcp,float(a['sensor_fk_jaw_rad']),R.T)
    raise ValueError('crossed streams or missing noise receipt')
