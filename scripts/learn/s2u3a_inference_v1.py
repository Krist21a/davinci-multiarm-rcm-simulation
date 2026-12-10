"""Frozen optically driven readouts. No simulator, split, label or episode metadata argument."""
import numpy as np
import torch

from markerless_stage1_data import image_channels
from s2u3a_detector_world_b import native_crop,observations
import s2u3a_outboard_reader_v2 as outboard


def chw(rgb,z):
    return torch.from_numpy(image_channels(rgb,z))[None].cuda().contiguous(memory_format=torch.channels_last)


def timed_forward(net,args,events):
    if events is not None:
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);start.record()
    with torch.autocast('cuda',dtype=torch.bfloat16): y=net(*args)
    if events is not None:
        end.record();events.append((start,end))
    return y


def observe(net,rgb,z,intr,ref=None,events=None):
    sl,k=native_crop(intr);x=chw(rgb[sl],z[sl]);K=torch.from_numpy(k)[None].cuda()
    out=timed_forward(net,(x if ref is None else ref[0],x,K),events)
    if ref is None:
        ref=x,outboard.reference(out,z[sl],k)
        result=outboard.decide(ref[1][2],ref[1][2])
    else: result=outboard.measure(ref[1],out,z[sl],k)
    return ref,result


def detect(net,rgb,intr,z=None,events=None):
    sl,_=native_crop(intr)
    return observations(timed_forward(net,(chw(rgb[sl],None if z is None else z[sl]),),events))


def estimate_rgbd(net,reader,packet,events=None):
    rgb,z,intr=packet;_,k=native_crop(intr)
    return reader.estimate(detect(net,rgb,intr,z,events),k,intr[3],rgbd=packet)


def estimate_fk(net,reader,packet,sigma,events=None):
    rgb,intr,prior=packet;_,k=native_crop(intr)
    obs=detect(net,rgb,intr,events=events)
    if sigma is None: return dict(accepted=False,reason='no_frozen_optical_sigma')
    return reader.estimate(obs,k,intr[3],prior=prior,sigma=sigma)
