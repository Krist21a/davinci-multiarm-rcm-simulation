"""A markerless image-only localizer for the four inner stations on the plain P1 surface."""
from base64 import b64decode
from hashlib import sha256
import json
import zlib

import numpy as np
from scipy.fft import irfft2,next_fast_len,rfft2

from phase4_plain_read import face

SIZE = (320,352)
WIDTH = 61
RADIUS = WIDTH//2
MINIMUM = .80
MARGIN = .03


def check(value):
    if not value:
        raise ValueError('invalid optical templates or input')


def load_profile(blob,pin):
    check(sha256(blob).hexdigest()==pin)
    body = json.loads(blob)
    check(set(body)=={'shape','digest','payload'} and body['shape']==[4,1,WIDTH,WIDTH])
    reader = zlib.decompressobj()
    n = 4*WIDTH*WIDTH
    raw = reader.decompress(b64decode(body['payload'],validate=True),n+1)
    check(reader.eof and not reader.unused_data and len(raw)==n and sha256(raw).hexdigest()==body['digest'])
    return np.frombuffer(raw,np.uint8).reshape(4,WIDTH,WIDTH)


def area(image):
    table = np.pad(image.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1)
    w = WIDTH
    return table[w:,w:]-table[:-w,w:]-table[w:,:-w]+table[:-w,:-w]


def peak(scores):
    """Reject weak or repeated contours before refining an interior correlation maximum."""
    y,x = np.unravel_index(int(np.argmax(scores)),scores.shape)
    best = float(scores[y,x])
    if not (0<x<scores.shape[1]-1 and 0<y<scores.shape[0]-1 and MINIMUM<=best<=1.0001):
        return None
    # All peaks outside the original four-pixel agreement disk are competitors.
    yy,xx = np.nonzero(scores>=best-MARGIN)
    if np.any((yy-y)**2+(xx-x)**2>16):
        return None
    shifts = []
    for dx,dy in ((1,0),(0,1)):
        a,c = float(scores[y-dy,x-dx]),float(scores[y+dy,x+dx])
        scale = 2*best-a-c
        if not scale>0:
            return None
        shifts.append((c-a)/2/scale)
    return [float(x+RADIUS+shifts[0]),float(y+RADIUS+shifts[1])]


class Localizer:
    def __init__(self,values):
        check(values.shape==(4,WIDTH,WIDTH) and values.dtype==np.uint8)
        images = values.astype(float)
        images -= images.mean((1,2),keepdims=True)
        lengths = np.sqrt(np.sum(images**2,axis=(1,2),keepdims=True))
        check((lengths>0.).all())
        self.pad = tuple(next_fast_len(n+WIDTH-1) for n in SIZE)
        self.spectrum = rfft2((images/lengths)[:,::-1,::-1].astype(np.float32),s=self.pad)

    def locate(self,rgb):
        check(rgb.shape==(*SIZE,3) and rgb.dtype==np.uint8)
        image = face(rgb)
        count = area(image)
        denom = np.sqrt(np.maximum(count-count**2/float(WIDTH*WIDTH),0.))
        scale = np.divide(1.,denom,out=np.zeros_like(denom),where=denom>0)
        product = self.spectrum*rfft2(image.astype(np.float32),s=self.pad)
        corr = irfft2(product,s=self.pad)[:,WIDTH-1:SIZE[0],WIDTH-1:SIZE[1]]
        points = [peak(plane*scale) for plane in corr]
        return points


def corrected(reader,prediction,rgb,locator):
    """Keep the original confidence, segmentation and other columns. Never substitute missing points."""
    xy,vis,mask = reader.unpack(prediction)
    xy,vis = xy.copy(),vis.copy()
    points = locator.locate(rgb)
    for i,point in enumerate(points):
        if point is None:
            vis[i,2] = False
        else:
            xy[i,2] = point
    return xy,vis,mask,points
