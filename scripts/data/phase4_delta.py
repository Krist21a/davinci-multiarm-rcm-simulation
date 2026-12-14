"""Lossless, per-episode differential camera storage for the locked NumPy version.

Only the storage adapter can see the replay seed and the compression dictionary.
Every reconstructed noisy triplet must match the digest formed before encoding.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zlib

import numpy as np

import phase4_camera_archive as native

require = native.require
DICTIONARY = {
    '000_work.npz':'d299386882e1c0336aab2925e35440bbec6d95c129ca3c1e3df4c5484632da5f',
    '001_review.npz':'c3be3ee5b7feb038ab10e6dfcf0f3e687d1dd67ce814bef280ec11e573df46c6',
}
SHOTS = [f'{i:03d}_'+('review' if i%2 else 'work')+'.npz' for i in range(10)]


def digest(arrays):
    h = sha256()
    for a in arrays:
        h.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    return h.hexdigest()


def noise(rng,shape):
    return rng.standard_normal(shape,dtype=np.float32)*.0005


def dictionary(directory):
    rng = np.random.default_rng(4190000)
    result = []
    for name,pin in DICTIONARY.items():
        rgb,z,valid = native.exposure(directory/name,pin)
        predicted = np.where(valid,z-noise(rng,z.shape),0.)
        result.append((rgb,predicted.view('<u4')))
    return tuple(result)


def pack(x):
    return np.frombuffer(zlib.compress(memoryview(np.ascontiguousarray(x)).cast('B'),3),np.uint8)


def unpack(x,shape):
    count = int(np.prod(shape))
    require(x.ndim==1 and x.dtype==np.uint8)
    reader = zlib.decompressobj()
    raw = reader.decompress(x,count+1)
    require(reader.eof and not reader.unused_data and len(raw)==count)
    return np.frombuffer(raw,np.uint8).reshape(shape)


def reconstruct(words,eta,valid):
    return np.where(valid,words.view('<f4')+eta,0.).astype('<f4',copy=False)


class Sequence:
    def __init__(self,background,seed):
        self.previous = list(background)
        self.rng = np.random.default_rng(seed)
        self.index = 0

    def step(self,name):
        i = self.index
        require(i<len(SHOTS) and name==SHOTS[i])
        self.index += 1
        rgb,words = self.previous[i%2]
        return i%2,rgb,words,noise(self.rng,words.shape)

    def encode(self,stream,name,rgb,depth,valid):
        native.validate(rgb,depth,valid)
        fingerprint = digest((rgb,depth,valid))
        index,ref,base,eta = self.step(name)
        require(depth.shape==base.shape)
        words = np.where(valid,depth-eta,0.).view('<u4')
        # Preserve all rounding exceptions, including subnormals, verbatim.
        approx = reconstruct(words,eta,valid)
        fix = np.flatnonzero(approx.view('<u4')!=depth.view('<u4'))
        planes = np.moveaxis((words^base).view('u1').reshape(*depth.shape,4),2,0)
        np.savez(stream,color=pack(rgb^ref),planes=pack(planes),mask=pack(np.packbits(valid)),
                 locations=fix.astype('<u4'),values=depth.ravel()[fix],digest=fingerprint)
        self.previous[index] = rgb.copy(),words

    def decode(self,data,name,pin):
        require(sha256(data).hexdigest()==pin)
        index,ref,base,eta = self.step(name)
        h,w = base.shape
        with np.load(BytesIO(data),allow_pickle=False) as z:
            require(z.files==['color','planes','mask','locations','values','digest'])
            rgb = ref^unpack(z['color'],ref.shape)
            planes = unpack(z['planes'],(4,h,w))
            diff = np.ascontiguousarray(np.moveaxis(planes,0,2)).view('<u4').reshape(h,w)
            words = base^diff
            valid = np.unpackbits(unpack(z['mask'],((h*w+7)//8,)),count=h*w).reshape(h,w).astype(bool)
            depth = reconstruct(words,eta,valid)
            fix,values = z['locations'],z['values']
            require(fix.dtype=='<u4' and values.dtype=='<f4' and fix.ndim==1
                    and fix.shape==values.shape and np.all(fix<h*w))
            depth.ravel()[fix] = values
            arrays = rgb,depth,valid
            native.validate(*arrays)
            require(digest(arrays)==z['digest'].item())
        self.previous[index] = rgb.copy(),words
        return arrays


class SensorArrays(Sequence):
    """Scoped NumPy adapter. Mechanical sidecar bytes use the original writer."""
    def __getattr__(self,name):
        return getattr(np,name)

    def savez_compressed(self,stream,**arrays):
        if set(arrays).intersection(native.NATIVE):
            require(tuple(arrays)==native.NATIVE)
            self.encode(stream,Path(stream.name).name,**arrays)
        else:
            np.savez_compressed(stream,**arrays)
