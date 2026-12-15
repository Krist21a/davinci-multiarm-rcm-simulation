"""Losslessly bind alternative noisy draws to one noisy RGB-D anchor. Storage use only."""
import hashlib
import zlib

import numpy as np

import phase4_camera_archive as native

require = native.require


class Noise:
    """Record the one NumPy draw made by the original camera converter."""
    def __init__(self,rng):
        self.rng = rng
        self.values = None

    def standard_normal(self,shape,dtype):
        require(self.values is None and dtype is np.float32)
        self.values = self.rng.standard_normal(shape,dtype=dtype)
        return self.values


def predictor(anchor,first,other):
    rgb,depth,valid = anchor
    native.validate(rgb,depth,valid)
    require(first.shape == other.shape == depth.shape and first.dtype == other.dtype == np.float32)
    return np.where(valid,(depth-first*.0005)+other*.0005,np.float32(0.)).view('<u4')


def encode(anchor,arrays,first,other):
    native.validate(*arrays)
    require(np.array_equal(arrays[0],anchor[0]))
    words = predictor(anchor,first,other)
    return zlib.compress((arrays[1].view('<u4')^words).tobytes(),2)


def decode(anchor,data,pin,first,other):
    require(hashlib.sha256(data).hexdigest() == pin)
    words = predictor(anchor,first,other)
    reader = zlib.decompressobj()
    raw = reader.decompress(data,words.nbytes+1)
    require(reader.eof and not reader.unused_data and len(raw) == words.nbytes)
    diff = np.frombuffer(raw,'<u4').reshape(words.shape)
    depth = (diff^words).view('<f4')
    result = anchor[0],depth,depth>0.
    native.validate(*result)
    return result


class Plan:
    def __init__(self,seeds,keys):
        require(len(seeds) > 1 and len(set(seeds)) == len(seeds) and len(keys) == len(set(keys)))
        self.streams = [np.random.default_rng(seed) for seed in seeds]
        self.keys = tuple(keys)
        self.index = 0

    def begin(self,key):
        require(self.index < len(self.keys) and self.keys[self.index] == key)
        self.index += 1

    def save(self,folder,key,primary,raw,convert,digest):
        """Use native bytes only for camera conversion. Save noisy arrays and residuals only."""
        self.begin(key)
        folder.mkdir(exist_ok=False)
        reference = Noise(self.streams[0])
        anchor = convert('work',*raw,reference)
        require(all(a.dtype == b.dtype and np.array_equal(a,b) for a,b in zip(anchor,primary,strict=True)))
        records = [dict(draw=0,pixels=digest(primary))]
        require(records[0]['pixels'] == digest(anchor))
        for i,stream in enumerate(self.streams[1:],1):
            other = Noise(stream)
            arrays = convert('work',*raw,other)
            pin = digest(arrays)
            data = encode(primary,arrays,reference.values,other.values)
            path = folder/f'{i:02d}.xor'
            with path.open('xb') as dest:
                dest.write(data)
            h = hashlib.sha256(data).hexdigest()
            decoded = decode(primary,data,h,reference.values,other.values)
            require(digest(decoded) == pin and all(np.array_equal(x,y)
                    for x,y in zip(arrays,decoded,strict=True)))
            records.append(dict(draw=i,pixels=pin,delta=h,size=len(data)))
        require(len({r['pixels'] for r in records}) == len(records))
        return records

    def read(self,folder,key,primary,records,digest):
        self.begin(key)
        native.validate(*primary)
        require(len(records) == len(self.streams) and records[0] == dict(draw=0,pixels=digest(primary)))
        shape = primary[1].shape
        first = self.streams[0].standard_normal(shape,dtype=np.float32)
        yield primary
        for i,stream in enumerate(self.streams[1:],1):
            data = (folder/f'{i:02d}.xor').read_bytes()
            record = records[i]
            require(record['draw'] == i and record['size'] == len(data))
            other = stream.standard_normal(shape,dtype=np.float32)
            arrays = decode(primary,data,record['delta'],first,other)
            require(digest(arrays) == record['pixels'])
            yield arrays
